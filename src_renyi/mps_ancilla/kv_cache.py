"""Key/value cache for the causal transformers of the system (ARViT): sampling one site at a time and re-evaluating
only the suffix of a configuration whose prefix is unchanged.

The functions act on the parameter pytree of an existing flax model, so they share its parameters and checkpoints:
  - AltModel with sys = "vit"  (CausalBlock: flax MultiHeadDotProductAttention, post-LN, one FFN layer),
  - AltModel with sys = "vitp" and pure_state.ARTransformerWF  (PeriodicBiasBlock: q, k, v, o and a learned bias
    b_h(periodic distance) added to the attention logits).

Positions p = 0..N: the token at p is s_{p-1} (p = 0 is BOS = 0), and the output at p < N gives the conditional of
s_p.  The causal mask makes the hidden state at p a function of s_<p only, so

  * sampling: at step p only position p is new; its keys/values are appended to the cache and its query attends to
    positions <= p.  Cost of a full sample ~ one forward pass instead of N.
  * suffix:   if s' equals s at sites < a, every hidden state at positions <= a is the same for s and s'; positions
    a..N-1 are recomputed with the cached keys/values of s for positions < a.

All arithmetic follows the dtype of the parameters (float64, or float32 when the trainer runs in c64).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .models_alt import periodic_dist_table

LN_EPS = 1e-6               # flax.linen.LayerNorm default
MASKED_LOGIT = -1e30        # PeriodicBiasBlock uses -1e30; flax attention uses finfo.min (same softmax)


@dataclass(frozen=True)
class TransformerSpec:
    n_sites: int
    n_heads: int
    n_blocks: int
    periodic: bool          # PeriodicBiasBlock (True) or CausalBlock (False)


def spec_from_model(model):
    """TransformerSpec of an AltModel ("vit"/"vitp") or an ARTransformerWF."""
    if hasattr(model, "cfg"):                                       # pure_state.ARTransformerWF
        c = model.cfg
        return TransformerSpec(c.n_sites, c.n_heads, c.n_blocks, periodic=True)
    if getattr(model, "sys", None) in ("vit", "vitp"):
        return TransformerSpec(model.N_sys, model.n_heads, model.n_blocks, periodic=model.sys == "vitp")
    raise ValueError(f"no key/value cache for model {type(model).__name__} (sys={getattr(model, 'sys', None)})")


# ── layer primitives on parameter dicts ────────────────────────────────────────

def _dense(p, x):
    return x @ p["kernel"] + p["bias"]


def _layer_norm(p, x):
    mean = x.mean(-1, keepdims=True)
    var = jnp.maximum((x * x).mean(-1, keepdims=True) - mean * mean, 0.0)     # flax use_fast_variance
    return (x - mean) * jax.lax.rsqrt(var + LN_EPS) * p["scale"] + p["bias"]


def _gelu(x):
    return jax.nn.gelu(x, approximate=True)                                   # flax.linen.gelu default


def _qkv(spec, blk, x):
    """q, k, v of shape (..., H, dh) for hidden states x (..., d)."""
    if spec.periodic:
        d = x.shape[-1]
        shape = x.shape[:-1] + (spec.n_heads, d // spec.n_heads)
        return tuple(_dense(blk[n], x).reshape(shape) for n in ("q", "k", "v"))
    att = blk["MultiHeadDotProductAttention_0"]
    return tuple(jnp.einsum("...d,dhk->...hk", x, att[n]["kernel"]) + att[n]["bias"] for n in ("query", "key", "value"))


def _attn_out(spec, blk, a):
    """Output projection of the attention values a (..., H, dh) -> (..., d)."""
    if spec.periodic:
        return _dense(blk["o"], a.reshape(a.shape[:-2] + (-1,)))
    out = blk["MultiHeadDotProductAttention_0"]["out"]
    return jnp.einsum("...hk,hkd->...d", a, out["kernel"]) + out["bias"]


def _attend(spec, blk, q, k, v, q_pos):
    """Causal attention of queries q (B, Lq, H, dh) at positions q_pos (Lq,) over keys/values (B, Lk, H, dh) at
    positions 0..Lk-1."""
    dh = q.shape[-1]
    logits = jnp.einsum("bphd,bqhd->bhpq", q, k) / float(np.sqrt(dh))      # python float: keeps the dtype
    lk = k.shape[1]
    if spec.periodic:
        table = periodic_dist_table(spec.n_sites)[:, :lk]
        logits = logits + blk["rel_bias"][:, jnp.asarray(table)[q_pos]][None]
    mask = jnp.arange(lk)[None, :] <= q_pos[:, None]                          # (Lq, Lk)
    logits = jnp.where(mask[None, None], logits, MASKED_LOGIT)
    w = jax.nn.softmax(logits, -1)
    return jnp.einsum("bhpq,bqhd->bphd", w, v)


def _block_tail(blk, x, a):
    """Residual + LN, FFN, residual + LN (shared by both block types)."""
    x = _layer_norm(blk["LayerNorm_0"], x + a)
    f = _dense(blk["Dense_1"], _gelu(_dense(blk["Dense_0"], x)))
    return _layer_norm(blk["LayerNorm_1"], x + f)


def _embed(params, tokens, positions):
    """Token + position embedding: tokens (B, L) at positions (L,) -> (B, L, d)."""
    e = params["embed"]
    return tokens[..., None] * e["kernel"][0] + e["bias"] + params["pos"][positions]


def _blocks(spec, params):
    return [params[f"blk{b}"] for b in range(spec.n_blocks)]


# ── public API ──────────────────────────────────────────────────────────────────

def tokens_of(s):
    """Tokens (B, N+1) = (BOS, s_0, ..., s_{N-1})."""
    return jnp.concatenate([jnp.zeros_like(s[:, :1]), s], axis=1)


def forward(spec, params, s, n_positions=None):
    """Full causal pass.  Returns (h (B, L, d) after ln_out, cache), with L = n_positions (default N+1, the AltModel
    context position included) and cache = [(k, v) (B, L, H, dh) per block]."""
    n_pos = spec.n_sites + 1 if n_positions is None else n_positions
    pos = jnp.arange(n_pos)
    x = _embed(params, tokens_of(s)[:, :n_pos].astype(params["pos"].dtype), pos)
    cache = []
    for blk in _blocks(spec, params):
        q, k, v = _qkv(spec, blk, x)
        x = _block_tail(blk, x, _attn_out(spec, blk, _attend(spec, blk, q, k, v, pos)))
        cache.append((k, v))
    return _layer_norm(params["ln_out"], x), cache


def suffix(spec, params, cache, s_new, start, n_positions=None):
    """Hidden states (B, L - start, d) at positions start..L-1 of configurations s_new (B, N) whose sites < start - 1
    match the configurations that produced `cache` (positions < start are taken from the cache).  `start` is static."""
    n_pos = spec.n_sites + 1 if n_positions is None else n_positions
    pos = jnp.arange(start, n_pos)
    x = _embed(params, tokens_of(s_new)[:, start:n_pos].astype(params["pos"].dtype), pos)
    for blk, (k_old, v_old) in zip(_blocks(spec, params), cache):
        q, k, v = _qkv(spec, blk, x)
        k = jnp.concatenate([k_old[:, :start], k], axis=1)
        v = jnp.concatenate([v_old[:, :start], v], axis=1)
        x = _block_tail(blk, x, _attn_out(spec, blk, _attend(spec, blk, q, k, v, pos)))
    return _layer_norm(params["ln_out"], x)


def empty_cache(spec, params, batch, n_positions=None):
    """Zero cache [(k, v) (batch, L, H, dh)] for sampling."""
    n_pos = spec.n_sites + 1 if n_positions is None else n_positions
    d = params["pos"].shape[-1]
    z = jnp.zeros((batch, n_pos, spec.n_heads, d // spec.n_heads), params["pos"].dtype)
    return [(z, z) for _ in range(spec.n_blocks)]


def decode(spec, params, cache, token, p):
    """One sampling step: token (B,) at position p (traced int) -> (h (B, d) after ln_out, updated cache)."""
    x = _embed(params, token[:, None].astype(params["pos"].dtype), p[None])            # (B, 1, d)
    new = []
    for blk, (kc, vc) in zip(_blocks(spec, params), cache):
        q, k, v = _qkv(spec, blk, x)
        kc = jax.lax.dynamic_update_slice_in_dim(kc, k, p, axis=1)
        vc = jax.lax.dynamic_update_slice_in_dim(vc, v, p, axis=1)
        x = _block_tail(blk, x, _attn_out(spec, blk, _attend(spec, blk, q, kc, vc, p[None])))
        new.append((kc, vc))
    return _layer_norm(params["ln_out"], x)[:, 0], new


def make_cached_sampler(model, n_samples):
    """Drop-in for training.make_sampler(model, N, M) with a key/value cache: sample(params, key) -> s (M, N), +-1.

    Same random stream as training.make_sampler (one key split and one categorical draw per site), so with equal
    logits both return the same configurations."""
    spec = spec_from_model(model)
    n = spec.n_sites

    @jax.jit
    def sample(params, key):
        dtype = params["pos"].dtype

        def site(i, carry):
            s, key, cache = carry
            key, sub = jax.random.split(key)
            token = jnp.where(i == 0, 0.0, s[:, jnp.maximum(i - 1, 0)]).astype(dtype)
            h, cache = decode(spec, params, cache, token, i)
            draw = jax.random.categorical(sub, _dense(params["amp_head"], h), axis=-1)
            return s.at[:, i].set(2.0 * draw - 1.0), key, cache

        s0 = jnp.zeros((n_samples, n), dtype)
        s, _, _ = jax.lax.fori_loop(0, n, site, (s0, key, empty_cache(spec, params, n_samples, n)))
        return s
    return sample
