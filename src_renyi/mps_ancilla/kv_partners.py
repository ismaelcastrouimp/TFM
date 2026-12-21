"""Key/value-cached version of purity_charge.make_charge_mix_partners (u1c partner proposal).

The proposal draws t site by site from q(t_i | t_<i, s) ∝ p(t_i | t_<i) κ^[t_i != s_i] μ^|Q_i - c| [feasible].
The original evaluates the full ARViT on t at every site (N full passes, O(N^2) positions per partner); here the
conditional p(t_i | t_<i) comes from one kv_cache.decode step per site (~1 full pass in total).  The random stream
(one key split and one categorical draw per site) and log q (one full pass of mix_logq on the final t) are those of
the original, so with equal logits both return the same partners.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import kv_cache
from .purity_charge import make_charge_mix_logq

sg = jax.lax.stop_gradient


def make_charge_mix_partners_cached(model, n_sites, comps, mu, n_partners):
    """partners(params, s, key) -> (t (M*K, N), log q_mix (M*K,)); same signature as make_charge_mix_partners.

    model: SzLabelModel or AltModel with sys = "vit"/"vitp"; comps: list of (kappa, c); n_partners: K."""
    n_comp = len(comps)
    comp = np.arange(n_partners) % n_comp
    if not np.all(np.bincount(comp, minlength=n_comp) > 0):
        raise ValueError(f"K = {n_partners} must be >= the number of components ({n_comp})")
    log_kappa = np.array([np.log(k) for k, _ in comps])
    charge = np.array([float(c) for _, c in comps])
    log_mu = float(np.log(mu))
    mix_logq = make_charge_mix_logq(model, comps, mu, n_partners)
    spec = kv_cache.spec_from_model(getattr(model, "_m", model))

    def partners(params, s, key):
        params = sg(params)
        rep = jnp.repeat(s, n_partners, axis=0)
        batch = rep.shape[0]
        lk = jnp.tile(jnp.asarray(log_kappa[comp]), s.shape[0])[:, None]
        cc = jnp.tile(jnp.asarray(charge[comp]), s.shape[0])[:, None]
        mag = jnp.sum(rep, 1)
        vals = jnp.asarray([-1.0, 1.0], rep.dtype)
        dtype = params["pos"].dtype

        def site(i, carry):
            t, cum, q_tr, key, cache = carry
            key, sub = jax.random.split(key)
            token = jnp.where(i == 0, 0.0, t[:, jnp.maximum(i - 1, 0)]).astype(dtype)
            h, cache = kv_cache.decode(spec, params, cache, token, i)
            li = jax.nn.log_softmax(kv_cache._dense(params["amp_head"], h), -1)
            si = jax.lax.dynamic_index_in_dim(rep, i, axis=1, keepdims=False)
            other = (vals[None, :] != si[:, None]).astype(li.dtype)
            feasible = jnp.abs((mag - cum)[:, None] - vals) <= (n_sites - i - 1.0)
            q_val = q_tr[:, None] + (vals[None, :] - si[:, None]) / 2.0
            lt = jnp.where(feasible, li + lk * other + log_mu * jnp.abs(q_val - cc), -jnp.inf)
            v = 2.0 * jax.random.categorical(sub, lt, axis=-1) - 1.0
            return t.at[:, i].set(v), cum + v, q_tr + (v - si) / 2.0, key, cache

        zeros = jnp.zeros(batch, rep.dtype)
        carry = (jnp.zeros_like(rep), zeros, zeros, key, kv_cache.empty_cache(spec, params, batch, n_sites))
        t = jax.lax.fori_loop(0, n_sites, site, carry)[0]
        return t, mix_logq(params, rep, t)
    return partners
