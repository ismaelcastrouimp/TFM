"""Fused log-space MPS contraction for real ancilla tensors (Pallas/Triton), with a hand-written backward pass.

Computes the same as label_fast._contract_log_v for real tensors:

    v_0 = e00,   u_k = sum_a m1[k, a]^T v_k m2[k, a],   v_{k+1} = u_k / n_k,   n_k = ||u_k||_F (1 if 0),
    l = sum_k log n_k,   returns (v_N[0, 0], l).

The XLA version writes the intermediate (P, 2, χ, χ) tensors of every site to device memory; here one program
handles one pair and keeps v in on-chip memory for all N sites, reading each site tensor once.

Backward (per site, from k = N-1 down to 0), with ū the cotangent of u_k:
    ū = (v̄' − (v̄'·v') v' + l̄ v') / n_k        (ū = v̄' when n_k = 0)
    m̄1[k, a] = v_k m2[k, a] ū^T,   m̄2[k, a] = (m1[k, a]^T v_k)^T ū,   v̄_k = sum_a m1[k, a] ū m2[k, a]^T,
with v' = v_{k+1}; the forward pass stores v_0..v_{N-1} and the backward recomputes u_k from them.
On CPU set INTERPRET = True (Pallas interpreter) for tests.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

INTERPRET = False
NUM_WARPS = 4
TF32 = True                     # tensor-core TF32 in the 32x32 products (as XLA's default for float32 dots)


def _dot(a, b, trans_a=False, trans_b=False):
    return pl.dot(a, b, trans_a=trans_a, trans_b=trans_b, allow_tf32=TF32)


def _e00(chi, dtype):
    r = jax.lax.broadcasted_iota(jnp.int32, (chi, chi), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (chi, chi), 1)
    return ((r == 0) & (c == 0)).astype(dtype)


def _step(v, a0, a1, b0, b1):
    t0 = _dot(a0, v, trans_a=True)
    t1 = _dot(a1, v, trans_a=True)
    u = _dot(t0, b0) + _dot(t1, b1)
    return t0, t1, u


def _fwd_kernel(m1_ref, m2_ref, vN_ref, l_ref, vs_ref, *, n_sites, chi):
    def body(k, carry):
        v, l = carry
        vs_ref[k] = v
        _, _, u = _step(v, m1_ref[2 * k], m1_ref[2 * k + 1], m2_ref[2 * k], m2_ref[2 * k + 1])
        n = jnp.sqrt(jnp.sum(u * u))
        n = jnp.where(n > 0, n, 1.0)
        return u / n, l + jnp.log(n)

    e00 = _e00(chi, m1_ref.dtype)
    v, l = jax.lax.fori_loop(0, n_sites, body, (e00, jnp.zeros((), m1_ref.dtype)))
    vN_ref[...] = v
    l_ref[...] = jnp.full((chi,), l, m1_ref.dtype)


def _bwd_kernel(m1_ref, m2_ref, vs_ref, zbar_ref, lbar_ref, m1bar_ref, m2bar_ref, *, n_sites, chi):
    lbar = jnp.sum(lbar_ref[...]) / chi                      # broadcast copies of one scalar

    def body(j, vbar):
        k = n_sites - 1 - j
        v = vs_ref[k]
        a0, a1, b0, b1 = m1_ref[2 * k], m1_ref[2 * k + 1], m2_ref[2 * k], m2_ref[2 * k + 1]
        t0, t1, u = _step(v, a0, a1, b0, b1)
        n = jnp.sqrt(jnp.sum(u * u))
        good = n > 0
        ns = jnp.where(good, n, 1.0)
        vp = u / ns
        ubar = jnp.where(good, (vbar - jnp.sum(vbar * vp) * vp + lbar * vp) / ns, vbar)
        m1bar_ref[2 * k] = _dot(_dot(v, b0), ubar, trans_b=True)
        m1bar_ref[2 * k + 1] = _dot(_dot(v, b1), ubar, trans_b=True)
        m2bar_ref[2 * k] = _dot(t0, ubar, trans_a=True)
        m2bar_ref[2 * k + 1] = _dot(t1, ubar, trans_a=True)
        return _dot(a0, _dot(ubar, b0, trans_b=True)) + _dot(a1, _dot(ubar, b1, trans_b=True))

    vbar0 = jnp.sum(zbar_ref[...]) / chi * _e00(chi, m1_ref.dtype)
    jax.lax.fori_loop(0, n_sites, body, vbar0)


def _specs(n2, chi):
    return pl.BlockSpec((None, n2, chi, chi), lambda i: (i, 0, 0, 0))


def _fwd_call(m1, m2):
    n_pairs, n2, chi, _ = m1.shape
    n_sites = n2 // 2
    kern = functools.partial(_fwd_kernel, n_sites=n_sites, chi=chi)
    return pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((n_pairs, chi, chi), m1.dtype),
                   jax.ShapeDtypeStruct((n_pairs, chi), m1.dtype),
                   jax.ShapeDtypeStruct((n_pairs, n_sites, chi, chi), m1.dtype)),
        grid=(n_pairs,),
        in_specs=[_specs(n2, chi), _specs(n2, chi)],
        out_specs=(pl.BlockSpec((None, chi, chi), lambda i: (i, 0, 0)),
                   pl.BlockSpec((None, chi), lambda i: (i, 0)),
                   pl.BlockSpec((None, n_sites, chi, chi), lambda i: (i, 0, 0, 0))),
        compiler_params=_compiler_params(),
        interpret=INTERPRET,
    )(m1, m2)


def _bwd_call(m1, m2, vs, zbar, lbar):
    n_pairs, n2, chi, _ = m1.shape
    n_sites = n2 // 2
    kern = functools.partial(_bwd_kernel, n_sites=n_sites, chi=chi)
    vec = pl.BlockSpec((None, chi), lambda i: (i, 0))
    return pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct(m1.shape, m1.dtype), jax.ShapeDtypeStruct(m2.shape, m2.dtype)),
        grid=(n_pairs,),
        in_specs=[_specs(n2, chi), _specs(n2, chi),
                  pl.BlockSpec((None, n_sites, chi, chi), lambda i: (i, 0, 0, 0)), vec, vec],
        out_specs=(_specs(n2, chi), _specs(n2, chi)),
        compiler_params=_compiler_params(),
        interpret=INTERPRET,
    )(m1, m2, vs, jnp.broadcast_to(zbar[:, None], (n_pairs, chi)), jnp.broadcast_to(lbar[:, None], (n_pairs, chi)))


def _compiler_params():
    if INTERPRET:
        return None
    from jax.experimental.pallas import triton as plgpu
    return plgpu.CompilerParams(num_warps=NUM_WARPS)


@jax.custom_vjp
def _contract(m1, m2):
    vN, l, _ = _fwd_call(m1, m2)
    return vN[:, 0, 0], l[:, 0]


def _contract_fwd(m1, m2):
    vN, l, vs = _fwd_call(m1, m2)
    return (vN[:, 0, 0], l[:, 0]), (m1, m2, vs)


def _contract_bwd(res, cts):
    m1, m2, vs = res
    zbar, lbar = cts
    return _bwd_call(m1, m2, vs, zbar, lbar)


_contract.defvjp(_contract_fwd, _contract_bwd)


def contract_log_v(M1, M2, chi):
    """Same as label_fast._contract_log_v for real M1, M2 (P, N, 2, χ, χ): returns (v_N[:, 0, 0], l)."""
    if jnp.iscomplexobj(M1) or jnp.iscomplexobj(M2):
        raise TypeError("fused_contract: real tensors only (label_fast.REAL)")
    P, N = M1.shape[:2]
    return _contract(M1.reshape(P, 2 * N, chi, chi), M2.reshape(P, 2 * N, chi, chi))
