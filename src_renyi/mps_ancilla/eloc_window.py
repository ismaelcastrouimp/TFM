"""Thermal VMC energy terms (tsym_fast.make_energy_terms_lab) evaluated per flipped bond with cached environments.

J1-J2 ring (J = 1, Pauli units), AltModel "vit:conv:r=..." wrapped in SzLabelModel, log-space contractions of
label_fast.  For a sample s, the neighbours s' of the Hamiltonian are s itself (diagonal element) and s with an
antiparallel bond (i, j) flipped (element 2 J_b).  For each flipped bond:

  * system:  log A(s') = sum_{p < e} c_p(s) + sum_{p >= e} c_p(s'),  e <= min(i, j) a bucket start, with the
    positions >= e recomputed from the key/value cache of s (kv_cache.suffix);
  * ancilla: the conv ancilla tensor at site k depends on s_{k-r..k+r} only, so Φ_{s'} and Φ_s differ on a window
    of W = 2r + 3 sites at most.  With the left and right environments of <Φ_s|Φ_s> (renormalised, scale in log),
        <Φ_{s'}|Φ_s> = L_{w0} · Π_{k in window} T_k(s', s) · R_{w0+W},   <Φ_{s'}|Φ_{s'}> likewise with T_k(s', s'),
    which costs W sites instead of N.  Bonds whose window wraps around the open MPS chain (i or j within r of the
    ends) use the full contraction of label_fast, as the original.

Same value and gradient as make_energy_terms_lab (up to rounding and the summation order): the s' side is under
stop_gradient as there, and the environments carry the gradient of Φ_s in the ket slot only (sg(M_s), M_s).
Antiparallel (sample, bond) pairs are packed in front with jnp.nonzero and processed in chunks; chunks without
valid pairs are skipped with lax.cond.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import kv_cache, label_fast
from .label_fast import apply_nolabel, log_norm_lab, log_ov_lab
from .safe_logs import LOGF_MIN
from ..pure_state.j1j2 import ring_bonds

sg = jax.lax.stop_gradient


# ── ancilla pieces ─────────────────────────────────────────────────────────────

def _renorm(v, log_scale):
    nrm = jnp.sqrt(jnp.sum(jnp.abs(v) ** 2, axis=(-2, -1)))
    nrm = jnp.where(nrm > 0, nrm, 1.0)
    return v / nrm[..., None, None], log_scale + jnp.log(nrm)


def _left_step(v, m1, m2):
    """v (P, χ, χ) -> v after one site; same contraction as label_fast._contract_log_v."""
    x = jnp.einsum("pim,paij->pajm", v, m1)
    return jnp.einsum("pajm,pamn->pjn", x, jnp.conj(m2))


def _right_step(r, m1, m2):
    """R_k[i, m] = sum_{a, j, n} m1[a, i, j] R_{k+1}[j, n] conj(m2[a, m, n])."""
    y = jnp.einsum("paij,pjn->pain", m1, r)
    return jnp.einsum("pain,pamn->pim", y, jnp.conj(m2))


def environments(m1, m2, chi):
    """Left and right environments of sum_a Φ_1(a) Φ_2(a)* for MPS tensors (B, N, 2, χ, χ).

    Returns (left, log_left, right, log_right) with left[:, k] (B, χ, χ) the normalised vector after sites < k
    (left[:, 0] = e00) and right[:, k] the one of sites >= k closed with e00 (right[:, N] = e00); shapes
    (B, N+1, χ, χ) and (B, N+1)."""
    batch = m1.shape[0]
    e00 = jnp.zeros((batch, chi, chi), m1.dtype).at[:, 0, 0].set(1.0)
    l0 = jnp.zeros(batch, jnp.real(e00).dtype)
    sites = (jnp.moveaxis(m1, 1, 0), jnp.moveaxis(m2, 1, 0))

    def lstep(c, ms):
        v, l = _renorm(_left_step(c[0], *ms), c[1])
        return (v, l), (v, l)

    def rstep(c, ms):
        r, l = _renorm(_right_step(c[0], *ms), c[1])
        return (r, l), (r, l)

    _, (lv, ll) = jax.lax.scan(lstep, (e00, l0), sites)
    _, (rv, rl) = jax.lax.scan(rstep, (e00, l0), sites, reverse=True)
    left = jnp.concatenate([e00[None], lv], 0)
    log_left = jnp.concatenate([l0[None], ll], 0)
    right = jnp.concatenate([rv, e00[None]], 0)
    log_right = jnp.concatenate([rl, l0[None]], 0)
    return (jnp.moveaxis(left, 0, 1), jnp.moveaxis(log_left, 0, 1),
            jnp.moveaxis(right, 0, 1), jnp.moveaxis(log_right, 0, 1))


def _window_log(v, log_v, m1, m2, r, log_r):
    """log of L · Π_k T_k(m1, m2) · R for one window; m1, m2 (P, W, 2, χ, χ).  Zero overlap -> LOGF_MIN/2 + scale,
    as label_fast.log_ov_lab."""
    for k in range(m1.shape[1]):
        v, log_v = _renorm(_left_step(v, m1[:, k], m2[:, k]), log_v)
    z = jnp.sum(v * r, axis=(-2, -1))
    scale = log_v + log_r
    nz = jnp.abs(z) ** 2 > 0
    return jnp.where(nz, label_fast._clog(jnp.where(nz, z, 1.0)) + scale, LOGF_MIN / 2 + scale)


def _conv_tensors(params, spins, sites, conv_r, chi):
    """Conv-ancilla tensors (P, W, 2, χ, χ) at `sites` (P, W) of configurations spins (P, N); as AltModel._ancilla
    (anc = "conv": periodic window s_{k-r..k+r}, gelu MLP, + identity/2 + s_k * copy)."""
    n_sites = spins.shape[1]
    rows = jnp.arange(spins.shape[0])[:, None, None]
    z = spins[rows, (sites[..., None] + jnp.arange(-conv_r, conv_r + 1)) % n_sites]          # (P, W, 2r+1)
    layer = 0
    while f"anc_h{layer}" in params:
        z = jax.nn.gelu(kv_cache._dense(params[f"anc_h{layer}"], z), approximate=True)
        layer += 1
    w = kv_cache._dense(params["anc_out"], z)
    eye = np.broadcast_to(np.eye(chi) * 0.5, (2, chi, chi)).reshape(-1)
    w = w + jnp.asarray(eye, w.dtype) + spins[rows[..., 0], sites][..., None] * params["mps_copy"]
    w = w.reshape(sites.shape + (2, chi, chi))
    return w if label_fast.REAL else w.astype(jnp.result_type(w.dtype, jnp.complex64))


# ── system piece ───────────────────────────────────────────────────────────────

def _site_terms(params, h, s, start):
    """c_p = 0.5 log p(s_p | s_<p) + i φ_p(s_p) for p = start..N-1 (AltModel: no Sz mask); h (B, N-start, d)."""
    logits = kv_cache._dense(params["amp_head"], h)
    phase = kv_cache._dense(params["phase_head"], h)
    idx = ((s[:, start:] + 1) / 2).astype(jnp.int32)[..., None]
    lp = jnp.take_along_axis(jax.nn.log_softmax(logits, -1), idx, -1)[..., 0]
    ph = jnp.take_along_axis(phase, idx, -1)[..., 0]
    return jax.lax.complex(0.5 * lp, ph)


# ── bond groups ────────────────────────────────────────────────────────────────

def bond_groups(n_sites, j2, conv_r, n_buckets):
    """[(start, wrap, bond indices, window starts)] and the bond arrays (i, j, J).

    wrap: the changed ancilla sites (i-r..j+r, periodic) are not a contiguous window of the open chain -> full
    contraction and start 0.  Otherwise start = largest bucket start <= min(i, j) and window start
    w0 = min(min(i, j) - r, N - W)."""
    width = 2 * conv_r + 3
    if n_sites < width:
        raise ValueError(f"eloc_window needs N >= 2r + 3 = {width}, got N = {n_sites}")
    bi, bj, bJ = ring_bonds(n_sites, j2)
    lo, hi = np.minimum(bi, bj), np.maximum(bi, bj)
    wrap = (hi - lo > 2) | (lo - conv_r < 0) | (hi + conv_r > n_sites - 1)
    w0 = np.minimum(lo - conv_r, n_sites - width)
    starts = (np.arange(n_buckets) * n_sites) // n_buckets
    which = np.searchsorted(starts, lo, side="right") - 1
    groups = [(0, True, np.flatnonzero(wrap), None)]
    for b in range(n_buckets):
        sel = np.flatnonzero((which == b) & ~wrap)
        if sel.size:
            groups.append((int(starts[b]), False, sel, w0[sel]))
    return [g for g in groups if g[2].size], (bi, bj, bJ), width


def make_energy_terms_window(B, j2, *, n_buckets=8, pair_chunk=256):
    """terms(params, s, Ebar, Mtot) -> (L_E, sum Re E_loc / Mtot), as tsym_fast.make_energy_terms_lab(B).

    B: the dict of tsym_fast.build (model = SzLabelModel of an AltModel "vit:conv"); j2: J2 of the ring (J = 1)."""
    model, chi, n_sites = B["model"], B["chi"], B["N"]
    alt = getattr(model, "_m", model)
    if alt.anc != "conv" or alt.sys not in ("vit", "vitp"):
        raise ValueError(f"eloc_window needs sys vit/vitp and anc conv, got {alt.sys}:{alt.anc}")
    conv_r = alt.conv_r
    spec = kv_cache.spec_from_model(alt)
    groups, (bi, bj, bJ), width = bond_groups(n_sites, j2, conv_r, n_buckets)

    def pair_amps(params, c, lA, Mt, q, ln2, envs, kv, group):
        """(sample index (n_chunks, pc), amplitude m·term (n_chunks, pc)) for the antiparallel bonds of one group."""
        start, wrap, bonds, w0s = group
        ci, cj = jnp.asarray(bi[bonds]), jnp.asarray(bj[bonds])
        cJ = jnp.asarray(bJ[bonds], c.dtype)
        w0b = None if wrap else jnp.asarray(w0s)
        anti = (c[:, ci] != c[:, cj]).ravel()
        n_pairs = anti.size
        pc = min(pair_chunk, n_pairs)
        n_chunks = -(-n_pairs // pc)
        order = jnp.nonzero(anti, size=n_chunks * pc, fill_value=0)[0]
        count = anti.sum()
        cache, prefix = kv
        left, log_left, right, log_right = envs
        p_sg = sg(params)

        def compute(k):
            pairs = jax.lax.dynamic_slice_in_dim(order, k * pc, pc)
            m, kb = pairs // len(bonds), pairs % len(bonds)
            valid = k * pc + jnp.arange(pc) < count
            rows = jnp.arange(pc)
            sp = c[m].at[rows, ci[kb]].multiply(-1.0).at[rows, cj[kb]].multiply(-1.0)
            hs = kv_cache.suffix(spec, p_sg, [(kk[m], vv[m]) for kk, vv in cache], sp, start, n_positions=n_sites)
            lAp = prefix[m, start] + _site_terms(p_sg, hs, sp, start).sum(1)
            if wrap:
                _, Mp, qp = apply_nolabel(model, p_sg, sp)
                Mp = sg(Mp)
                lov = log_ov_lab(Mp, qp, Mt[m], q[m], chi)
                ln2p = sg(log_norm_lab(Mp, chi))
            else:
                w0 = w0b[kb]
                sites = w0[:, None] + jnp.arange(width)
                new = sg(_conv_tensors(p_sg, sp, sites, conv_r, chi))
                old = Mt[m[:, None], sites]
                lv, ll, rv, rl = left[m, w0], log_left[m, w0], right[m, w0 + width], log_right[m, w0 + width]
                lov = _window_log(lv, ll, new, old, rv, rl)
                ln2p = sg(jnp.real(_window_log(lv, ll, new, new, rv, rl)))    # Re log z = log|z|
            log_g = lov - 0.5 * (ln2[m] + ln2p)
            term = jnp.exp(sg(lAp) - sg(lA[m]) + log_g)
            return jnp.where(valid, 2.0 * cJ[kb] * term, 0.0)

        def chunk(k):
            pairs = jax.lax.dynamic_slice_in_dim(order, k * pc, pc)
            dtype = jnp.result_type(Mt.dtype, lA.dtype)
            amp = jax.lax.cond(k * pc < count, compute, lambda _: jnp.zeros(pc, dtype), k)
            return pairs // len(bonds), amp

        return jax.lax.map(chunk, jnp.arange(n_chunks))

    def vmc_local(params, s, Ebar):
        s = sg(s)
        n_batch = s.shape[0]
        lA, Mt, q = apply_nolabel(model, params, s)
        ln2 = log_norm_lab(Mt, chi)
        Gd = jnp.exp(log_ov_lab(sg(Mt), q, Mt, q, chi) - 0.5 * (ln2 + sg(ln2)))
        envs = environments(sg(Mt), Mt, chi)
        p_sg = sg(params)
        h, cache = kv_cache.forward(spec, p_sg, s, n_positions=n_sites)
        cterm = _site_terms(p_sg, h, s, 0)
        prefix = jnp.concatenate([jnp.zeros_like(cterm[:, :1]), jnp.cumsum(cterm, 1)], 1)
        diag = jnp.sum(jnp.asarray(bJ, s.dtype) * s[:, bi] * s[:, bj], axis=1)
        HPsi = jnp.where(diag != 0, diag * Gd, 0.0)
        for group in groups:
            m_all, amp_all = pair_amps(params, s, lA, Mt, q, ln2, envs, (cache, prefix), group)
            HPsi = HPsi + jax.ops.segment_sum(amp_all.ravel(), m_all.ravel(), num_segments=n_batch)
        bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
        l = 2.0 * jnp.real(bra * (HPsi - Ebar * Gd))
        return l, sg(jnp.real(HPsi))

    def terms(params, s, Ebar, Mtot):
        l, re_e = vmc_local(params, s, Ebar)
        return jnp.sum(l) / Mtot, jnp.sum(re_e) / Mtot
    terms.vmc_local = vmc_local
    return terms
