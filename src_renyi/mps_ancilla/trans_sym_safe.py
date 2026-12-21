"""
src_renyi/mps_ancilla/trans_sym_safe.py
=======================================
Copia de trans_sym.make_tsym_dX_one / make_tsym_dX_beta (F_G con un elemento del grupo por pareja y β óptimo) con los
solapes en escala logarítmica para entrenar en 32 bits (gap_mc_tsym.py --dtype c64): G(s,t), G(σt,σs) y sus log salen
de safe_logs.log_ov / log_norm (contracción renormalizada por sitio), sin formar n ni el solape (que se desbordan en
float32), y los pesos w, h se exponencian ya combinados.  En exacto, idéntico a trans_sym.
"""
import numpy as np
import jax
import jax.numpy as jnp

from .safe_logs import log_ov, log_norm            # contracción en log (sin desbordar en 32 bits)

sg = jax.lax.stop_gradient
TINY = 1e-30
LOG_MIN = -40.0                                      # log|G| (log|G|^2 = -80)


def _slog(z):
    ok = jnp.abs(z) ** 2 > TINY
    return jnp.where(ok, jnp.log(jnp.where(ok, z, 1.0)), LOG_MIN)


def _slog2(z):
    a2 = jnp.abs(z) ** 2
    ok = a2 > TINY
    return jnp.where(ok, jnp.log(jnp.where(ok, a2, 1.0)), 2 * LOG_MIN)


def make_tsym_dX_one_safe(model, chi, reps, nG, form="diff"):
    """Forma diff con UN elemento del grupo por pareja (coste fijo por pareja, independiente de |G|).
    Lista L = representantes repetidos según su multiplicidad (|L| = |G| − 1); la pareja k usa L[(k + off) % |L|] (off
    aleatorio por lote: estratificado).  Peso de la pareja: m_g / (|G| n_g), n_g = nº de parejas del lote con ese g →
    E[Σ_k peso_k D_g(k)] = (1/|G|) Σ_g m_g (X_g − P) exactamente.
    dX(params, s, t, lq, K, key) -> (L_X, val_X) como make_tsym_dX."""
    L = [(pm, sg_, m) for pm, sg_, m in reps for _ in range(m)]
    PERM = jnp.asarray(np.stack([pm for pm, _, _ in L])); SGN = jnp.asarray(np.array([s_ for _, s_, _ in L]))
    MREP = jnp.asarray(np.array([m for _, _, m in L], float))
    RID = np.array([ri for ri, (_, _, m) in enumerate(reps) for _ in range(m)]); RID = jnp.asarray(RID)
    nL = len(L); nR = len(reps)
    rep = lambda x, K: jnp.repeat(x, K, axis=0)

    def dX(params, s, t, lq, K, key):
        Pn = t.shape[0]
        off = jax.random.randint(key, (), 0, nL)
        li = (jnp.arange(Pn) + off) % nL
        perm = PERM[li]; sgn = SGN[li][:, None]; rid = RID[li]
        counts = jnp.zeros(nR).at[rid].add(1.0)
        mult = jnp.asarray(np.array([m for _, _, m in reps], float))
        wk = mult[rid] / (nG * counts[rid])                                            # m_g / (|G| n_g)
        lA_s, M_s = model.apply({"params": params}, s); lA_t, M_t = model.apply({"params": params}, t)
        ln_s = log_norm(M_s, chi); ln_t = log_norm(M_t, chi)
        lG_st = log_ov(jax.tree_util.tree_map(lambda x: rep(x, K), M_s), M_t, chi) - 0.5 * (rep(ln_s, K) + ln_t)   # log G(s,t)
        lw = sg(2.0 * jnp.real(lA_t) - lq)
        S = rep(s, K); lA_sr = rep(lA_s, K)
        gs = sgn * jnp.take_along_axis(S, perm, axis=1); gt = sgn * jnp.take_along_axis(t, perm, axis=1)
        lA_gs, M_gs = model.apply({"params": params}, gs); lA_gt, M_gt = model.apply({"params": params}, gt)
        lG_g = log_ov(M_gt, M_gs, chi) - 0.5 * (log_norm(M_gt, chi) + log_norm(M_gs, chi))                # log G(σt,σs)
        w = sg(jnp.exp(lw + 2.0 * jnp.real(lG_st)))
        h = sg(jnp.exp(lw + (lA_gt - lA_t) + jnp.conj(lA_gs - lA_sr) + lG_st + lG_g))
        logF = lA_sr + jnp.conj(lA_t) + lG_st + lA_gt + jnp.conj(lA_gs) + lG_g
        logP = 2.0 * jnp.real(lA_sr) + 2.0 * jnp.real(lA_t) + 2.0 * jnp.real(lG_st)
        term = jnp.real(h * logF); val = jnp.real(h)
        if form == "parts":                                    # piezas por pareja para make_tsym_dX_beta
            return wk, term, val, w, w * logP
        if form == "diff":                                     # direct: Σ m X_g / |G| (la P va aparte con peso 1/|G|)
            term = term - w * logP; val = val - w
        return jnp.sum(sg(wk) * term), sg(jnp.sum(wk * val))
    return dX


def make_tsym_dX_beta_safe(model, chi, reps, nG):
    """Un g por pareja con variable de control de β óptimo:  P̂_G = c_β P̂ + Σ_k w_k (h_k − β w_k),  c_β = 1/|G| + β (|G|−1)/|G|
    (β = 1: diff1; β = 0: direct1; insesgado para todo β fijo).  β = cov(h, w)/var(w) en el lote, sin gradiente (sesgo O(1/M)).
    dX(params, s, t, lq, K, key) -> (L_X, val_X, β); el que llama pondera la pérdida de P con sg(c_β)."""
    base = make_tsym_dX_one_safe(model, chi, reps, nG, form="parts")

    def dX(params, s, t, lq, K, key):
        wk, hterm, hval, w, wlogP = base(params, s, t, lq, K, key)
        x = hval; y = w
        beta = sg(jnp.mean((x - x.mean()) * (y - y.mean())) / jnp.maximum(jnp.var(y), jnp.finfo(y.dtype).tiny))  # 1e-300 is 0 in float32
        L = jnp.sum(sg(wk) * (hterm - beta * wlogP))
        V = sg(jnp.sum(wk * (hval - beta * w)))
        return L, V, beta
    return dX
