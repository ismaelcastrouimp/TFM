"""
src_renyi/mps_ancilla/lowvar_ov.py
==================================
Gradiente "combinado" de baja varianza (energía en forma VMC + pureza inclinada con cascarón exacto y forma simétrica)
para CUALQUIER ancilla con solape contraíble (MPS serpentina, SBS, árbol), con el solape como argumento como en
anc_generic.py:   ov(M1, M2) = Σ_a Φ_1(a) Φ_2(a)*  (= ⟨Φ_2|Φ_1⟩).
Mismas fórmulas que vmc_energy.make_energy_terms_vmc y purity_lowvar.make_lowvar_purity (que usan
mps_overlap_aligned fijo); aquí sirven para el TFIM 2D (gap_mc_2d.py --eform vmc --pest lowvar --psym 1).

  make_energy_terms_vmc_ov(model, H, ov)                      -> terms(params, s, Ebar, Mtot) -> (L_E, ΣReE/Mtot)
  make_lowvar_purity_ov(model, N, T, ov, kappas, K, dsh, sym) -> loss(params, s, t, lq, K_, den=None, base=None)
"""
import numpy as np
import jax
import jax.numpy as jnp

from .generic_eloc import _sign_map
from .purity_lowvar import shell_flips
from .tilted_loss import make_mix_logq

sg = jax.lax.stop_gradient
tmap = jax.tree_util.tree_map
LOGF_MIN = -80.0
TINY = 1e-30
import os
DEBUG = os.environ.get("LOWVAR_DEBUG", "0") == "1"   # diagnóstico de rangos en 32 bits (jax.debug.print)
LOGW_MAX = 60.0                       # exponente máximo de un peso de importancia (e^60 ≈ 1e26; en float32 e^89 = inf)


def _safe_exp(x):
    """exp de un log-peso sin desbordar en 32 bits: acotado por arriba y 0 si no es finito (inf - inf, NaN)."""
    return jnp.where(jnp.isfinite(x), jnp.exp(jnp.minimum(x, LOGW_MAX)), 0.0)


def _rep(M, K):
    return tmap(lambda x: jnp.repeat(x, K, axis=0), M)


def make_energy_terms_vmc_ov(model, H, ov, lov=None):
    """lov(M1, M2) -> log Σ Φ_1 Φ_2* (complejo): si se da, los cocientes se forman en log (32 bits sin desbordar)."""
    if lov is not None:
        return _make_energy_terms_vmc_log(model, H, lov)
    return _make_energy_terms_vmc_ov(model, H, ov)


def _make_energy_terms_vmc_log(model, H, lov):
    conv = _sign_map(H)
    Hj = H.to_jax_operator()
    Hj.get_conn_padded(jnp.ones((1, H.hilbert.size)))
    lnorm = lambda M: jnp.real(lov(M, M))

    def vmc_local(params, s, Ebar):
        s = sg(s)
        B, N = s.shape
        sp, mels = Hj.get_conn_padded(conv(s))
        C = sp.shape[1]
        sp = sp.reshape(B * C, N).astype(s.dtype)
        lA, Mt = model.apply({"params": params}, s)
        lAp, Mp = model.apply({"params": params}, sp)
        Mp = tmap(sg, Mp); lAp = sg(lAp)
        ln2 = lnorm(Mt); ln2p = sg(lnorm(Mp))
        logG = lov(Mp, _rep(Mt, C)) - 0.5 * (jnp.repeat(ln2, C) + ln2p)
        m = mels.reshape(-1)
        term = jnp.exp(lAp - sg(jnp.repeat(lA, C)) + logG)
        HPsi = jnp.sum(jnp.where(m != 0, m * term, 0.0).reshape(B, C), axis=1)
        Gd = jnp.exp(lov(tmap(sg, Mt), Mt) - 0.5 * (ln2 + sg(ln2)))
        bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
        l = 2.0 * jnp.real(bra * (HPsi - Ebar * Gd))
        return l, sg(jnp.real(HPsi))

    def terms(params, s, Ebar, Mtot):
        l, ReE = vmc_local(params, s, Ebar)
        return jnp.sum(l) / Mtot, jnp.sum(ReE) / Mtot
    return terms


def _make_energy_terms_vmc_ov(model, H, ov):
    """Como vmc_energy.make_energy_terms_vmc: l(s) = 2 Re[ bra (HΨ(s) − Ebar G_d) ] con las conexiones congeladas."""
    conv = _sign_map(H)
    Hj = H.to_jax_operator()
    Hj.get_conn_padded(jnp.ones((1, H.hilbert.size)))

    def vmc_local(params, s, Ebar):
        s = sg(s)
        B, N = s.shape
        sp, mels = Hj.get_conn_padded(conv(s))
        C = sp.shape[1]
        sp = sp.reshape(B * C, N).astype(s.dtype)
        lA, Mt = model.apply({"params": params}, s)
        lAp, Mp = model.apply({"params": params}, sp)
        Mp = tmap(sg, Mp); lAp = sg(lAp)
        n2 = jnp.real(ov(Mt, Mt))
        n2p = sg(jnp.real(ov(Mp, Mp)))
        O = ov(Mp, _rep(Mt, C))
        G = O / jnp.sqrt(jnp.repeat(n2, C) * n2p)
        ratio = jnp.exp(lAp - sg(jnp.repeat(lA, C)))
        m = mels.reshape(-1)
        HPsi = jnp.sum(jnp.where(m != 0, m * ratio * G, 0.0).reshape(B, C), axis=1)
        if DEBUG:
            jax.debug.print("E: max dlA {a} min n2 {b} min n2p {c} max|ratio| {d} max|HPsi| {e} nonfinite G {f}",
                            a=jnp.max(jnp.real(lAp - jnp.repeat(lA, C))), b=jnp.min(n2), c=jnp.min(n2p),
                            d=jnp.max(jnp.abs(ratio)), e=jnp.max(jnp.abs(HPsi)), f=jnp.sum(~jnp.isfinite(G)))
        Od = ov(tmap(sg, Mt), Mt)
        Gd = Od / jnp.sqrt(n2 * sg(n2))
        bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
        l = 2.0 * jnp.real(bra * (HPsi - Ebar * Gd))
        return l, sg(jnp.real(HPsi))

    def terms(params, s, Ebar, Mtot):
        l, ReE = vmc_local(params, s, Ebar)
        return jnp.sum(l) / Mtot, jnp.sum(ReE) / Mtot
    return terms


def make_lowvar_purity_ov(model, N, T, ov, kappas, K, dsh=1, cv_t=False, sym=True, lov=None):
    """Como purity_lowvar.make_lowvar_purity (todo el espacio, cascarón exacto Hamming <= dsh; TFIM: dsh=1).
    lov: log-solape (ver make_energy_terms_vmc_ov); si se da, log f se calcula en log."""
    def pair_logs_log(params, s, t, Kk):
        lA_s, M_s = model.apply({"params": params}, s)
        lA_t, M_t = model.apply({"params": params}, t)
        ln_s = jnp.real(lov(M_s, M_s)); ln_t = jnp.real(lov(M_t, M_t))
        logf = 2.0 * jnp.real(lov(M_t, _rep(M_s, Kk))) - ln_t - jnp.repeat(ln_s, Kk)
        return 2.0 * jnp.real(lA_s), 2.0 * jnp.real(lA_t), jnp.maximum(logf, LOGF_MIN)

    def pair_logs(params, s, t, Kk):
        if lov is not None:
            return pair_logs_log(params, s, t, Kk)
        lA_s, M_s = model.apply({"params": params}, s)
        lA_t, M_t = model.apply({"params": params}, t)
        n_s = jnp.real(ov(M_s, M_s)); n_t = jnp.real(ov(M_t, M_t))
        o = ov(M_t, _rep(M_s, Kk))
        # En 32 bits |o|^2 puede dar 0 (muchos sitios distintos): log 0 = -inf y, en el gradiente, 0·inf = NaN aunque
        # se acote después.  Doble where: el argumento del log nunca es 0 y esas parejas (peso ~0) quedan en LOGF_MIN.
        o2 = jnp.abs(o) ** 2
        ok = o2 > TINY
        logf = jnp.where(ok, jnp.log(jnp.where(ok, o2, 1.0)) - jnp.log(n_t) - jnp.repeat(jnp.log(n_s), Kk), LOGF_MIN)
        logf = jnp.maximum(logf, LOGF_MIN)
        return 2.0 * jnp.real(lA_s), 2.0 * jnp.real(lA_t), logf

    mix_logq = make_mix_logq(model)
    Fl = jnp.asarray(shell_flips(N, dsh)) if dsh >= 0 else None
    nF = 0 if Fl is None else Fl.shape[0]
    J = len(kappas); comp = np.arange(K) % J
    loga = np.log(np.bincount(comp, minlength=J) / K); logks = np.log(np.asarray(kappas, float))

    def loss(params, s, t, lq, K_=None, den=None, base=None):
        M = s.shape[0]
        lps, lpt, logf = pair_logs(params, s, t, K)
        dd = jnp.sum(t != jnp.repeat(s, K, axis=0), axis=1)
        far = (dd > dsh).astype(lpt.dtype)
        if DEBUG:
            xw = lpt + logf - lq
            jax.debug.print("P: max logw {a} min lq {b} max lpt {c} max logf {d} nonfinite x {e}", a=jnp.max(jnp.where(far > 0, xw, -1e30)),
                            b=jnp.min(lq), c=jnp.max(lpt), d=jnp.max(logf), e=jnp.sum(~jnp.isfinite(xw)))
        w = _safe_exp(sg(lpt + logf - lq)) * far
        W = w.reshape(M, K)
        Zs = W.mean(1)
        L = jnp.sum(w * (logf if sym else lpt + logf)) / (M * K)
        if nF:
            tsh = (s[:, None, :] * Fl[None]).reshape(-1, N)
            _, lpt_sh, logf_sh = pair_logs(params, s, tsh, nF)
            wsh = _safe_exp(sg(lpt_sh + logf_sh))
            Zs = Zs + wsh.reshape(M, nF).sum(1)
            L = L + jnp.sum(wsh * (logf_sh if sym else lpt_sh + logf_sh)) / M
        P_hat = Zs.mean()
        den = sg(P_hat) if den is None else den
        base = sg(P_hat) if base is None else base
        L = L + (2.0 if sym else 1.0) * jnp.sum(sg(Zs - base) * lps) / M
        if cv_t and not sym:
            lq_live, _ = mix_logq(params, jnp.repeat(s, K, axis=0), t, logks, loga)
            beta = (W.sum(1, keepdims=True) - W) / (K - 1)
            L = L - jnp.sum(sg(beta).reshape(-1) * lq_live) / (M * K)
        ess = jnp.mean(W.sum(1) ** 2 / jnp.maximum((W ** 2).sum(1), 1e-300)) / K
        frac_far = jnp.mean(W.mean(1)) / P_hat
        return T * L / den, (P_hat, ess, jnp.mean(dd), frac_far)
    return loss
