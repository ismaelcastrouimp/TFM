"""
src_renyi/mps_ancilla/eloc_compact.py
=====================================
Energía VMC (safe_logs.make_energy_terms_vmc_safe, con la etiqueta de Sz analítica de label_fast) usando SOLO las
conexiones de get_conn_padded con elemento de matriz no nulo.  get_conn_padded rellena hasta el máximo de conexiones
(J1-J2: C = 2N + 1 = 41 a N=20) y el relleno (≈ 40 % a N=20) se contraía igual y luego se anulaba con un where.

Las conexiones no nulas de un trozo de B muestras se compactan en una lista plana de tamaño fijo B·cb (cb conexiones por
muestra de presupuesto, por defecto 28; media a N=20 ≈ 23–25.5, máximo teórico 1 + ⌊3N/2⌋).  Si un trozo tuviera más
conexiones no nulas que el presupuesto, lax.cond usa el camino completo (exacto).  HPsi(s) = Σ_{s'} m · term se suma con
segment_sum por muestra.  Mismo valor y gradiente que la versión con relleno (salvo el orden de la suma).
  make_energy_terms_compact(B, cb=28) -> terms(params, s, Ebar, Mtot)  (misma firma que vmc_energy)
"""
import jax
import jax.numpy as jnp

sg = jax.lax.stop_gradient


def make_energy_terms_compact(B, cb=28):
    from .generic_eloc import _sign_map
    from .label_fast import apply_nolabel, log_ov_lab, log_norm_lab
    from .tsym_fast import make_energy_terms_lab
    assert B["dtype"] == "c64", "compact: camino c64 con la etiqueta analítica (label_fast)"
    model, chi, H = B["model"], B["chi"], B["H"]
    conv = _sign_map(H)
    Hj = H.to_jax_operator()
    Hj.get_conn_padded(jnp.ones((1, H.hilbert.size)))
    full = make_energy_terms_lab(B)

    def common(params, s):
        lA, Mt, q = apply_nolabel(model, params, s)
        ln2 = log_norm_lab(Mt, chi)
        return lA, Mt, q, ln2

    def tail(params, s, Ebar, lA, Mt, q, ln2, HPsi, Mtot):
        Gd = jnp.exp(log_ov_lab(sg(Mt), q, Mt, q, chi) - 0.5 * (ln2 + sg(ln2)))
        bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
        l = 2.0 * jnp.real(bra * (HPsi - Ebar * Gd))
        return jnp.sum(l) / Mtot, jnp.sum(sg(jnp.real(HPsi))) / Mtot

    def compact(params, s, Ebar, Mtot, sp, mels):
        Bn, C, N = sp.shape
        L = Bn * cb
        mflat = mels.reshape(-1)
        nzm = mflat != 0
        idx = jnp.nonzero(nzm, size=L, fill_value=0)[0]                       # índices planos (b·C + c) de las no nulas
        valid = jnp.arange(L) < jnp.sum(nzm)
        row = idx // C
        spc = sp.reshape(Bn * C, N)[idx]
        mc = jnp.where(valid, mflat[idx], 0.0)
        lA, Mt, q, ln2 = common(params, s)
        lAp, Mp, qp = apply_nolabel(model, params, spc)
        Mp = sg(Mp); lAp = sg(lAp)
        ln2p = sg(log_norm_lab(Mp, chi))
        logG = log_ov_lab(Mp, qp, Mt[row], q[row], chi) - 0.5 * (ln2[row] + ln2p)
        term = jnp.exp(lAp - sg(lA[row]) + logG)
        HPsi = jax.ops.segment_sum(jnp.where(valid, mc * term, 0.0), row, num_segments=Bn)
        return tail(params, s, Ebar, lA, Mt, q, ln2, HPsi, Mtot)

    def terms(params, s, Ebar, Mtot):
        s = sg(s)
        Bn, N = s.shape
        sp, mels = Hj.get_conn_padded(conv(s))
        sp = sp.astype(s.dtype)
        over = jnp.sum(mels != 0) > Bn * cb
        return jax.lax.cond(over, lambda: full(params, s, Ebar, Mtot), lambda: compact(params, s, Ebar, Mtot, sp, mels))
    terms.cb = cb
    return terms
