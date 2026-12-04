"""
src_renyi/mps_ancilla/safe_logs.py
==================================
Entrenamiento en 32 bits (--dtype c64 / mixed) sin desbordamientos en las contracciones de la ancilla MPS.
Problemas en float32 (máximo ~3e38, mínimo normal ~1e-38):
  1. La escala global de la MPS no está fijada (solo se usan cocientes normalizados, G = <Φ_t|Φ_s>/sqrt(n_s n_t)) y
     deriva: redes de producción (6000 pasos en c128) traen n = <Φ|Φ> ~ 1e22 → n_s n_t, |<Φ_t|Φ_s>|^2 se desbordan;
     normalizar tensor a tensor tampoco sirve (n ~ 1e-26 con 24 sitios → n_s n_t = 0).
  2. Parejas muy distintas: |<Φ_t|Φ_s>|^2 = 0 → log 0 = -inf → 0·inf = NaN en el backward.
Arreglo: contracción con renormalización por sitio y escala acumulada en log (log_ov, log_norm): se trabaja con
log<Φ_2|Φ_1> (complejo) y log n, y los cocientes se forman en log (logG = log_ov - (log n_1 + log n_2)/2), sin construir
nunca n ni el solape.  Valor y gradiente idénticos a la versión directa (en exacto); el log de un solape nulo queda en
LOGF_MIN/2 con gradiente 0 (doble where).
  log_ov(M1, M2, chi) -> log Σ_a Φ_1(a) Φ_2(a)*  (complejo) ;  log_norm(M, chi) -> log <Φ|Φ> (real)
  make_pair_logs_safe(model, chi)        : como tilted_loss.make_pair_logs
  make_energy_terms_vmc_safe(model, chi, H): como vmc_energy.make_energy_terms_vmc
  enable_safe_logs(): sustituye ambas (tilted_loss, purity_lowvar, vmc_energy); trans_sym_safe usa log_ov/log_norm.
(En c128 no se activa: los resultados en 64 bits quedan idénticos a los de siempre.)
"""
import jax
import jax.numpy as jnp

LOGF_MIN = -80.0
TINY = 1e-30
sg = jax.lax.stop_gradient


def _contract_log(M1, M2, chi):
    """Contracción alineada (como models.mps_overlap_aligned) renormalizando el vector en cada sitio.
    Devuelve (z, l): Σ_a Φ_1(a) Φ_2(a)* = z · e^l, |z| <= 1 (componente final del vector normalizado)."""
    P = M1.shape[0]
    v0 = jnp.zeros((P, chi, chi), M1.dtype).at[:, 0, 0].set(1.0)

    def step(c, ms):
        v, l = c
        m1, m2 = ms
        X = jnp.einsum("pim,paij->pajm", v, m1)
        v = jnp.einsum("pajm,pamn->pjn", X, jnp.conj(m2))
        s = jnp.sqrt(jnp.sum(jnp.abs(v) ** 2, axis=(1, 2)))
        s = jnp.where(s > 0, s, 1.0)
        return (v / s[:, None, None], l + jnp.log(s)), None

    (v, l), _ = jax.lax.scan(jax.checkpoint(step), (v0, jnp.zeros(P, jnp.real(v0).dtype)),
                             (jnp.moveaxis(M1, 1, 0), jnp.moveaxis(M2, 1, 0)))
    return v[:, 0, 0], l


def _safe_clog(z):
    ok = jnp.abs(z) ** 2 > TINY
    return jnp.where(ok, jnp.log(jnp.where(ok, z, 1.0)), LOGF_MIN / 2)


def log_ov(M1, M2, chi):
    z, l = _contract_log(M1, M2, chi)
    return _safe_clog(z) + l


def log_norm(M, chi):
    return jnp.real(log_ov(M, M, chi))


def make_pair_logs_safe(model, chi):
    def pair_logs(params, s, t, K):
        lA_s, M_s = model.apply({"params": params}, s)
        lA_t, M_t = model.apply({"params": params}, t)
        ln_s = log_norm(M_s, chi); ln_t = log_norm(M_t, chi)
        Ms_r = jax.tree_util.tree_map(lambda x: jnp.repeat(x, K, axis=0), M_s)
        logf = 2.0 * jnp.real(log_ov(M_t, Ms_r, chi)) - ln_t - jnp.repeat(ln_s, K)
        return 2.0 * jnp.real(lA_s), 2.0 * jnp.real(lA_t), jnp.maximum(logf, LOGF_MIN)
    return pair_logs


def make_energy_terms_vmc_safe(model, chi, H):
    """Como vmc_energy.make_energy_terms_vmc (mismas fórmulas, conexiones congeladas), con los cocientes en log."""
    from .generic_eloc import _sign_map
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
        Mp = jax.tree_util.tree_map(sg, Mp); lAp = sg(lAp)
        ln2 = log_norm(Mt, chi)                                             # vivo (norma del bra)
        ln2p = sg(log_norm(Mp, chi))
        Mrep = jax.tree_util.tree_map(lambda x: jnp.repeat(x, C, axis=0), Mt)
        logG = log_ov(Mp, Mrep, chi) - 0.5 * (jnp.repeat(ln2, C) + ln2p)     # log[O / sqrt(n2 n2p)]
        m = mels.reshape(-1)
        term = jnp.exp(lAp - sg(jnp.repeat(lA, C)) + logG)                   # ratio · G sin desbordar
        HPsi = jnp.sum(jnp.where(m != 0, m * term, 0.0).reshape(B, C), axis=1)
        Mt_sg = jax.tree_util.tree_map(sg, Mt)
        Gd = jnp.exp(log_ov(Mt_sg, Mt, chi) - 0.5 * (ln2 + sg(ln2)))       # <Φ_s|sg Φ_s> / sqrt(n2 sg n2)
        bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
        l = 2.0 * jnp.real(bra * (HPsi - Ebar * Gd))
        return l, sg(jnp.real(HPsi))

    def terms(params, s, Ebar, Mtot):
        l, ReE = vmc_local(params, s, Ebar)
        return jnp.sum(l) / Mtot, jnp.sum(ReE) / Mtot
    return terms


def enable_safe_logs():
    """Sustituye make_pair_logs (tilted_loss, purity_lowvar) y make_energy_terms_vmc (vmc_energy) por las versiones en log.
    Llamar ANTES de importar por nombre esas funciones en el script (gap_mc_hybrid / gap_mc_tsym lo hacen así)."""
    from . import tilted_loss, purity_lowvar, vmc_energy
    tilted_loss.make_pair_logs = make_pair_logs_safe
    purity_lowvar.make_pair_logs = make_pair_logs_safe
    vmc_energy.make_energy_terms_vmc = make_energy_terms_vmc_safe


def overlap_rescaled(M1, M2, chi, _base=None):
    """(Lo usa 2D/gap_mc_2d.py --dtype c64 con la serpentina.)  Solape con cada tensor normalizado (sin gradiente):
    cambia la escala de cada Φ, no los cocientes.  Vale para redes pequeñas (4x4); para N grande usar log_ov/log_norm."""
    from . import models
    base = _base or models.mps_overlap_aligned

    def nz(M):
        n = jnp.sqrt(jnp.sum(jnp.abs(M) ** 2, axis=(-3, -2, -1), keepdims=True))
        return M / sg(jnp.where(n > 0, n, 1.0))
    return base(nz(M1), nz(M2), chi)
