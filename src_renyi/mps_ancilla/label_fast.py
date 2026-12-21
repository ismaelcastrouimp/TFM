"""
src_renyi/mps_ancilla/label_fast.py
===================================
Contracción en log (safe_logs.log_ov) de la ancilla CON la etiqueta de Sz (sz_label.SzLabelModel) sin recorrer los
L sitios de la etiqueta.  Los tensores de la etiqueta son one-hot, T^a[i, j] = δ_{a, bit} δ_{i0} δ_{j0}, así que tras
los N sitios del sistema (vector v normalizado, escala l_N) el primer sitio de etiqueta deja v' = v[0,0] δ(bit₁, bit₂) e₀₀
y los siguientes solo multiplican por δ(bit₁, bit₂).  Reproduciendo la renormalización de safe_logs._contract_log:
  - etiquetas iguales (q₁ = q₂):  log_ov = log v[0,0] + l_N            (si v[0,0] = 0: LOGF_MIN/2 + l_N)
  - distintas:                     LOGF_MIN/2 + l_N [+ log|v[0,0]| si coincide el bit 0]   (no aparece con parejas del sector)
Mismo valor y gradiente que log_ov sobre el MPS con etiqueta (salvo redondeo); ahorra L/(N+L) de cada contracción.
  apply_nolabel(model, params, s) -> (logA, M sin etiqueta, q)      (model: SzLabelModel)
  log_ov_lab(M1, q1, M2, q2, chi), log_norm_lab(M, chi)
"""
import jax
import jax.numpy as jnp

from .safe_logs import LOGF_MIN

UNROLL = 1                      # desenrollado del scan de sitios (True = completo); mismas operaciones
REMAT = True                    # jax.checkpoint por sitio (False: guarda los intermedios; más memoria, menos cómputo)
REAL = False                    # True: tensores de la ancilla reales (AltModel los genera reales y los pasa a complejo);
                                # contracciones en aritmética real, mismo valor (log de un solape negativo = log|z| + iπ)


def set_unroll(u, remat=True):
    global UNROLL, REMAT
    UNROLL = u
    REMAT = remat


FUSED = False                   # True (con REAL): contracción con el kernel de Pallas de fused_contract (mismo valor)


def set_real(real, fused=False):
    global REAL, FUSED
    REAL = bool(real)
    FUSED = bool(fused) and REAL


def _clog(z):
    """log complejo también para z real (z < 0 -> log|z| + iπ, como el log complejo de z + 0i)."""
    if jnp.iscomplexobj(z):
        return jnp.log(z)
    return jnp.log(z.astype(jnp.result_type(z.dtype, jnp.complex64)))


def _contract_log_v(M1, M2, chi):
    """Como safe_logs._contract_log pero devuelve (v[:, 0, 0], l) con v el vector normalizado tras el último sitio."""
    if FUSED and not jnp.iscomplexobj(M1):
        from .fused_contract import contract_log_v
        return contract_log_v(M1, M2, chi)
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

    (v, l), _ = jax.lax.scan(jax.checkpoint(step) if REMAT else step, (v0, jnp.zeros(P, jnp.real(v0).dtype)),
                             (jnp.moveaxis(M1, 1, 0), jnp.moveaxis(M2, 1, 0)), unroll=UNROLL)
    return v[:, 0, 0], l


def log_ov_lab(M1, q1, M2, q2, chi):
    """= safe_logs.log_ov(M1 ⊕ etiqueta(q1), M2 ⊕ etiqueta(q2)) con M sin los sitios de etiqueta; q: carga entera (P,)."""
    z, l = _contract_log_v(M1, M2, chi)
    a2 = jnp.abs(z) ** 2
    nz = a2 > 0
    same = q1 == q2
    # etiquetas iguales: log z + l (la renormalización del sitio de etiqueta deja |z'| = 1 > TINY)
    lz = _clog(jnp.where(nz, z, 1.0))
    v_same = jnp.where(nz, lz + l, LOGF_MIN / 2 + l)
    # distintas: el vector se anula en el primer bit distinto; antes, el primer sitio de etiqueta suma log|z| si su bit coincide
    b0 = (q1 % 2) == (q2 % 2)
    v_diff = LOGF_MIN / 2 + l + jnp.where(b0 & nz, jnp.real(lz), 0.0)
    return jnp.where(same, v_same, v_diff)


def log_norm_lab(M, chi):
    z, l = _contract_log_v(M, M, chi)
    nz = jnp.abs(z) ** 2 > 0
    if REAL:                                       # Re log z = log|z| (también si el redondeo deja z < 0)
        return jnp.where(nz, jnp.log(jnp.abs(jnp.where(nz, z, 1.0))) + l, LOGF_MIN / 2 + l)
    return jnp.where(nz, jnp.real(jnp.log(jnp.where(nz, z, 1.0))) + l, LOGF_MIN / 2 + l)


def charge(s, N):
    return jnp.round((jnp.sum(s, -1) + N) / 2).astype(jnp.int32)


def apply_nolabel(model, params, s):
    """model: SzLabelModel.  (logA, M sin etiqueta, q)."""
    logA, M = model._m.apply({"params": params}, s)
    return logA, (jnp.real(M) if REAL else M), charge(s, model._N)
