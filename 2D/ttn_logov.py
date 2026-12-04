"""
2D/ttn_logov.py
===============
Solape del árbol de tensores (models_ttn.make_ttn_overlap) en escala logarítmica, para entrenar en 32 bits:
cada entorno (hojas y nodos) se renormaliza y su escala se acumula en log, de modo que ni la norma ni el solape (que
pueden pasar de 1e±38) se construyen nunca.  Devuelve log Σ_a Φ_1(a) Φ_2(a)* (complejo); con una entrada a 0 da
LOGF_MIN/2 con gradiente 0 (doble where, como safe_logs).
  make_ttn_log_overlap(Lx, Ly) -> lov(M1, M2)
"""
import jax.numpy as jnp
from models_ttn import build_tree
from src_renyi.mps_ancilla.safe_logs import _safe_clog


def _nrm(E):
    s = jnp.sqrt(jnp.sum(jnp.abs(E) ** 2, axis=tuple(range(1, E.ndim))))
    s = jnp.where(s > 0, s, 1.0)
    return E / s.reshape((-1,) + (1,) * (E.ndim - 1)), jnp.log(s)


def make_ttn_log_overlap(Lx, Ly):
    tree = build_tree(Lx, Ly)

    def lov(M1, M2):
        L1, W1 = M1["leaf"], M1["node"]; L2, W2 = M2["leaf"], M2["node"]
        EL = jnp.einsum("pkai,pkaj->pkij", L1, jnp.conj(L2))                       # (P, N, chi, chi)
        sL = jnp.sqrt(jnp.sum(jnp.abs(EL) ** 2, axis=(2, 3))); sL = jnp.where(sL > 0, sL, 1.0)
        EL = EL / sL[:, :, None, None]; lL = jnp.log(sL)                            # (P, N)
        env, lenv = [], []
        for j, (a, b, _) in enumerate(tree):
            Ea, la = (EL[:, a[1]], lL[:, a[1]]) if a[0] == "leaf" else (env[a[1]], lenv[a[1]])
            Eb, lb = (EL[:, b[1]], lL[:, b[1]]) if b[0] == "leaf" else (env[b[1]], lenv[b[1]])
            X = jnp.einsum("pabc,pbe->paec", W1[:, j], Ea)
            Y = jnp.einsum("paec,pcf->paef", X, Eb)
            E, ls = _nrm(jnp.einsum("paef,pdef->pad", Y, jnp.conj(W2[:, j])))
            env.append(E); lenv.append(la + lb + ls)
        return _safe_clog(env[-1][:, 0, 0]) + lenv[-1]
    return lov
