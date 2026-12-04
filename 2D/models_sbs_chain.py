"""
2D/models_sbs_chain.py
======================
La ancilla string-bond (ModelSBS: n MPS por caminos distintos, ρ(s,t) = A(s)A*(t) Π_i G_i(s,t)) escrita como UNA sola
MPS de longitud n·N, para reutilizar sin cambios todo el código de MPS (energía genérica generic_eloc, pureza inclinada
tilted_loss, ρ exacta de training.make_loss_fns):

    al final de cada string se multiplica el último tensor por el proyector P0 = e0 e0^T (por la derecha), así que el
    enlace entre strings solo lleva el índice 0 y   e0^T [M^1 ... M^N P0] [M'^1 ... M'^N P0] ... e0 = Π_i Φ_i(a_i):
    |Φ_s⟩ = |φ_1(s)⟩ ⊗ ... ⊗ |φ_n(s)⟩,  ⟨Φ_t|Φ_s⟩ = Π_i ⟨φ_i(t)|φ_i(s)⟩  y  ‖Φ_s‖² = Π_i ‖φ_i(s)‖²,
    luego el solape normalizado de la cadena es exactamente Π_i G_i(s,t).
Mismos parámetros que ModelSBS (se cargan los mismos ficheros).  arch: "vit:sbs:..." como en models_sbs.py.
Con paths de una sola letra es la MPS en serpentina (el proyector final no cambia nada: el contorno ya es e0).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
import jax.numpy as jnp
from models_sbs import ModelSBS, build_model_sbs

jax.config.update("jax_enable_x64", True)


class ModelSBSChain(ModelSBS):
    def _ancilla(self, s, h):
        M = super()._ancilla(s, h)                                   # (B, n*N, 2, chi, chi)
        N, chi, n = self.N_sys, self.chi, len(self.paths)
        P0 = np.zeros((chi, chi)); P0[0, 0] = 1.0
        last = np.zeros(n * N, bool); last[N - 1::N] = True           # último tensor de cada string
        proj = jnp.einsum("bkaij,jl->bkail", M, jnp.asarray(P0))
        return jnp.where(jnp.asarray(last)[None, :, None, None, None], proj, M)


def build_model_sbs_chain(Lx, Ly, chi, arch, d=16, heads=4, blocks=2):
    m = build_model_sbs(Lx, Ly, chi, arch, d, heads, blocks)
    return ModelSBSChain(**{f: getattr(m, f) for f in m.__dataclass_fields__ if f not in ("parent", "name")})


def _test(Lx=3, Ly=3, chi=3, paths="rcR", seed=0):
    """ρ de la cadena (training.compute_rho) = ρ de ModelSBS (compute_rho_sbs), con parámetros perturbados."""
    from src_renyi.mps_ancilla.training import compute_rho
    from models_sbs import compute_rho_sbs
    from src_renyi.mps_ancilla.ladder import init_params
    N = Lx * Ly; D = 2 ** N
    arch = f"vit:sbs:r=1,win=plus,paths={paths}"
    m0 = build_model_sbs(Lx, Ly, chi, arch); m1 = build_model_sbs_chain(Lx, Ly, chi, arch)
    p = init_params(m0, N, seed)
    lv, td = jax.tree_util.tree_flatten(p)
    ks = jax.random.split(jax.random.PRNGKey(seed + 1), len(lv))
    p = jax.tree_util.tree_unflatten(td, [x + 0.3 * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(lv, ks)])
    idx = np.arange(D); all_s = jnp.asarray((2 * ((idx[:, None] >> np.arange(N)[None, :]) & 1) - 1).astype(np.float64))
    r0 = np.asarray(compute_rho_sbs(m0, p, all_s)); r1 = np.asarray(compute_rho(m1, p, all_s, None))
    err = np.abs(r0 - r1).max() / np.abs(r0).max()
    print(f"cadena SBS {Lx}x{Ly} chi={chi} paths={paths}: max|Δρ|/max|ρ| = {err:.1e}  (Tr ρ = {np.trace(r1).real:.6f})")
    return err < 1e-10


if __name__ == "__main__":
    ok = _test() and _test(paths="r") and _test(Lx=4, Ly=3, chi=2, paths="rc")
    print("TODO OK" if ok else "FALLO")
