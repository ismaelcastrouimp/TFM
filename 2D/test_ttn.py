"""
2D/test_ttn.py
==============
Comprueba la ancilla árbol (models_ttn.py) y las funciones genéricas (anc_generic.py):
  1) árbol: cubre todos los sitios una vez, N-1 nodos, raíz = toda la red.
  2) solape ttn_overlap = solape por fuerza bruta (Φ_s(a) contraído para cada a, 2^N configuraciones de ancilla), 3x3.
  3) copy-init: ρ = 1/2^N.   4) parámetros perturbados: ρ hermítica, Tr ρ = 1, autovalores >= 0.
  5) anc_generic con el solape de MPS = generic_eloc / tilted_loss / training.make_loss_fns (mismo lote), conv2d 3x3.
Uso: JAX_PLATFORMS=cpu python 2D/test_ttn.py
"""
import os, sys, itertools
sd = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(sd, "..")); sys.path.insert(0, sd)
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from models_ttn import build_tree, make_ttn_overlap, build_model_ttn
from models2d import build_model_2d
from src_renyi.mps_ancilla.anc_generic import (make_energy_terms_ov, make_tilted_purity_ov, make_loss_fns_ov,
                                               compute_rho_ov)
from src_renyi.mps_ancilla.generic_eloc import make_energy_terms
from src_renyi.mps_ancilla.tilted_loss import make_tilted_purity, make_mix_partners
from src_renyi.mps_ancilla.training import make_loss_fns, make_sampler
from src_renyi.mps_ancilla.models import mps_overlap_aligned
from src_renyi.mps_ancilla.ladder import init_params
from src_renyi.mps_ancilla.block_ed2d import tfim2d_terms, dense2d

ok = True
Lx, Ly, chi = 3, 3, 3; N = Lx * Ly; D = 2 ** N
idx = np.arange(D); all_s = jnp.asarray((2 * ((idx[:, None] >> np.arange(N)[None, :]) & 1) - 1).astype(np.float64))

# 1) árbol
for (lx, ly) in ((3, 3), (4, 4), (3, 4), (4, 5)):
    tr = build_tree(lx, ly)
    leaves = sorted(c[1] for a, b, _ in tr for c in (a, b) if c[0] == "leaf")
    good = leaves == list(range(lx * ly)) and len(tr) == lx * ly - 1 and sorted(tr[-1][2]) == list(range(lx * ly))
    ok &= good; print(f"1) árbol {lx}x{ly}: {len(tr)} nodos, hojas completas: {good}", flush=True)


def perturb(p, eps, seed):
    lv, td = jax.tree_util.tree_flatten(p); ks = jax.random.split(jax.random.PRNGKey(seed), len(lv))
    return jax.tree_util.tree_unflatten(td, [x + eps * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(lv, ks)])


model = build_model_ttn(Lx, Ly, chi, "vit:ttn:r=1,win=plus,nw=16")
ov = make_ttn_overlap(Lx, Ly)
p0 = init_params(model, N, 1)
p = perturb(p0, 0.3, 2)

# 2) solape frente a fuerza bruta
s = all_s[:4]
_, M = model.apply({"params": p}, s)
tree = build_tree(Lx, Ly)


def amp(Mb, a):
    """Φ(a) para una muestra: contracción explícita del árbol con la configuración de ancilla a."""
    v = [Mb["leaf"][k, a[k]] for k in range(N)]                    # (chi,)
    env = []
    for j, (ca, cb, _) in enumerate(tree):
        va = v[ca[1]] if ca[0] == "leaf" else env[ca[1]]
        vb = v[cb[1]] if cb[0] == "leaf" else env[cb[1]]
        env.append(jnp.einsum("plr,l,r->p", Mb["node"][j], va, vb))
    return env[-1][0]


confs = list(itertools.product((0, 1), repeat=N))
Phi = np.array([[complex(amp({k: v[b] for k, v in M.items()}, c)) for c in confs] for b in range(4)])
bf = np.array([Phi[i] @ Phi[j].conj() for i, j in ((0, 1), (2, 3), (1, 1), (3, 0))])
o = np.asarray(ov({k: v[jnp.array([0, 2, 1, 3])] for k, v in M.items()}, {k: v[jnp.array([1, 3, 1, 0])] for k, v in M.items()}))
err = np.abs(o - bf).max() / np.abs(bf).max(); ok &= err < 1e-10
print(f"2) solape del árbol frente a fuerza bruta (3x3, chi={chi}): error relativo {err:.1e}", flush=True)

# 3) copy-init: con las capas de salida de la ancilla a cero, ρ = 1/2^N exacta; con la inicialización aleatoria
#    pequeña (igual que en las MPS: rompe la simetría), solo aproximada
pz = {k: ({kk: (jnp.zeros_like(vv) if kk == "kernel" else vv) for kk, vv in v.items()}
          if (k == "leaf_out" or (k.startswith("node") and k.endswith("_out"))) else v) for k, v in p0.items()}
r0 = np.asarray(compute_rho_ov(model, pz, all_s, ov, chunk=64))
err = np.abs(r0 - np.eye(D) / D).max(); ok &= err < 1e-12
r0r = np.asarray(compute_rho_ov(model, p0, all_s, ov, chunk=64))
print(f"3) copy-init: max|ρ − 1/2^N| = {err:.1e} (salidas a cero);  {np.abs(r0r - np.eye(D) / D).max():.1e} con la "
      f"inicialización aleatoria (1/2^N = {1 / D:.1e})", flush=True)

# 4) ρ con parámetros perturbados
r = np.asarray(compute_rho_ov(model, p, all_s, ov, chunk=64))
lam = np.linalg.eigvalsh(0.5 * (r + r.conj().T))
herm, tr_, neg = np.abs(r - r.conj().T).max(), abs(np.trace(r) - 1), lam.min()
ok &= herm < 1e-12 and tr_ < 1e-12 and neg > -1e-12
print(f"4) perturbado: |ρ−ρ†| {herm:.1e}  |Tr ρ − 1| {tr_:.1e}  λ_min {neg:.1e}  S2 {-np.log(np.sum(lam ** 2)):.4f}", flush=True)

# 5) anc_generic con MPS = código de 1D
import netket as nk
from netket.operator.spin import sigmax, sigmaz
hi = nk.hilbert.Spin(1 / 2, N)
H = sum(t[3] * sigmaz(hi, t[1]) @ sigmaz(hi, t[2]) if t[0] == "zz" else t[2] * sigmax(hi, t[1]) for t in tfim2d_terms(Lx, Ly))
mm = build_model_2d(Lx, Ly, 4, "vit:conv2d:r=1,win=plus")
pm = perturb(init_params(mm, N, 3), 0.2, 4)
ovm = lambda A, B: mps_overlap_aligned(A, B, 4)
sm = make_sampler(mm, N, 64)(pm, jax.random.PRNGKey(0))
e1 = make_energy_terms(mm, 4, H)(pm, sm, 0.3, 64); e2 = make_energy_terms_ov(mm, H, ovm)(pm, sm, 0.3, 64)
t_, lq = make_mix_partners(mm, N, [0.05, 0.1, 0.2, 0.4, 1.0], 5)(pm, sm[:32], jax.random.PRNGKey(1))
q1 = make_tilted_purity(mm, N, 4, 3.0)(pm, sm[:32], t_, lq, 5); q2 = make_tilted_purity_ov(mm, N, 3.0, ovm)(pm, sm[:32], t_, lq, 5)
L1 = make_loss_fns(mm, all_s, dense2d(tfim2d_terms(Lx, Ly), Lx, Ly), 3.0, chunk=64)[0](pm)
L2 = make_loss_fns_ov(mm, all_s, dense2d(tfim2d_terms(Lx, Ly), Lx, Ly), 3.0, ovm, chunk=64)[0](pm)
d = max(abs(float(e1[0] - e2[0])), abs(float(e1[1] - e2[1])), abs(float(q1[0] - q2[0])), abs(float(q1[1][0] - q2[1][0])),
        abs(float(L1[0] - L2[0])))
ok &= d < 1e-10
print(f"5) anc_generic (solape MPS) = generic_eloc / tilted_loss / make_loss_fns: max diferencia {d:.1e}", flush=True)
print("TODO OK" if ok else "FALLO", flush=True)
