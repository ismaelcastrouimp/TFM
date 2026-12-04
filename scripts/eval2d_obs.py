"""
eval2d_obs.py
=============
Observables de redes TFIM 2D entrenadas con gap_mc_2d.py / gap_mc_2d_sym.py (serpentina MPS o árbol), en c64 con
solapes en escala logarítmica (safe_logs.log_ov, ttn_logov):
  - diagonales (muestras exactas del ARViT, p(s) = ρ(s,s)): ⟨M²⟩, ⟨M⁴⟩ (M = Σ σz), Binder U4 = 1 − ⟨M⁴⟩/(3⟨M²⟩²),
    χ = ⟨M²⟩/(N T);
  - energía y Var H con la matriz de Gram de las ancillas de las N+1 configuraciones conectadas por H:
    V(u) = Σ_s H_us (A_s/A_u) φ̂_s ;  ⟨H²⟩ = E_u ||V(u)||² ;  E_loc = ⟨φ̂_u|V(u)⟩ ;
    Var H = Var_p(E_loc) + E_u ||V_perp||²  (clásica + ancilla);
  - pureza por lote con el estimador del entreno (lowvar dsh=1, forma simétrica): S2 y varianza relativa por lote
    Var(P̂_lote)/P² (decide si haría falta el truco de cocientes por regiones).
Errores por jackknife de bloques.  Salida: una entrada por red en --out (json, se reanuda por etiqueta).
Uso: python scripts/eval2d_obs.py --L 6 --run etiqueta:params:chi:T:arch [...] --out data/gap_arch/2D/chi_scan/obs.json
"""
import argparse, json, os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..")); sys.path.insert(0, os.path.join(here, "..", "2D"))
ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, required=True); ap.add_argument("--h", type=float, default=-1.5)
ap.add_argument("--samples", type=int, default=16384); ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--gram_chunk", type=int, default=8); ap.add_argument("--nblk", type=int, default=32)
ap.add_argument("--Mp", type=int, default=256); ap.add_argument("--K", type=int, default=5); ap.add_argument("--p_batches", type=int, default=32)
ap.add_argument("--p_chunks", type=int, default=8); ap.add_argument("--seed", type=int, default=21)
ap.add_argument("--run", nargs="+", required=True, help="etiqueta:params:chi:T:arch")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert "/data/0/" not in os.path.abspath(a.out)
import numpy as np
import jax
import jax.numpy as jnp
from src_renyi.mps_ancilla.training import make_sampler
from src_renyi.mps_ancilla.tilted_loss import make_mix_partners
from src_renyi.mps_ancilla.ladder import init_params, load_params
from src_renyi.mps_ancilla.block_ed2d import nn_bonds
from src_renyi.mps_ancilla.lowvar_ov import make_lowvar_purity_ov
from src_renyi.mps_ancilla.models import mps_overlap_aligned
from src_renyi.mps_ancilla.safe_logs import log_ov
from models_sbs_chain import build_model_sbs_chain
from models2d import build_model_2d
from models_ttn import build_model_ttn, make_ttn_overlap
from ttn_logov import make_ttn_log_overlap

L = a.L; N = L * L; J, hx = -1.0, a.h
bonds = np.array(nn_bonds(L, L)); kap = [0.05, 0.1, 0.2, 0.4, 1.0]
res = json.load(open(a.out)) if os.path.exists(a.out) else []
done = {r["label"] for r in res}
for spec in a.run:
    lab, pth, chi, T, arch = spec.split(":", 4); chi = int(chi); T = float(T)
    if lab in done:
        print(f"[{lab}] ya hecho", flush=True); continue
    jax.config.update("jax_enable_x64", True)
    if ":ttn" in arch:
        model = build_model_ttn(L, L, chi, arch, 16, 4, 2); ov = make_ttn_overlap(L, L); lov = make_ttn_log_overlap(L, L)
    else:
        model = (build_model_sbs_chain if ":sbs" in arch else build_model_2d)(L, L, chi, arch, 16, 4, 2)
        ov = lambda M1, M2, chi=chi: mps_overlap_aligned(M1, M2, chi); lov = lambda M1, M2, chi=chi: log_ov(M1, M2, chi)
    params = load_params(pth, model, N)
    purity = make_lowvar_purity_ov(model, N, T, ov, kap, a.K, dsh=1, sym=True, lov=lov)
    mix = make_mix_partners(model, N, kap, a.K)
    sampler = make_sampler(model, N, a.batch)
    jax.config.update("jax_enable_x64", False)
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), jnp.float32), params)
    t0 = time.time(); key = jax.random.PRNGKey(a.seed)
    S = []
    for _ in range(a.samples // a.batch):
        key, k = jax.random.split(key); S.append(np.asarray(sampler(params, k)))
    S = np.concatenate(S); ns = len(S); blk = np.arange(ns) * a.nblk // ns
    M = S.sum(1); M2, M4 = M.astype(np.float64) ** 2, M.astype(np.float64) ** 4
    K = N + 1
    flips = np.ones((K, N), np.float32); flips[np.arange(1, K), np.arange(N)] = -1

    @jax.jit
    def gram_chunk(p, s):
        b = s.shape[0]
        cfg = (s[:, None, :] * flips[None]).reshape(b * K, N)
        lA, Mt = model.apply({"params": p}, cfg)
        lA = lA.reshape(b, K)
        Mt = jax.tree_util.tree_map(lambda x: x.reshape((b, K) + x.shape[1:]), Mt)
        I, Jx = np.meshgrid(np.arange(K), np.arange(K), indexing="ij"); I, Jx = I.ravel(), Jx.ravel()
        MI = jax.tree_util.tree_map(lambda x: x[:, I].reshape((b * K * K,) + x.shape[2:]), Mt)
        MJ = jax.tree_util.tree_map(lambda x: x[:, Jx].reshape((b * K * K,) + x.shape[2:]), Mt)
        lo = lov(MJ, MI).reshape(b, K, K)                       # log <φ_I|φ_J>
        ln = jnp.real(jnp.diagonal(lo, axis1=1, axis2=2))
        Gh = jnp.exp(lo - 0.5 * (ln[:, :, None] + ln[:, None, :]))
        diag = J * jnp.sum(s[:, bonds[:, 0]] * s[:, bonds[:, 1]], axis=1)
        Hrow = jnp.concatenate([diag[:, None], jnp.full((b, N), hx)], axis=1)
        c = Hrow * jnp.exp(lA - lA[:, :1])
        v2 = jnp.real(jnp.einsum("bI,bIJ,bJ->b", jnp.conj(c), Gh, c))
        el = jnp.einsum("bJ,bJ->b", Gh[:, 0, :], c)
        return el, v2

    el, v2 = [], []
    for st in range(0, ns, a.gram_chunk):
        e_, v_ = gram_chunk(params, jnp.asarray(S[st:st + a.gram_chunk])); el.append(np.asarray(e_)); v2.append(np.asarray(v_))
    el, v2 = np.concatenate(el), np.concatenate(v2); er = np.real(el).astype(np.float64); v2 = v2.astype(np.float64)
    anc = v2 - np.abs(el).astype(np.float64) ** 2

    def stats(idx):
        m2, m4 = M2[idx].mean(), M4[idx].mean(); E = er[idx].mean()
        return np.array([m2 / N ** 2, 1 - m4 / (3 * m2 ** 2), m2 / (N * T), E / N, (v2[idx].mean() - E ** 2) / N,
                         er[idx].var() / N, anc[idx].mean() / N])
    full = stats(np.arange(ns)); loo = np.array([stats(blk != k) for k in range(a.nblk)])
    err = np.sqrt((a.nblk - 1) / a.nblk * ((loo - loo.mean(0)) ** 2).sum(0))
    names = ["m2", "U4", "chi", "E_per_site", "varH_per_site", "varH_loc_per_site", "varH_anc_per_site"]
    rec = dict(label=lab, params=pth, chi=chi, arch=arch, T=T, L=L, samples=ns)
    for nm, v, e in zip(names, full, err):
        rec[nm] = float(v); rec[nm + "_err"] = float(e)
    rec["varH_over_2T2"] = rec["varH_per_site"] * N / (2 * T * T)
    # pureza por lote (estimador del entreno), S2 y varianza relativa por lote
    nc = a.p_chunks; mc = a.Mp // nc

    @jax.jit
    def p_batch(p, k):
        k1, k2 = jax.random.split(k)
        s = make_sampler(model, N, a.Mp)(p, k1); t, lq = mix(p, s, k2)
        return jnp.mean(jax.lax.map(lambda c: purity(p, c[0], c[1], c[2], a.K)[1][0],
                                    (s.reshape(nc, mc, N), t.reshape(nc, mc * a.K, N), lq.reshape(nc, mc * a.K))))
    Ps = []
    for _ in range(a.p_batches):
        key, k = jax.random.split(key); Ps.append(float(p_batch(params, k)))
    Ps = np.array(Ps)
    rec.update(S2=float(-np.log(Ps.mean())), S2_err=float(Ps.std(ddof=1) / np.sqrt(len(Ps)) / Ps.mean()),
               P_relvar_batch=float(Ps.var(ddof=1) / Ps.mean() ** 2), F_per_site=float(rec["E_per_site"] + 0.0))
    rec["F_per_site"] = rec["E_per_site"] - T * rec["S2"] / N
    rec["secs"] = time.time() - t0
    print(f"[{lab}] T={T} m2={rec['m2']:.4f}±{rec['m2_err']:.4f} U4={rec['U4']:.4f}±{rec['U4_err']:.4f} "
          f"E/N={rec['E_per_site']:.5f}±{rec['E_per_site_err']:.5f} VarH/(2T²)={rec['varH_over_2T2']:.3f} "
          f"S2={rec['S2']:.4f}±{rec['S2_err']:.4f} Var(P_lote)/P²={rec['P_relvar_batch']:.3f}  ({rec['secs']:.0f} s)", flush=True)
    res.append(rec); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
print("FIN", flush=True)
