"""
tfim_obs_extra.py
=================
Observables nuevos de redes TFIM ya entrenadas (ARViT + ancilla MPS, models_alt), por MC con muestreo autorregresivo
exacto.  Purificacion |Psi> = sum_s A_s |s> |phi_s>,  p(s) = |A_s|^2,  phi^_s = phi_s / |phi_s|,
rho(s,t) = A_s conj(A_t) <phi^_t|phi^_s>.

1) Fluctuacion de energia  Var H = <H^2> - <H>^2  (NO es T^2 C en el MRE).
   (H x 1)|Psi> = sum_u |u> sum_s H_us A_s |phi^_s>  ->  <H^2> = E_u ||V(u)||^2,  V(u) = sum_s H_us (A_s/A_u) phi^_s,
   con s en {u, u^i}: N+1 pasadas de la red y la matriz de Gram (N+1)x(N+1) de las ancillas por muestra.
   E_loc(u) = <phi^_u|V(u)>  ->  Var H = Var_p(E_loc) + E_u ||V_perp(u)||^2  (parte clasica + parte de la ancilla).
2) Informacion mutua de Renyi-2 entre bloques A, B de l sitios en el centro, separados d:  I2 = S2(A) + S2(B) - S2(AB).
   Matriz reducida entera: cada muestra s = (x, c) (x = s_AB) aporta la fila x de rho_AB:
   X[x, x'] = conj(r(s -> x'c)),  r(s -> t) = (A_t/A_s) <phi^_s|phi^_t>,  para los 2^{2l} x'.
   Tr rho^2 sin sesgo con el estadistico U:  P = (Re Tr(S S) - n) / (n (n-1)),  S = sum de las n filas
   (Tr X_k^2 = 1 para cada muestra, tambien tras trazar B o A).  rho_A, rho_B salen de S por traza parcial.
   Errores por jackknife de bloques (--nblk) sobre P y sobre I2 (errores correlacionados).
--exact (N <= 12): rho del modelo densa (4096 x 4096) y los mismos observables sin ruido, mas I2 entre mitades y Czz(r).
Uso:
  python scripts/tfim_obs_extra.py --N 100 --samples 8192 --ells 1 2 --dmax 6 \
      --run tl_T1.0:data/0/mps_N100/runs/params_tl_T1.0.msgpack:8 --out data/gap_arch/tfim_obs/n100_tl.json
"""
import argparse, json, os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from src_renyi.mps_ancilla.models_alt import build_alt_model
from src_renyi.mps_ancilla.models import mps_overlap_aligned
from src_renyi.mps_ancilla.ladder import load_params
from src_renyi.mps_ancilla.training import make_sampler

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, required=True)
ap.add_argument("--h_x", type=float, default=-1.5); ap.add_argument("--J_ZZ", type=float, default=-1.0)
ap.add_argument("--d", type=int, default=16); ap.add_argument("--blocks", type=int, default=2)
ap.add_argument("--samples", type=int, default=8192); ap.add_argument("--batch", type=int, default=1024, help="muestreo")
ap.add_argument("--max_cfg", type=int, default=1024, help="configuraciones por pasada de la red (memoria)")
ap.add_argument("--what", default="h2,i2", help="h2, i2 (separados por comas)")
ap.add_argument("--ells", type=int, nargs="+", default=[1, 2]); ap.add_argument("--dmax", type=int, default=6)
ap.add_argument("--nblk", type=int, default=32); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--exact", action="store_true", help="N <= 12: tambien rho densa del modelo")
ap.add_argument("--run", nargs="+", required=True, help="etiqueta:params:chi[:arch]  (T se lee de la etiqueta _T<x>)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
N = a.N
assert "/data/0/" not in os.path.abspath(a.out)
what = set(a.what.split(","))
print(f"N={N} dispositivos={jax.devices()} what={sorted(what)} ells={a.ells} dmax={a.dmax} samples={a.samples}", flush=True)


def gram(M):
    """M: (b, K, N, 2, chi, chi) -> G[b, I, J] = <phi_I|phi_J> (sin normalizar)."""
    b, K, _, _, chi, _ = M.shape
    v0 = jnp.zeros((b, K, K, chi, chi), jnp.complex128).at[:, :, :, 0, 0].set(1.0)

    def step(v, m):                                    # m: (b, K, 2, chi, chi);  v[b, I, J, x (ket J), y (bra I)]
        X = jnp.einsum("bIJxy,bJaxz->bIJazy", v, m)
        return jnp.einsum("bIJazy,bIayw->bIJzw", X, jnp.conj(m)), None

    v, _ = jax.lax.scan(step, v0, jnp.moveaxis(M, 2, 0))
    return v[..., 0, 0]


def blocks_for(ell, d):
    L = 2 * ell + d
    a0 = (N - L) // 2
    A = list(range(a0, a0 + ell)); B = list(range(a0 + ell + d, a0 + 2 * ell + d))
    return A, B, N - L                                   # N - L: separacion por el otro lado (PBC)


def jk(vals_fn, S_blk, n_blk):
    """Jackknife de bloques: vals_fn(S, n) -> array de cantidades."""
    S, n = S_blk.sum(0), n_blk.sum()
    full = vals_fn(S, n)
    K = len(n_blk)
    loo = np.array([vals_fn(S - S_blk[k], n - n_blk[k]) for k in range(K)])
    err = np.sqrt((K - 1) / K * ((loo - loo.mean(0)) ** 2).sum(0))
    return full, err


def purities(S, n, ell):
    nA = 2 ** ell
    S4 = S.reshape(nA, nA, nA, nA)                       # fila x = a + nA*b -> (b, a, b', a')
    SA = np.einsum("iaib->ab", S4); SB = np.einsum("aibi->ab", S4)
    u = lambda M: (np.real(np.trace(M @ M)) - n) / (n * (n - 1))
    return np.array([u(SA), u(SB), u(S)])


def i2_from_P(P):
    with np.errstate(invalid="ignore", divide="ignore"):
        S2 = -np.log(P)
    return np.concatenate([S2, [S2[0] + S2[1] - S2[2]]])   # S2A, S2B, S2AB, I2


res = json.load(open(a.out)) if os.path.exists(a.out) else []
done = {r["label"] for r in res}
for spec in a.run:
    parts = spec.split(":"); lab, pth, chi = parts[0], parts[1], int(parts[2])
    arch = ":".join(parts[3:]) if len(parts) > 3 else "vit:conv:r=1"
    if lab in done:
        print(f"[{lab}] ya hecho, salto", flush=True); continue
    T = float(lab.split("_T")[1].split("_")[0]) if "_T" in lab else None
    model = build_alt_model(N, chi, arch, a.d, 4, a.blocks)
    params = load_params(pth, model, N)
    fwd = jax.jit(lambda p, x: model.apply({"params": p}, x))
    sampler = make_sampler(model, N, a.batch)
    rec = dict(label=lab, T=T, params=pth, chi=chi, arch=arch, N=N, samples=a.samples)
    t0 = time.time()
    key = jax.random.PRNGKey(a.seed)
    S_all = []
    for _ in range(max(1, a.samples // a.batch)):
        key, sub = jax.random.split(key); S_all.append(np.asarray(sampler(params, sub)))
    S_all = np.concatenate(S_all)[:a.samples]; ns = len(S_all)
    blk = np.arange(ns) * a.nblk // ns                  # bloque de cada muestra
    rec["t_sample"] = time.time() - t0

    # ---------------- 1) Var H ----------------
    if "h2" in what:
        t1 = time.time(); K = N + 1
        flips = np.ones((K, N)); flips[np.arange(1, K), np.arange(N)] = -1

        @jax.jit
        def h2_chunk(p, s):
            b = s.shape[0]
            cfg = (s[:, None, :] * flips[None]).reshape(b * K, N)
            logA, M = model.apply({"params": p}, cfg)
            logA = logA.reshape(b, K); M = M.reshape((b, K) + M.shape[1:])
            G = gram(M)
            nrm = jnp.sqrt(jnp.real(jnp.diagonal(G, axis1=1, axis2=2)))
            Gh = G / (nrm[:, :, None] * nrm[:, None, :])
            diag = a.J_ZZ * jnp.sum(s * jnp.roll(s, -1, axis=1), axis=1)
            Hrow = jnp.concatenate([diag[:, None], jnp.full((b, N), a.h_x)], axis=1)
            c = Hrow * jnp.exp(logA - logA[:, :1])
            v2 = jnp.real(jnp.einsum("bI,bIJ,bJ->b", jnp.conj(c), Gh, c))
            eloc = jnp.einsum("bJ,bJ->b", Gh[:, 0, :], c)
            return eloc, v2

        bch = max(1, a.max_cfg // K)
        el, v2 = [], []
        for st in range(0, ns, bch):
            e_, v_ = h2_chunk(params, jnp.asarray(S_all[st:st + bch])); el.append(np.asarray(e_)); v2.append(np.asarray(v_))
        el, v2 = np.concatenate(el), np.concatenate(v2)
        e_r = np.real(el); anc = v2 - np.abs(el) ** 2

        def hstats(idx):
            E = e_r[idx].mean(); H2 = v2[idx].mean()
            return np.array([E / N, (H2 - E ** 2) / N, e_r[idx].var() / N, anc[idx].mean() / N])
        full = hstats(np.arange(ns))
        loo = np.array([hstats(blk != k) for k in range(a.nblk)])
        err = np.sqrt((a.nblk - 1) / a.nblk * ((loo - loo.mean(0)) ** 2).sum(0))
        for i, k in enumerate(["E_per_site", "varH_per_site", "varH_loc_per_site", "varH_anc_per_site"]):
            rec[k] = float(full[i]); rec[k + "_err"] = float(err[i])
        rec["Eloc_imag_mean"] = float(np.imag(el).mean()); rec["t_h2"] = time.time() - t1
        print(f"[{lab}] E/N={full[0]:+.5f}+-{err[0]:.5f}  VarH/N={full[1]:.5f}+-{err[1]:.5f} "
              f"(clasica {full[2]:.5f}, ancilla {full[3]:.5f})  ({rec['t_h2']:.0f} s)", flush=True)

    # ---------------- 2) I2 de bloques ----------------
    if "i2" in what:
        t1 = time.time(); rec["i2"] = []
        for ell in a.ells:
            D = 2 ** (2 * ell)
            pat = 2.0 * ((np.arange(D)[:, None] >> np.arange(2 * ell)[None, :]) & 1) - 1      # (D, 2l)
            for d in range(a.dmax + 1):
                A, B, dother = blocks_for(ell, d)
                if dother < 0:
                    continue
                AB = np.array(A + B)

                @jax.jit
                def i2_chunk(p, s):
                    b = s.shape[0]
                    cfg = jnp.repeat(s[:, None, :], D, axis=1).at[:, :, AB].set(jnp.asarray(pat)[None]).reshape(b * D, N)
                    logA_s, M_s = model.apply({"params": p}, s)
                    logA_t, M_t = model.apply({"params": p}, cfg)
                    Ms_r = jnp.repeat(M_s, D, axis=0)
                    ov = mps_overlap_aligned(M_t, Ms_r, chi)                 # <phi_s|phi_t>
                    n_t = jnp.real(mps_overlap_aligned(M_t, M_t, chi)); n_s = jnp.real(mps_overlap_aligned(M_s, M_s, chi))
                    r = jnp.exp(logA_t - jnp.repeat(logA_s, D)) * ov / jnp.sqrt(n_t * jnp.repeat(n_s, D))
                    x = jnp.sum(((s[:, AB] + 1) / 2).astype(jnp.int32) << jnp.arange(2 * ell), axis=1)
                    return x, jnp.conj(r.reshape(b, D))

                bch = max(1, a.max_cfg // D)
                S_blk = np.zeros((a.nblk, D, D), np.complex128); n_blk = np.zeros(a.nblk)
                for st in range(0, ns, bch):
                    x, X = i2_chunk(params, jnp.asarray(S_all[st:st + bch])); x, X = np.asarray(x), np.asarray(X)
                    bb = blk[st:st + bch]
                    np.add.at(S_blk, (bb, x), X); np.add.at(n_blk, bb, 1)
                full, err = jk(lambda S, n: i2_from_P(purities(S, n, ell)), S_blk, n_blk)
                Pf, Pe = jk(lambda S, n: purities(S, n, ell), S_blk, n_blk)
                rec["i2"].append(dict(ell=ell, d=d, A=A, B=B, d_other=dother,
                                      S2A=full[0], S2B=full[1], S2AB=full[2], I2=full[3],
                                      S2A_err=err[0], S2B_err=err[1], S2AB_err=err[2], I2_err=err[3],
                                      PAB=Pf[2], PAB_relerr=Pe[2] / abs(Pf[2])))
                print(f"[{lab}] l={ell} d={d}: S2A={full[0]:.4f} S2B={full[1]:.4f} S2AB={full[2]:.4f} "
                      f"I2={full[3]:+.5f}+-{err[3]:.5f}  (err rel P_AB {Pe[2] / abs(Pf[2]):.3f})", flush=True)
        rec["i2"] = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in q.items()} for q in rec["i2"]]
        rec["t_i2"] = time.time() - t1

    # ---------------- exacto (N <= 12) ----------------
    if a.exact:
        assert N <= 12
        t1 = time.time(); Dd = 2 ** N; idx = np.arange(Dd)
        allc = (2 * ((idx[:, None] >> np.arange(N)[None, :]) & 1) - 1).astype(np.float64)
        W = []
        for st in range(0, Dd, 256):
            logA, M = fwd(params, jnp.asarray(allc[st:st + 256]))
            vec = jnp.zeros((M.shape[0], 1, chi), jnp.complex128).at[:, 0, 0].set(1.0)
            for k in range(N):
                vec = jnp.einsum("bpx,baxy->bpay", vec, M[:, k]).reshape(M.shape[0], -1, chi)
            phi = vec[..., 0]; phi = phi / jnp.linalg.norm(phi, axis=1, keepdims=True)
            W.append(np.asarray(jnp.exp(logA)[:, None] * phi))
        W = np.concatenate(W)
        rho = W @ W.conj().T; tr = np.real(np.trace(rho)); rho /= tr
        from tfim_obs_n12_exact import dense_obs                              # mismas funciones que la referencia MRE
        rec["exact"] = dict(trace_raw=float(tr), **dense_obs(rho, N, a.J_ZZ, a.h_x, a.ells, a.dmax))
        rec["t_exact"] = time.time() - t1
        ex = rec["exact"]
        print(f"[{lab}] EXACTO: E/N={ex['E_per_site']:+.5f} VarH/N={ex['varH_per_site']:.5f} S2={ex['S2']:.4f} "
              f"I2(mitades)={ex['I2_half']:.4f}  ({rec['t_exact']:.0f} s)", flush=True)

    rec["secs"] = time.time() - t0
    res.append(rec)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
print("FIN", flush=True)
