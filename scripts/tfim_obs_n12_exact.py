"""
tfim_obs_n12_exact.py
=====================
Referencia exacta del MRE a N <= 12 (TFIM PBC, H = J_ZZ sum Z_i Z_i+1 + h_x sum X_i) por ED densa:
rho_MRE = sum_n p_n |n><n|,  p ∝ (c - E_n)_+  (raiz de minima F, block_ed.mre).  Observables (dense_obs, que usa
tambien tfim_obs_extra.py --exact con la rho del modelo):
  E/N, Var H / N, S2 total;  I2 = S2(A) + S2(B) - S2(AB) de bloques centrales de l sitios separados d (mismo
  convenio que tfim_obs_extra.blocks_for);  I2 entre mitades (A = 0..N/2-1, B = resto; S2(AB) = S2 total);
  Czz(r) = (1/N) sum_i <Z_i Z_i+r>, r = 1..N/2.
Uso: python scripts/tfim_obs_n12_exact.py --N 12 --T 0.1 0.2 ... --out data/gap_arch/tfim_obs/mre_N12_exact.json
"""
import argparse, json, os, sys
import numpy as np


def bits(N):
    idx = np.arange(2 ** N)
    return (2 * ((idx[:, None] >> np.arange(N)[None, :]) & 1) - 1).astype(np.float64)


def tfim_dense(N, J_ZZ=-1.0, h_x=-1.5):
    D = 2 ** N; idx = np.arange(D); s = bits(N)
    H = np.zeros((D, D))
    H[idx, idx] = J_ZZ * np.sum(s * np.roll(s, -1, axis=1), axis=1)
    for i in range(N):
        H[idx, idx ^ (1 << i)] += h_x
    return H


def reduced(rho, N, sites):
    """Traza parcial: deja `sites`.  Indice de configuracion = sum_i bit_i 2^i -> eje C del sitio i = N-1-i."""
    t = rho.reshape([2] * (2 * N))
    keep = set(sites)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    row = [letters[k] for k in range(N)]; col = [letters[N + k] for k in range(N)]
    for i in range(N):
        if i not in keep:
            col[N - 1 - i] = row[N - 1 - i]
    out_r = [row[N - 1 - i] for i in sorted(sites, reverse=True)]
    out_c = [col[N - 1 - i] for i in sorted(sites, reverse=True)]
    r = np.einsum("".join(row) + "".join(col) + "->" + "".join(out_r) + "".join(out_c), t)
    k = 2 ** len(sites)
    return r.reshape(k, k)


def s2(r):
    return float(-np.log(np.real(np.trace(r @ r))))


def blocks_for(N, ell, d):
    L = 2 * ell + d; a0 = (N - L) // 2
    return list(range(a0, a0 + ell)), list(range(a0 + ell + d, a0 + 2 * ell + d)), N - L


def dense_obs(rho, N, J_ZZ, h_x, ells=(1, 2, 3), dmax=6, H=None):
    if H is None:
        H = tfim_dense(N, J_ZZ, h_x)
    E = float(np.real(np.sum(rho * H.T)))
    H2 = float(np.real(np.sum(rho * (H @ H).T)))
    out = dict(E_per_site=E / N, varH_per_site=(H2 - E ** 2) / N, S2=s2(rho))
    s = bits(N); dg = np.real(np.diag(rho))
    out["Czz"] = [float(np.sum(dg * np.mean(s * np.roll(s, -r, axis=1), axis=1))) for r in range(1, N // 2 + 1)]
    half = list(range(N // 2))
    SA, SB = s2(reduced(rho, N, half)), s2(reduced(rho, N, list(range(N // 2, N))))
    out.update(S2_halfA=SA, S2_halfB=SB, I2_half=SA + SB - out["S2"])
    out["i2"] = []
    for ell in ells:
        for d in range(dmax + 1):
            A, B, dother = blocks_for(N, ell, d)
            if dother < 0:
                continue
            a_, b_, ab_ = s2(reduced(rho, N, A)), s2(reduced(rho, N, B)), s2(reduced(rho, N, A + B))
            out["i2"].append(dict(ell=ell, d=d, A=A, B=B, d_other=dother, S2A=a_, S2B=b_, S2AB=ab_, I2=a_ + b_ - ab_))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=12); ap.add_argument("--T", type=float, nargs="+", required=True)
    ap.add_argument("--h_x", type=float, default=-1.5); ap.add_argument("--J_ZZ", type=float, default=-1.0)
    ap.add_argument("--ells", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--dmax", type=int, default=6)
    ap.add_argument("--gibbs", action="store_true", help="tambien Gibbs (rho ∝ e^{-H/T}) como comparacion")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert "/data/0/" not in os.path.abspath(a.out)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from src_renyi.mps_ancilla.block_ed import mre
    N = a.N; H = tfim_dense(N, a.J_ZZ, a.h_x)
    ev, V = np.linalg.eigh(H)
    res = []
    for T in a.T:
        m = mre(ev, T)
        p = (np.abs(ev - ev[0]) < 1e-9 * max(1, abs(ev[0]))).astype(float) if T <= 0 else np.maximum(m["c"] - ev, 0)
        p /= p.sum()
        rho = (V * p) @ V.T
        r = dict(T=T, kind="MRE", F=m["F"], **dense_obs(rho, N, a.J_ZZ, a.h_x, a.ells, a.dmax, H))
        r["varH_spec_per_site"] = float((p @ ev ** 2 - (p @ ev) ** 2) / N)       # comprobacion
        res.append(r)
        msg = (f"N={N} T={T:.2f} MRE: E/N={r['E_per_site']:+.5f} VarH/N={r['varH_per_site']:.5f} S2={r['S2']:.4f} "
               f"I2(mitades)={r['I2_half']:.4f} I2(l=1,d=0)={r['i2'][0]['I2']:.4f}")
        if a.gibbs and T > 0:
            w = np.exp(-(ev - ev[0]) / T); w /= w.sum()
            g = dict(T=T, kind="Gibbs", **dense_obs((V * w) @ V.T, N, a.J_ZZ, a.h_x, a.ells, a.dmax, H))
            res.append(g); msg += f" | Gibbs VarH/N={g['varH_per_site']:.5f} I2(mitades)={g['I2_half']:.4f}"
        print(msg, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(N=N, J_ZZ=a.J_ZZ, h_x=a.h_x, results=res), open(a.out, "w"), indent=1)
