"""
corr_split.py
=============
Reparto diagonal / coherente de las correlaciones de espín, J1-J2 / Heisenberg (Paulis, PBC), redes frente al MRE.
  C(r)     = (1/N) Σ_i <σ_i·σ_{i+r}> = C_zz(r) + C_xy(r)
  C_zz(r)  = (1/N) Σ_i <z_i z_{i+r}>                    (diagonal: media sobre s ~ p)
  C_xy(r)  = (1/N) Σ_i <X_i X_{i+r} + Y_i Y_{i+r}>       (E_loc del operador; = 2 Σ ρ(s, swap_{i,i+r} s) en pares antiparalelos)
El MRE conmuta con el espín total: C_zz = C/3, C_xy = 2C/3 exactamente (referencia de <spectra_dir>/..._obs.npz).
Coherencia de un intercambio a distancia d (pares antiparalelos i, i+d):
  η(d) = −E_s[ Re κ(s, swap_{i,i+d} s) ],   κ = ρ(s,t)/sqrt(ρ(s,s)ρ(t,t))
Referencia de η(d): MRE exacto en N pequeño (--exact_N).
Uso:
  python scripts/corr_split.py --exact_N 12 --J2 0.5 --T 1 2 3 --out X.json
  python scripts/corr_split.py --runs "data/gap_arch/j1j2_N20/J20.5_s15000/*T3.0_*.json" --out X.json
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--which", default="ema", choices=["ema", "last"])
ap.add_argument("--rs", type=int, nargs="*", default=[1, 2, 3]); ap.add_argument("--ds", type=int, nargs="*", default=[1, 2])
ap.add_argument("--M", type=int, default=1024); ap.add_argument("--n_batch", type=int, default=8)
ap.add_argument("--M_kappa", type=int, default=256); ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--exact_N", type=int, nargs="*", default=[]); ap.add_argument("--T", type=float, nargs="*", default=[])
ap.add_argument("--J2", type=float, default=0.0)
ap.add_argument("--spectra_dir", default="data/gap_arch/generic/spectra"); ap.add_argument("--out", required=True)
a = ap.parse_args()
import numpy as np
from src_renyi.mps_ancilla.block_ed import mre, mre_obs
assert "/data/0" not in os.path.abspath(a.out)
out = json.load(open(a.out)) if os.path.exists(a.out) else {}


def save():
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


# ---------- MRE exacto (N pequeño) ----------
for N in a.exact_N:
    D = 2 ** N; idx = np.arange(D); z = 1 - 2 * ((idx[:, None] >> np.arange(N)) & 1)
    H = np.zeros((D, D))
    for d, J in ((1, 1.0), (2, a.J2)):
        if J == 0:
            continue
        for i in range(N):
            j = (i + d) % N; H[idx, idx] += J * z[:, i] * z[:, j]
            an = z[:, i] != z[:, j]; H[idx[an], idx[an] ^ ((1 << i) | (1 << j))] += 2 * J
    ev, V = np.linalg.eigh(H)
    for T in a.T:
        m = mre(ev, T); p = np.maximum(m["c"] - ev, 0); p /= p.sum()
        rho = (V * p) @ V.T; dg = np.diag(rho); res = dict(N=N, T=T, J2=a.J2)
        for r in a.rs:
            zz = (z * np.roll(z, -r, 1)).mean(1); res[f"Czz{r}"] = float(dg @ zz)
            xy = 0.0
            for i in range(N):
                j = (i + r) % N; an = z[:, i] != z[:, j]
                xy += 2 * np.sum(rho[idx[an], idx[an] ^ ((1 << i) | (1 << j))])
            res[f"Cxy{r}"] = float(xy / N)
        for d in a.ds:
            num = den = 0.0
            for i in range(N):
                j = (i + d) % N; an = z[:, i] != z[:, j]; s = idx[an]; t = s ^ ((1 << i) | (1 << j))
                k = rho[s, t] / np.sqrt(dg[s] * dg[t] + 1e-300)
                num += dg[s] @ (-k); den += dg[s].sum()
            res[f"eta{d}"] = float(num / den)
        out[f"exact_N{N}_J2{a.J2}_T{T}"] = res
        print(f"exacto N={N} J2={a.J2} T={T}: " + " ".join(f"{k}={v:+.4f}" for k, v in res.items() if k[0] in "Ce"), flush=True)
    save()

if not a.runs:
    sys.exit(0)

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import netket as nk
from netket.operator.spin import sigmax, sigmay
from src_renyi.mps_ancilla.models_alt import build_alt_model
from src_renyi.mps_ancilla.models import mps_overlap_aligned
from src_renyi.mps_ancilla.ladder import load_params
from src_renyi.mps_ancilla.training import make_sampler
from src_renyi.mps_ancilla.generic_eloc import make_eloc

files = sorted({f for pat in a.runs for f in glob.glob(pat)})
for fj in files:
    r = json.load(open(fj)); ar = r["args"]; lab = os.path.basename(fj)[:-5]
    if ar.get("model") not in ("j1j2", "xxz"):
        continue
    N, T, chi, arch, J2 = ar["N"], ar["T"], ar["chi"], ar["arch"], ar.get("J2", 0.0)
    pf = fj[:-5] + ("_params_ema.msgpack" if a.which == "ema" else "_params.msgpack")
    t0 = time.time()
    model = build_alt_model(N, chi, arch, ar.get("d", 16), ar.get("heads", 4), ar.get("blocks", 2))
    p = load_params(pf, model, N); sampler = make_sampler(model, N, a.M)
    hi = nk.hilbert.Spin(1 / 2, N)
    el = {}
    for rr in a.rs:
        O = sum(sigmax(hi, i) @ sigmax(hi, (i + rr) % N) + sigmay(hi, i) @ sigmay(hi, (i + rr) % N) for i in range(N)) * (1.0 / N)
        el[rr] = jax.jit(make_eloc(model, chi, O))
    flips = {}
    for d in a.ds:
        sw = np.zeros((N, N)); sw[np.arange(N), np.arange(N)] = 1; sw[np.arange(N), (np.arange(N) + d) % N] = 1
        flips[d] = jnp.asarray(1 - 2 * sw)

    def make_kappa(d):
        fl = flips[d]

        @jax.jit
        def kappa(p, s):
            B = s.shape[0]
            t = (s[:, None, :] * fl[None]).reshape(B * N, N)
            anti = s != jnp.roll(s, -d, 1)
            lA_s, M_s = model.apply({"params": p}, s); lA_t, M_t = model.apply({"params": p}, t)
            rep = jax.tree_util.tree_map(lambda x: jnp.repeat(x, N, axis=0), M_s)
            n_s = jnp.real(mps_overlap_aligned(M_s, M_s, chi)); n_t = jnp.real(mps_overlap_aligned(M_t, M_t, chi))
            G = mps_overlap_aligned(rep, M_t, chi) / jnp.sqrt(jnp.repeat(n_s, N) * n_t)
            k = jnp.exp(1j * (jnp.repeat(jnp.imag(lA_s), N) - jnp.imag(lA_t))) * G
            return k.reshape(B, N), anti
        return kappa
    kap = {d: make_kappa(d) for d in a.ds}

    key = jax.random.PRNGKey(2468); rows = []
    for b in range(a.n_batch):
        key, k = jax.random.split(key)
        s = sampler(p, k); row = []
        for rr in a.rs:
            row.append(float(jnp.mean(jnp.mean(s * jnp.roll(s, -rr, 1), 1))))
            row.append(float(jnp.concatenate([jnp.real(el[rr](p, c)) for c in s.reshape(-1, a.chunk, N)]).mean()))
        for d in a.ds:
            ks, an = [], []
            for c in s[:a.M_kappa].reshape(-1, a.chunk, N):
                kk, aa = kap[d](p, c); ks.append(np.asarray(kk)); an.append(np.asarray(aa))
            ks, an = np.concatenate(ks), np.concatenate(an)
            row.append(float(np.sum(np.where(an, -np.real(ks), 0)) / max(an.sum(), 1)))
        rows.append(row)
    rows = np.array(rows); mu = rows.mean(0); se = rows.std(0, ddof=1) / np.sqrt(a.n_batch)
    res = dict(N=N, T=T, J2=J2, chi=chi, arch=arch); q = 0
    for rr in a.rs:
        res[f"Czz{rr}"], res[f"Czz{rr}_err"] = mu[q], se[q]; res[f"Cxy{rr}"], res[f"Cxy{rr}_err"] = mu[q + 1], se[q + 1]; q += 2
    for d in a.ds:
        res[f"eta{d}"], res[f"eta{d}_err"] = mu[q], se[q]; q += 1
    f = os.path.join(a.spectra_dir, f"{ar['model']}_J2{J2}_N{N}_obs.npz")
    if os.path.exists(f):
        zf = np.load(f); C = mre_obs(zf["ev"], zf["O"], T)["C"]
        res["mre"] = {f"C{rr}": float(C[rr - 1]) for rr in a.rs if rr - 1 < len(C)}
    out[lab] = res
    msg = f"{lab}: " + " ".join(f"r={rr}: zz {res[f'Czz{rr}']:+.4f} xy {res[f'Cxy{rr}']:+.4f}" +
                                (f" (MRE {res['mre'][f'C{rr}'] / 3:+.4f} {2 * res['mre'][f'C{rr}'] / 3:+.4f})" if "mre" in res else "")
                                for rr in a.rs)
    msg += " | " + " ".join(f"η{d}={res[f'eta{d}']:.4f}" for d in a.ds)
    print(msg + f"  ({time.time() - t0:.0f} s)", flush=True)
    save()
