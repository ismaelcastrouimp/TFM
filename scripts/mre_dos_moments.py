"""
mre_dos_moments.py
==================
Momentos <H^k> (k = 1..4) del MRE exacto del TFIM periodico para cualquier N, con la densidad de estados de fermiones
libres de mre_dos.py (dos(), sin modificarlo).  p ∝ (c - E)_+ con la raiz c de MINIMA F (como MREdos.__call__).
Salida por T: E, S2, F, c, m1..m4 = <H^k>, varH = <H^2> - <H>^2 (y por sitio), cumulantes k3, k4.
Ojo: en el MRE Var H NO es T^2 C.  --gibbs: tambien Var H de Gibbs (= T^2 C) con la misma DOS, como comparacion.
Uso: python scripts/mre_dos_moments.py --N 100 --T 0 0.05 ... 4 --out data/gap_arch/tfim_obs/mre_moments_N100.json
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mre_dos import dos, ground_energy

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, required=True); ap.add_argument("--T", type=float, nargs="+", required=True)
ap.add_argument("--dE", type=float, default=2e-3); ap.add_argument("--gibbs", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert "/data/0/" not in os.path.abspath(a.out)
E, g = dos(a.N, 1.0, 1.5, a.dE)
m = g > 0; E, g = E[m], g[m]
cum = [np.concatenate([[0.0], np.cumsum(g * E ** k)]) for k in range(6)]     # sum_{E_n < c} E^k


def wsum(c, k):
    """sum_n g (c - E) E^k sobre E < c."""
    i = np.searchsorted(E, c)
    return c * cum[k][i] - cum[k + 1][i]


def f(c, T):
    return c - wsum(c, 1) / wsum(c, 0) - 2 * T


def stats(c, T):
    Z = wsum(c, 0); mom = [wsum(c, k) / Z for k in range(1, 5)]
    i = np.searchsorted(E, c); w = (c - E[:i]); P2 = np.sum(g[:i] * w ** 2) / Z ** 2
    S2 = -np.log(P2); return mom, S2, mom[0] - T * S2


res = []
for T in a.T:
    if T <= 0:
        E0 = ground_energy(a.N, 1.0, 1.5)
        r = dict(T=T, E=E0, S2=0.0, F=E0, c=E0, m=[E0, E0 ** 2, E0 ** 3, E0 ** 4], varH=0.0, k3=0.0, k4=0.0)
    else:
        cs = np.linspace(E[0] + 1e-9, E[-1] + 2 * T + 1, 200001)
        fv = cs - wsum(cs, 1) / wsum(cs, 0) - 2 * T
        best = None
        for i in np.nonzero(np.sign(fv[:-1]) != np.sign(fv[1:]))[0]:
            c = brentq(f, cs[i], cs[i + 1], args=(T,), xtol=1e-13)
            mom, S2, F = stats(c, T)
            if best is None or F < best[3]:
                best = (c, mom, S2, F)
        c, mom, S2, F = best
        m1, m2, m3, m4 = mom
        var = m2 - m1 ** 2
        k3 = m3 - 3 * m2 * m1 + 2 * m1 ** 3
        k4 = m4 - 4 * m3 * m1 - 3 * m2 ** 2 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4
        r = dict(T=T, E=m1, S2=S2, F=F, c=c, m=list(mom), varH=var, k3=k3, k4=k4)
    r["E_per_site"] = r["E"] / a.N; r["varH_per_site"] = r["varH"] / a.N
    if a.gibbs and T > 0:
        lw = -(E - E[0]) / T; w = g * np.exp(lw); Zg = w.sum()
        mg = (w * E).sum() / Zg; r["gibbs_E_per_site"] = mg / a.N
        r["gibbs_varH_per_site"] = ((w * E ** 2).sum() / Zg - mg ** 2) / a.N
    res.append(r)
    print(f"N={a.N} T={T:.2f}: E/N={r['E_per_site']:+.5f} S2={r['S2']:.4f} VarH/N={r['varH_per_site']:.5f}"
          + (f"  (Gibbs {r['gibbs_varH_per_site']:.5f})" if "gibbs_varH_per_site" in r else ""), flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(N=a.N, dE=a.dE, results=res), open(a.out, "w"), indent=1)
