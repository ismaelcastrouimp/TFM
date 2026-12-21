"""Compare P_G estimators on the same batches from gap_mc_tsym_v3n.py --eval_parts dumps.

Per group g of a batch: P_g, H_g, W_g, beta_g.  For any beta, P_G,g(beta) = a_g + beta b_g with
a_g = P_g / |G| + H_g and b_g = P_g (|G| - 1) / |G| - W_g (unbiased for a beta independent of the batch).
Estimators (S2_G = L - log of the mean over batches of the batch P_G):
  prod    per-group beta, product of means (what evaluate() does): mean(c_beta) mean(P) + mean(H - beta W)
  group   per-group beta, mean over groups of c_beta,g P_g + H_g - beta_g W_g
  fixed   one beta for every group (--betas), as in training with --beta_ema
  global  the variance-minimising beta from all batches of all files, -cov(a, b) / var(b)
Errors and paired differences by bootstrap over batches.
Usage: python scripts/eval_parts_analysis.py --ref_F <F_MRE> --betas 0.5 1.0 file1.npz [file2.npz ...]
"""
import argparse
import json

import numpy as np

N_BOOT = 2000


def batch_pg(d, beta=None, kind="fixed"):
    """P_G per batch, shape (n_batches,)."""
    ng = float(d["nG"])
    P, H, W, bg = d["P"], d["H"], d["W"], d["beta"]
    if kind == "prod":
        cb = 1 / ng + bg * (ng - 1) / ng
        return cb.mean(1) * P.mean(1) + (H - bg * W).mean(1)
    if kind == "group":
        cb = 1 / ng + bg * (ng - 1) / ng
        return (cb * P + H - bg * W).mean(1)
    cb = 1 / ng + beta * (ng - 1) / ng
    return (cb * P + H - beta * W).mean(1)


def s2(pg, L):
    return L - np.log(pg.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref_F", type=float, default=None)
    ap.add_argument("--betas", type=float, nargs="*", default=[0.5])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ds = [dict(np.load(f)) for f in a.files]
    T, N = float(ds[0]["T"]), int(ds[0]["N"])
    ng = float(ds[0]["nG"])
    a_all = np.concatenate([(d["P"] / ng + d["H"]).ravel() for d in ds])
    b_all = np.concatenate([(d["P"] * (ng - 1) / ng - d["W"]).ravel() for d in ds])
    beta_glob = -np.cov(a_all, b_all)[0, 1] / b_all.var(ddof=1)
    specs = [("prod", None), ("group", None)] + [(f"fixed{b:g}", b) for b in a.betas] + [("global", beta_glob)]
    rng = np.random.default_rng(0)
    res = dict(beta_global=beta_glob, files={})
    for f, d in zip(a.files, ds):
        L = float(d["L"]); E = d["E"]; nb = len(E)
        pgs = {k: batch_pg(d, b, "prod" if k == "prod" else "group" if k == "group" else "fixed") for k, b in specs}
        idx = rng.integers(0, nb, (N_BOOT, nb))
        boot = {k: L - np.log(v[idx].mean(1)) for k, v in pgs.items()}
        row = dict(n_batches=nb, E=E.mean(), E_err=E.std(ddof=1) / np.sqrt(nb), L=L)
        print(f"{f}: {nb} batches, E {E.mean():.4f}±{row['E_err']:.4f}, beta_g mean {d['beta'].mean():.3f} sd {d['beta'].std():.3f}")
        for k, _ in specs:
            sv, se = s2(pgs[k], L), boot[k].std()
            F = E.mean() - T * sv
            row[k] = dict(S2=sv, S2_err=se, F=F, dF_N=None if a.ref_F is None else (F - a.ref_F) / N)
            d_prod = boot[k] - boot["prod"]
            top = np.sort(pgs[k])[::-1]
            print(f"  {k:9s} S2_G {sv:.4f}±{se:.4f}  F {F:.3f}" + ("" if a.ref_F is None else f"  dF/N {(F - a.ref_F) / N:+.5f}")
                  + f"  [vs prod {sv - s2(pgs['prod'], L):+.4f}±{d_prod.std():.4f}; top-5 batches {top[:5].sum() / top.sum():.3f} of sum]")
        res["files"][f] = row
    print(f"variance-minimising global beta: {beta_glob:.4f}")
    if len(ds) > 1:
        for k, _ in specs:
            vals = [res["files"][f][k]["S2"] for f in a.files]
            print(f"  {k:9s} S2_G across files: {np.round(vals, 4).tolist()}  spread sd {np.std(vals, ddof=1):.4f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
