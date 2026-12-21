"""Transfer a trained ARViT + ancilla network (models_alt, any sys/anc whose only N-dependent parameter is the
positional embedding `pos`) from N_old to N_new sites, to start a large-N run from a converged small-N one.

All parameters are copied unchanged except pos (N + 1, d): row 0 is BOS and row 1 + i carries the token s_i (the
last row, N, is also the context position seen by the ancilla).  Two maps for the site rows:
  tile:  site i of the new chain takes the row of site (i mod N_old);
  edges: the first and last N_old/2 sites keep the rows of the first/last N_old/2 old sites (the start of the
         autoregressive chain sees few tokens; the end is where the old network closed its chain), and the bulk
         sites cycle through the central old rows (N_old/4 .. 3 N_old/4 - 1).
The BOS row is copied.

Usage:
  python scripts/transfer_n_sites.py --src <params.msgpack> --N_old 20 --N_new 100 --chi 32 --arch vit:conv:r=2 \
      --d 16 --heads 4 --blocks 2 --sz_label 1 --pos_map edges --out <params_N100.msgpack>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import numpy as np

from src_renyi.mps_ancilla.ladder import init_params, load_params, save_params
from src_renyi.mps_ancilla.models_alt import build_alt_model
from src_renyi.mps_ancilla.sz_label import maybe_label

jax.config.update("jax_enable_x64", True)
POS_MAPS = ("tile", "edges")


def site_row_map(n_old, n_new, pos_map):
    """Old site index used for each new site, (n_new,) int."""
    i = np.arange(n_new)
    if pos_map == "tile":
        return i % n_old
    if pos_map != "edges":
        raise ValueError(f"pos_map must be one of {POS_MAPS}, got {pos_map}")
    half, lo, hi = n_old // 2, n_old // 4, 3 * n_old // 4
    out = lo + (i - half) % (hi - lo)
    out = np.where(i < half, i, out)
    return np.where(i >= n_new - half, i - (n_new - n_old), out)


def extend_pos(pos_old, n_new, pos_map):
    """pos (N_old + 1, d) -> (N_new + 1, d)."""
    n_old = pos_old.shape[0] - 1
    rows = np.concatenate([[0], 1 + site_row_map(n_old, n_new, pos_map)])
    return np.asarray(pos_old)[rows]


def transfer(params_old, params_new_template, n_new, pos_map):
    """Copy params_old into the structure of params_new_template; only pos may change shape."""
    def leaf(path, old, new):
        name = jax.tree_util.keystr(path)
        if name == "['pos']":
            old = extend_pos(old, n_new, pos_map)
        if old.shape != new.shape:
            raise ValueError(f"parameter {name} depends on N: {old.shape} -> {new.shape}")
        return old
    return jax.tree_util.tree_map_with_path(leaf, params_old, params_new_template)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--N_old", type=int, required=True)
    ap.add_argument("--N_new", type=int, required=True)
    ap.add_argument("--chi", type=int, required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--sz_label", type=int, default=0)
    ap.add_argument("--pos_map", choices=POS_MAPS, default="edges")
    a = ap.parse_args()
    if "/data/0" in os.path.abspath(a.out):
        raise ValueError("refusing to write into data/0")

    def model_of(n):
        return maybe_label(build_alt_model(n, a.chi, a.arch, a.d, a.heads, a.blocks), n, bool(a.sz_label))

    old = load_params(a.src, model_of(a.N_old), a.N_old)
    new = transfer(old, init_params(model_of(a.N_new), a.N_new, 0), a.N_new, a.pos_map)
    save_params(a.out, new)
    print(f"{a.src} (N={a.N_old}) -> {a.out} (N={a.N_new}, pos_map={a.pos_map}); "
          f"site rows: {site_row_map(a.N_old, a.N_new, a.pos_map).tolist()}", flush=True)


if __name__ == "__main__":
    main()
