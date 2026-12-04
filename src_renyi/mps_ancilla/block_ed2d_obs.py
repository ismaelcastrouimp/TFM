"""
src_renyi/mps_ancilla/block_ed2d_obs.py
=======================================
Como block_ed2d.spectrum2d, pero devolviendo también, para cada autoestado |n>, observables invariantes bajo el grupo
de simetría: <M^2>, <M^4> (M = Σ Z_k), <ZZ> (suma sobre los enlaces de primeros vecinos) y <X> (Σ X_k), y admitiendo
condiciones de contorno abiertas.
  PBC: grupo de traslaciones (tx, ty) x inversión global F (como spectrum2d).
  OBC: reflexiones Rx, Ry (Z2 x Z2) x F; caracteres ±1.
Los observables diagonales (M^2, M^4, ZZ) son invariantes bajo el grupo, así que son diagonales en la base simetrizada
con el valor del representante: <n|O|n> = Σ_a |V_an|^2 O(a).  <X>_n sale de E_n = J <ZZ>_n + h <X>_n (TFIM).
  tfim2d_terms_bc(Lx, Ly, J, h, bc) ;  spectrum2d_obs(terms, Lx, Ly, bc, J, h) -> dict(E, M2, M4, ZZ, X) (arrays 2^N)
"""
import time
import numpy as np

from .block_ed2d import site, nn_bonds, _diag_and_offdiag, _perm_images


def obc_bonds(Lx, Ly):
    b = []
    for y in range(Ly):
        for x in range(Lx):
            if x + 1 < Lx: b.append((x + Lx * y, x + 1 + Lx * y))
            if y + 1 < Ly: b.append((x + Lx * y, x + Lx * (y + 1)))
    return b


def tfim2d_terms_bc(Lx, Ly, J=-1.0, h=-1.5, bc="pbc"):
    bonds = nn_bonds(Lx, Ly) if bc == "pbc" else obc_bonds(Lx, Ly)
    return [("zz", i, j, J) for i, j in bonds] + [("x", k, h) for k in range(Lx * Ly)], bonds


def _group(Lx, Ly, bc):
    """Elementos (etiquetas, permutación de sitios, f) y función de caracteres por irrep."""
    els, perms = [], []
    if bc == "pbc":
        for f in (0, 1):
            for ty in range(Ly):
                for tx in range(Lx):
                    els.append((tx, ty, f)); perms.append([site(x + tx, y + ty, Lx, Ly) for y in range(Ly) for x in range(Lx)])
        tx = np.array([e[0] for e in els]); ty = np.array([e[1] for e in els]); ff = np.array([e[2] for e in els])
        irreps = [(qx, qy, p) for p in (1, -1) for qy in range(Ly) for qx in range(Lx)]
        char = lambda ir: np.exp(2j * np.pi * (ir[0] * tx / Lx + ir[1] * ty / Ly)) * (ir[2] ** ff)
    else:
        for f in (0, 1):
            for ry in (0, 1):
                for rx in (0, 1):
                    els.append((rx, ry, f))
                    perms.append([(Lx - 1 - x if rx else x) + Lx * (Ly - 1 - y if ry else y) for y in range(Ly) for x in range(Lx)])
        rx = np.array([e[0] for e in els]); ry = np.array([e[1] for e in els]); ff = np.array([e[2] for e in els])
        irreps = [(a, b, p) for p in (1, -1) for b in (1, -1) for a in (1, -1)]
        char = lambda ir: (ir[0] ** rx) * (ir[1] ** ry) * (ir[2] ** ff) + 0j
    return els, perms, irreps, char


def spectrum2d_obs(terms, bonds, Lx, Ly, bc="pbc", J=-1.0, h=-1.5, verbose=False):
    N = Lx * Ly; D = 2 ** N; t0 = time.time()
    st = np.arange(D, dtype=np.int64)
    els, perms, irreps, char = _group(Lx, Ly, bc)
    G = len(els); mask_all = (1 << N) - 1
    imgs = np.empty((G, D), dtype=np.int64)
    for gi, (e, perm) in enumerate(zip(els, perms)):
        im = _perm_images(st, perm)
        imgs[gi] = im ^ mask_all if e[2] else im
    rep_of = imgs.min(0); g_of = imgs.argmin(0)
    reps = np.nonzero(rep_of == st)[0]
    stab = imgs[:, reps] == reps[None, :]
    del imgs
    diag, off = _diag_and_offdiag(terms, reps)
    sg = lambda k: 2.0 * ((reps >> k) & 1) - 1.0
    Mrep = sum(sg(k) for k in range(N)); ZZrep = sum(sg(i) * sg(j) for i, j in bonds)
    rows, cols, amps, gs = [], [], [], []
    for mask, amp in off:
        nz = np.nonzero(amp != 0)[0]; b = reps[nz] ^ mask
        rows.append(np.searchsorted(reps, rep_of[b])); cols.append(nz); amps.append(amp[nz]); gs.append(g_of[b])
    rows, cols, amps, gs = (np.concatenate(v) for v in (rows, cols, amps, gs))
    nst = stab.sum(0).astype(np.float64)
    out = {k: [] for k in ("E", "M2", "M4", "ZZ")}
    for ir in irreps:
        chi = char(ir)
        ok = np.abs((chi[:, None] * stab).sum(0)) > 1e-9
        n = int(ok.sum())
        if n == 0:
            continue
        idx = -np.ones(len(reps), np.int64); idx[ok] = np.arange(n)
        m = ok[rows] & ok[cols]
        Hb = np.zeros((n, n), complex)
        Hb[np.arange(n), np.arange(n)] = diag[ok]
        np.add.at(Hb, (idx[rows[m]], idx[cols[m]]), amps[m] * np.conj(chi[gs[m]]) * np.sqrt(nst[rows[m]] / nst[cols[m]]))
        assert np.abs(Hb - Hb.conj().T).max() < 1e-10, f"bloque {ir} no hermítico"
        ev, V = np.linalg.eigh(Hb.real if np.abs(Hb.imag).max() < 1e-12 else Hb)
        W = np.abs(V) ** 2                                            # (n, n): peso del representante a en |n>
        out["E"].append(ev); out["M2"].append(W.T @ Mrep[ok] ** 2); out["M4"].append(W.T @ Mrep[ok] ** 4)
        out["ZZ"].append(W.T @ ZZrep[ok])
        if verbose and n > 1000:
            print(f"  {ir}: dim {n} ({time.time() - t0:.0f} s)", flush=True)
    o = {k: np.concatenate(v) for k, v in out.items()}
    order = np.argsort(o["E"]); o = {k: v[order] for k, v in o.items()}
    o["X"] = (o["E"] - J * o["ZZ"]) / h
    assert len(o["E"]) == D
    return o
