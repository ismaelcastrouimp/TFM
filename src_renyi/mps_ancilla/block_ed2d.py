"""
src_renyi/mps_ancilla/block_ed2d.py
===================================
Espectro completo de hamiltonianos de espines en una red Lx x Ly con PBC (toro) por bloques de simetría:
traslaciones (tx, ty) y, si H la conserva, la inversión global de espines F = Π_i X_i (paridad Z2).  Grupo abeliano
G = Z_Lx x Z_Ly (x Z2); caracteres χ_{qx,qy,p}(tx, ty, f) = exp(2πi (qx tx / Lx + qy ty / Ly)) · p^f.
Sitio k = x + Lx·y (el orden de 2D/models2d.py).  Convención de Paulis, s_k = ±1 autovalor de Z_k (bit k = (s_k+1)/2).

Términos admitidos (lista de tuplas):
    ("zz", i, j, c)   c Z_i Z_j          ("z", i, c)   c Z_i
    ("x",  i, c)      c X_i              ("xy", i, j, c)  c (X_i X_j + Y_i Y_j)   (giro de un par antiparalelo, 2c)
TFIM:      J Σ_<ij> Z Z + h Σ X                     (conserva F)
Heisenberg/J1-J2: J Σ_<ij> (XX + YY + ZZ) (+ J2 diagonales)  (conserva F; aquí no se usa Sz: bloques más grandes)

Base simetrizada (deducción en notas.md): |ã⟩ = (|G||Stab_a|)^{-1/2} Σ_g χ(g)* g|a⟩, válida si χ es trivial en Stab_a;
    ⟨r̃|H|ã⟩ = Σ_j h_j(a) χ(u_j)* sqrt(|Stab_r| / |Stab_a|),   con u_j b_j = r_j (r_j = representante de b_j).

  tfim2d_terms(Lx, Ly, J, h), heis2d_terms(Lx, Ly, J, J2)
  spectrum2d(terms, Lx, Ly, use_flip=True, verbose=False) -> autovalores (2^N,) ordenados
  dense2d(terms, Lx, Ly) -> H densa (solo para tests, N <= 12)
"""
import time
import numpy as np


def site(x, y, Lx, Ly):
    return (x % Lx) + Lx * (y % Ly)


def nn_bonds(Lx, Ly):
    """Enlaces de primeros vecinos del toro (sin repetir; requiere Lx, Ly >= 3)."""
    assert Lx >= 3 and Ly >= 3, "con L=2 y PBC los enlaces se duplican"
    b = []
    for y in range(Ly):
        for x in range(Lx):
            b.append((site(x, y, Lx, Ly), site(x + 1, y, Lx, Ly)))
            b.append((site(x, y, Lx, Ly), site(x, y + 1, Lx, Ly)))
    return b


def diag_bonds(Lx, Ly):
    b = []
    for y in range(Ly):
        for x in range(Lx):
            b.append((site(x, y, Lx, Ly), site(x + 1, y + 1, Lx, Ly)))
            b.append((site(x, y, Lx, Ly), site(x + 1, y - 1, Lx, Ly)))
    return b


def tfim2d_terms(Lx, Ly, J=-1.0, h=-1.5):
    return [("zz", i, j, J) for i, j in nn_bonds(Lx, Ly)] + [("x", k, h) for k in range(Lx * Ly)]


def heis2d_terms(Lx, Ly, J=1.0, J2=0.0):
    t = [(kind, i, j, J) for i, j in nn_bonds(Lx, Ly) for kind in ("zz", "xy")]
    if J2:
        t += [(kind, i, j, J2 * J) for i, j in diag_bonds(Lx, Ly) for kind in ("zz", "xy")]
    return t


def _conserves_flip(terms):
    return all(t[0] in ("zz", "x", "xy") for t in terms)


def _perm_images(states, perm):
    out = np.zeros_like(states)
    for k, pk in enumerate(perm):
        out |= ((states >> k) & 1) << pk
    return out


def _group(Lx, Ly, use_flip):
    """Lista de (tx, ty, f) y la permutación de sitios de cada traslación."""
    els, perms = [], []
    for f in ((0, 1) if use_flip else (0,)):
        for ty in range(Ly):
            for tx in range(Lx):
                els.append((tx, ty, f))
                perms.append([site(x + tx, y + ty, Lx, Ly) for y in range(Ly) for x in range(Lx)])
    return els, perms


def _diag_and_offdiag(terms, states):
    """Elemento diagonal de cada estado y lista de (máscara de giro, amplitud por estado)."""
    diag = np.zeros(len(states))
    off = []
    sg = lambda k: 2.0 * ((states >> k) & 1) - 1.0
    for t in terms:
        if t[0] == "zz":
            diag += t[3] * sg(t[1]) * sg(t[2])
        elif t[0] == "z":
            diag += t[2] * sg(t[1])
        elif t[0] == "x":
            off.append((1 << t[1], np.full(len(states), t[2])))
        elif t[0] == "xy":
            anti = ((states >> t[1]) & 1) != ((states >> t[2]) & 1)
            off.append(((1 << t[1]) | (1 << t[2]), np.where(anti, 2.0 * t[3], 0.0)))
        else:
            raise ValueError(t)
    return diag, off


def dense2d(terms, Lx, Ly):
    N = Lx * Ly; D = 2 ** N
    st = np.arange(D, dtype=np.int64)
    diag, off = _diag_and_offdiag(terms, st)
    H = np.diag(diag)
    for mask, amp in off:
        np.add.at(H, (st ^ mask, st), amp)
    return H


def spectrum2d(terms, Lx, Ly, use_flip=True, verbose=False):
    N = Lx * Ly; D = 2 ** N
    use_flip = use_flip and _conserves_flip(terms)
    t0 = time.time()
    st = np.arange(D, dtype=np.int64)
    els, perms = _group(Lx, Ly, use_flip)
    G = len(els); mask_all = (1 << N) - 1
    imgs = np.empty((G, D), dtype=np.int64)
    for gi, ((tx, ty, f), perm) in enumerate(zip(els, perms)):
        im = _perm_images(st, perm)
        imgs[gi] = im ^ mask_all if f else im
    rep_of = imgs.min(0); g_of = imgs.argmin(0)                       # imgs[g_of[s], s] = rep_of[s]
    reps = np.nonzero(rep_of == st)[0]
    stab = imgs[:, reps] == reps[None, :]                              # (G, n_reps)
    del imgs
    diag, off = _diag_and_offdiag(terms, reps)
    rows, cols, amps, gs = [], [], [], []
    for mask, amp in off:
        nz = np.nonzero(amp != 0)[0]
        b = reps[nz] ^ mask
        rows.append(np.searchsorted(reps, rep_of[b])); cols.append(nz); amps.append(amp[nz]); gs.append(g_of[b])
    rows, cols, amps, gs = (np.concatenate(v) for v in (rows, cols, amps, gs))
    nst = stab.sum(0).astype(np.float64)
    tx = np.array([e[0] for e in els]); ty = np.array([e[1] for e in els]); ff = np.array([e[2] for e in els])
    if verbose:
        print(f"  {Lx}x{Ly}: |G|={G}, {len(reps)} representantes ({time.time() - t0:.1f} s)", flush=True)
    out = []
    for p in ((1, -1) if use_flip else (1,)):
        for qy in range(Ly):
            for qx in range(Lx):
                chi = np.exp(2j * np.pi * (qx * tx / Lx + qy * ty / Ly)) * (p ** ff)
                ok = np.abs((chi[:, None] * stab).sum(0)) > 1e-9
                n = int(ok.sum())
                if n == 0:
                    continue
                idx = -np.ones(len(reps), np.int64); idx[ok] = np.arange(n)
                m = ok[rows] & ok[cols]
                H = np.zeros((n, n), complex)
                H[np.arange(n), np.arange(n)] = diag[ok]
                np.add.at(H, (idx[rows[m]], idx[cols[m]]),
                          amps[m] * np.conj(chi[gs[m]]) * np.sqrt(nst[rows[m]] / nst[cols[m]]))
                herm = np.abs(H - H.conj().T).max()
                assert herm < 1e-10, f"bloque ({qx},{qy},{p}) no hermítico ({herm:.1e})"
                ev = np.linalg.eigvalsh(H.real) if np.abs(H.imag).max() < 1e-12 else np.linalg.eigvalsh(H)
                out.append(ev)
                if verbose and n > 1000:
                    print(f"  q=({qx},{qy}) p={p:+d}: dim {n}  ({time.time() - t0:.0f} s)", flush=True)
    ev = np.sort(np.concatenate(out))
    assert len(ev) == D, (len(ev), D)
    return ev
