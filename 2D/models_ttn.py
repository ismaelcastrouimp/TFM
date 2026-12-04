"""
2D/models_ttn.py
================
Ancilla ÁRBOL DE TENSORES (TTN binario) para el ARViT en una red Lx x Ly con PBC.

Árbol: se parte la red en dos mitades (por la dimensión más larga del rectángulo), recursivamente, hasta sitios
sueltos.  Hojas = un cúbit de ancilla por sitio; nodos internos binarios con tres enlaces de dimensión chi.
    hoja k:   L_k(s)[a, α]          (2, chi)          MLP compartido de la ventana 2D del sitio (como conv2d)
    nodo j:   W_j(s)[p, l, r]       (chi, chi, chi)   MLP propio del nodo sobre s restringida a su región
    Φ_s(a) = contracción del árbol con la raíz cerrada en p = 0.
Solape exacto ⟨Φ_t|Φ_s⟩ de las hojas a la raíz: entornos χ×χ, coste ~χ^4 por nodo (ttn_overlap).
Copy-init: L_k[a, 0] = δ(a, s_k), W[0,0,0] = 1 (resto pequeño) -> Φ_s = |s⟩ en la ancilla -> ρ = 1/2^N al empezar.
arch: "vit:ttn:r=1,win=plus" (claves r, w (anchura del MLP de hojas), nw (anchura de los MLP de nodos)).
Salida del modelo: (log A(s), {"leaf": (B,N,2,chi), "node": (B,N-1,chi,chi,chi)}) para anc_generic.py.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
from src_renyi.mps_ancilla.models_alt import AltModel
from models2d import window_idx

jax.config.update("jax_enable_x64", True)
F64 = jnp.float64


def build_tree(Lx, Ly):
    """Nodos en post-orden: lista de (hijo_izq, hijo_der, región); hijo = ("leaf", k) o ("node", j).  Raíz = último."""
    nodes = []

    def rec(x0, x1, y0, y1):
        if (x1 - x0) * (y1 - y0) == 1:
            return ("leaf", x0 + Lx * y0)
        if (x1 - x0) >= (y1 - y0):
            xm = (x0 + x1) // 2; a = rec(x0, xm, y0, y1); b = rec(xm, x1, y0, y1)
        else:
            ym = (y0 + y1) // 2; a = rec(x0, x1, y0, ym); b = rec(x0, x1, ym, y1)
        reg = [x + Lx * y for y in range(y0, y1) for x in range(x0, x1)]
        nodes.append((a, b, reg))
        return ("node", len(nodes) - 1)
    rec(0, Lx, 0, Ly)
    return nodes


def make_ttn_overlap(Lx, Ly):
    tree = build_tree(Lx, Ly)

    def ov(M1, M2):
        L1, W1 = M1["leaf"], M1["node"]; L2, W2 = M2["leaf"], M2["node"]
        EL = jnp.einsum("pkai,pkaj->pkij", L1, jnp.conj(L2))                       # (P, N, chi, chi)
        env = []
        for j, (a, b, _) in enumerate(tree):
            Ea = EL[:, a[1]] if a[0] == "leaf" else env[a[1]]
            Eb = EL[:, b[1]] if b[0] == "leaf" else env[b[1]]
            X = jnp.einsum("pabc,pbe->paec", W1[:, j], Ea)
            Y = jnp.einsum("paec,pcf->paef", X, Eb)
            env.append(jnp.einsum("paef,pdef->pad", Y, jnp.conj(W2[:, j])))
        return env[-1][:, 0, 0]
    return ov


class ModelTTN(AltModel):
    Lx: int = 3
    Ly: int = 3
    win: str = "plus"
    node_width: int = 32

    @nn.compact
    def __call__(self, s, only_logits=False):
        s = s.astype(F64)
        logits, phase, h = self._system(s)
        if only_logits:
            return logits
        idx = ((s + 1) / 2).astype(jnp.int32)[..., None]
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits, -1), idx, -1)[..., 0]
        ph = jnp.take_along_axis(phase, idx, -1)[..., 0]
        logA = jax.lax.complex(0.5 * jnp.sum(logp, 1), jnp.sum(ph, 1))
        N, chi = self.N_sys, self.chi
        B = s.shape[0]
        # hojas: MLP compartido de la ventana 2D; base = copia del sistema en el índice de enlace 0
        z = s[:, window_idx(self.Lx, self.Ly, self.conv_r, self.win)]
        Lw = self._mlp(z, self.anc_width or 32, 2 * chi, "leaf").reshape(B, N, 2, chi)
        base = jnp.stack([0.5 * (1 - s), 0.5 * (1 + s)], axis=-1)                    # (B, N, 2): δ(a, s_k), a=0 <-> s=-1
        Lt = Lw + jnp.zeros((B, N, 2, chi)).at[..., 0].set(base)
        # nodos: MLP propio sobre la región del nodo; base = e0 ⊗ e0 ⊗ e0
        e000 = np.zeros(chi ** 3); e000[0] = 1.0
        Ws = []
        for j, (_, _, reg) in enumerate(build_tree(self.Lx, self.Ly)):
            zz = nn.gelu(nn.Dense(self.node_width, param_dtype=F64, name=f"node{j}_h")(s[:, np.asarray(reg)]))
            Wj = nn.Dense(chi ** 3, param_dtype=F64, name=f"node{j}_out",
                          kernel_init=nn.initializers.normal(self.mps_init / np.sqrt(self.node_width)),
                          bias_init=nn.initializers.zeros)(zz)
            Ws.append((Wj + jnp.asarray(e000)).reshape(B, chi, chi, chi))
        M = {"leaf": Lt.astype(jnp.complex128), "node": jnp.stack(Ws, axis=1).astype(jnp.complex128)}
        return logA, M


def build_model_ttn(Lx, Ly, chi, arch, d=16, heads=4, blocks=2):
    parts = arch.split(":")
    assert parts[1] == "ttn"
    kw, win = {}, "plus"
    keymap = {"r": "conv_r", "w": "anc_width", "al": "anc_layers", "nw": "node_width"}
    if len(parts) > 2 and parts[2]:
        for kv in parts[2].split(","):
            k, v = kv.split("=")
            if k == "win": win = v
            else: kw[keymap[k]] = int(v)
    return ModelTTN(N_sys=Lx * Ly, chi=chi, sys=parts[0], anc="ttn", embedding_d=d, n_heads=heads, n_blocks=blocks,
                    Lx=Lx, Ly=Ly, win=win, **kw)
