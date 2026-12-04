"""
gap_mc_2d_sym.py — copia de gap_mc_2d.py que entrena F_G = E − T·S2(ρ_G) con ρ_G = (ρ + F ρ F)/2, F = Π_i X_i (inversión
global de espines; simetría del TFIM con hz=0), como gap_mc_tsym.py en 1D: un elemento del grupo por pareja y variable
de control con β óptimo (trans_sym.make_tsym_dX_beta; en c64 trans_sym_safe, solapes en log).  Solo serpentina MPS.
Denominador P_G con media móvil (--tsym_ema).  Evaluación: S2 de ρ y de ρ_G.  A T baja mezcla el doblete ferro.

2D/gap_mc_2d.py
===============
Entrenamiento MC de ARViT + ancilla MPS en una red Lx x Ly con PBC (F = E − T S2), para estudiar la ancilla en 2D:
  ancilla  "vit:conv2d:r=1,win=plus"   MPS en orden de barrido con tensores de ventana 2D (models2d.py)
           "vit:ttn:r=1,win=plus,nw=32" árbol de tensores binario (models_ttn.py; solape exacto, coste ~χ^4 por nodo)
           "vit:sbs:...,paths=rc"      string-bond: n MPS por caminos distintos, como UNA cadena MPS con proyectores
                                       (models_sbs_chain.py); paths=r es la MPS en serpentina
  modelos  tfim (J Σ ZZ + h Σ X), heis (J Σ σ·σ), j1j2 (+ J2 diagonales)   (block_ed2d.py)
  energía  generic_eloc (conexiones de NetKet, ancilla sumada);  pureza: estimador inclinado (como gap_mc_generic)
Referencia: MRE exacto por bloques (traslaciones + paridad, block_ed2d.spectrum2d; caché en --spectra_dir, N <= 16);
            N <= 12: además F exacta del estado (ρ completa).
Uso:
  python 2D/gap_mc_2d.py --model tfim --Lx 4 --Ly 4 --T 3 --h -1.5 --chi 8 --arch vit:sbs:r=1,win=plus,paths=rc \
      --steps 3000 --lr 2e-3 --label tfim_4x4_rc_chi8 --out_dir data/gap_arch/2D
"""
import argparse, json, os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, ".."))
sys.path.insert(0, script_dir)
sys.path.insert(0, os.path.join(script_dir, "..", "scripts"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["tfim", "heis", "j1j2"])
ap.add_argument("--Lx", type=int, required=True); ap.add_argument("--Ly", type=int, required=True)
ap.add_argument("--T", type=float, required=True); ap.add_argument("--J", type=float, default=None)
ap.add_argument("--h", type=float, default=-1.5); ap.add_argument("--J2", type=float, default=0.5)
ap.add_argument("--chi", type=int, default=8); ap.add_argument("--arch", default="vit:sbs:r=1,win=plus,paths=r")
ap.add_argument("--d", type=int, default=16); ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--blocks", type=int, default=2)
ap.add_argument("--init", default="scratch"); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--init_chi", type=int, default=None,
                help="chi de --init; si es menor que --chi se amplía con pad_chi_mlp (ancilla global, estado idéntico)")
ap.add_argument("--pad_noise", type=float, default=1e-3)
ap.add_argument("--M", type=int, default=1024, help="muestras de la energía")
ap.add_argument("--Mp", type=int, default=256); ap.add_argument("--K", type=int, default=5)
ap.add_argument("--kappas", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.4, 1.0])
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--end_frac", type=float, default=1e-2)
ap.add_argument("--clip", type=float, default=10.0); ap.add_argument("--ema", type=float, default=0.995)
ap.add_argument("--e_chunk", type=int, default=128); ap.add_argument("--log_every", type=int, default=50)
ap.add_argument("--eval_M", type=int, default=4096); ap.add_argument("--eval_batches", type=int, default=16)
ap.add_argument("--max_hours", type=float, default=None)
ap.add_argument("--spectra_dir", default="data/gap_arch/2D/spectra", help="caché de espectros por bloques")
ap.add_argument("--eform", default="std", choices=["std", "vmc"], help="vmc: gradiente de E en forma VMC (lowvar_ov.py)")
ap.add_argument("--pest", default="tilted", choices=["tilted", "lowvar"],
                help="lowvar: pureza inclinada + cascarón exacto de Hamming <= --lv_dsh (TFIM: 1 = un movimiento de H)")
ap.add_argument("--lv_dsh", type=int, default=1); ap.add_argument("--psym", type=int, default=0,
                                                                 help="forma simétrica de la pureza (solo con lowvar)")
ap.add_argument("--dtype", default="c128", choices=["c128", "c64"],
                help="c64: entrenamiento en 32 bits (x64 apagado tras construirlo todo); F exacta en 64 bits")
ap.add_argument("--p_chunks", type=int, default=1, help="pureza por trozos de s (memoria; mismo estimador, P global fijo)")
ap.add_argument("--tsym_ema", type=float, default=0.99, help="media móvil del denominador P_G")
ap.add_argument("--bc", default="pbc", choices=["pbc", "obc"], help="contorno (obc: solo tfim; referencia con block_ed2d_obs)")
ap.add_argument("--label", required=True); ap.add_argument("--out_dir", default="data/gap_arch/2D")
a = ap.parse_args()

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax
from src_renyi.mps_ancilla.training import make_sampler, make_loss_fns
from src_renyi.mps_ancilla.tilted_loss import make_mix_partners, make_tilted_purity
from src_renyi.mps_ancilla.models_alt import build_alt_model
from src_renyi.mps_ancilla.models import count_params
from src_renyi.mps_ancilla.ladder import init_params, load_params, save_params
from src_renyi.mps_ancilla.generic_eloc import make_energy_terms
from src_renyi.mps_ancilla.block_ed2d import spectrum2d, dense2d, tfim2d_terms, heis2d_terms
from models2d import build_model_2d
from models_sbs_chain import build_model_sbs_chain
from models_ttn import build_model_ttn, make_ttn_overlap
from src_renyi.mps_ancilla.anc_generic import make_energy_terms_ov, make_tilted_purity_ov, make_loss_fns_ov
from src_renyi.mps_ancilla.models import mps_overlap_aligned

assert "/data/0" not in os.path.abspath(a.out_dir), "no escribir en data/0"
os.makedirs(a.out_dir, exist_ok=True)
N, T, chi, tag = a.Lx * a.Ly, a.T, a.chi, f"[{a.label}] "
Jr = a.J if a.J is not None else (-1.0 if a.model == "tfim" else 1.0)
tl = (tfim2d_terms(a.Lx, a.Ly, Jr, a.h) if a.model == "tfim" else
      heis2d_terms(a.Lx, a.Ly, Jr, a.J2 if a.model == "j1j2" else 0.0))
if a.bc == "obc":
    assert a.model == "tfim", "--bc obc solo para el TFIM"
    from src_renyi.mps_ancilla.block_ed2d_obs import tfim2d_terms_bc, spectrum2d_obs
    tl, _obc_bonds = tfim2d_terms_bc(a.Lx, a.Ly, Jr, a.h, "obc")


def to_netket(terms):
    import netket as nk
    from netket.operator.spin import sigmax, sigmay, sigmaz
    hi = nk.hilbert.Spin(1 / 2, N); H = 0
    for t_ in terms:
        if t_[0] == "zz": H = H + t_[3] * sigmaz(hi, t_[1]) @ sigmaz(hi, t_[2])
        elif t_[0] == "z": H = H + t_[2] * sigmaz(hi, t_[1])
        elif t_[0] == "x": H = H + t_[2] * sigmax(hi, t_[1])
        elif t_[0] == "xy": H = H + t_[3] * (sigmax(hi, t_[1]) @ sigmax(hi, t_[2]) + sigmay(hi, t_[1]) @ sigmay(hi, t_[2]))
    return H


H = to_netket(tl)
if ":ttn" in a.arch:
    model = build_model_ttn(a.Lx, a.Ly, chi, a.arch, a.d, a.heads, a.blocks); ov = make_ttn_overlap(a.Lx, a.Ly)
else:
    model = (build_model_sbs_chain if ":sbs" in a.arch else build_model_2d)(a.Lx, a.Ly, chi, a.arch, a.d, a.heads, a.blocks)
    ov = lambda M1, M2: mps_overlap_aligned(M1, M2, chi)

if a.init == "scratch":
    params = init_params(model, N, a.seed)
else:
    assert not a.init_chi, "--init_chi no implementado en 2D"
    params = load_params(a.init, model, N)
lov = None
if a.dtype == "c64":     # solapes en log (contracción renormalizada): ni la norma ni el solape desbordan en 32 bits
    assert a.eform == "vmc" and a.pest == "lowvar", "--dtype c64 requiere --eform vmc --pest lowvar"
    if ":ttn" in a.arch:
        from ttn_logov import make_ttn_log_overlap
        lov = make_ttn_log_overlap(a.Lx, a.Ly)
    else:
        from src_renyi.mps_ancilla.safe_logs import log_ov
        lov = lambda M1, M2: log_ov(M1, M2, chi)
if a.eform == "vmc":
    from src_renyi.mps_ancilla.lowvar_ov import make_energy_terms_vmc_ov
    terms = make_energy_terms_vmc_ov(model, H, ov, lov=lov)
else:
    terms = make_energy_terms_ov(model, H, ov)
assert not (a.psym and a.pest == "tilted"), "--psym solo con --pest lowvar"
if a.pest == "lowvar":
    from src_renyi.mps_ancilla.lowvar_ov import make_lowvar_purity_ov
    purity = make_lowvar_purity_ov(model, N, T, ov, a.kappas, a.K, dsh=a.lv_dsh, sym=bool(a.psym), lov=lov)
else:
    purity = make_tilted_purity_ov(model, N, T, ov)
mix = make_mix_partners(model, N, a.kappas, a.K)
assert ":ttn" not in a.arch and a.pest == "lowvar" and a.psym and a.p_chunks > 1, "sym: serpentina, --pest lowvar --psym 1 --p_chunks > 1"
_reps = [(np.arange(N), -1.0, 1)]; nG = 2                                 # grupo {e, F}: F = inversión global
if a.dtype == "c64":
    from src_renyi.mps_ancilla.trans_sym_safe import make_tsym_dX_beta_safe as make_tsym_dX_beta
else:
    from src_renyi.mps_ancilla.trans_sym import make_tsym_dX_beta
dXb = make_tsym_dX_beta(model, chi, _reps, nG)
print(f"{tag}simetrización por inversión global de espines: |G| = 2 (un g por pareja, β óptimo)", flush=True)
sampler = make_sampler(model, N, a.M)
ec = max(1, min(a.e_chunk, a.M)); assert a.M % ec == 0
assert a.Mp % a.p_chunks == 0

# ── referencia exacta ──
ref, exact = None, None
D = 2 ** N
stag = f"{a.model}_{a.Lx}x{a.Ly}_J{Jr}" + (f"_h{a.h}" if a.model == "tfim" else "") + (f"_J2{a.J2}" if a.model == "j1j2" else "") + ("_obc" if a.bc == "obc" else "")
fsp = os.path.join(a.spectra_dir, stag + ".npy")
if N <= 16:
    if os.path.exists(fsp):
        ev = np.load(fsp); print(f"{tag}espectro leído de {fsp}", flush=True)
    else:
        t0_ = time.time()
        ev = spectrum2d_obs(tl, _obc_bonds, a.Lx, a.Ly, "obc", Jr, a.h)["E"] if a.bc == "obc" else spectrum2d(tl, a.Lx, a.Ly)
        print(f"{tag}espectro por bloques (traslaciones + paridad): {time.time() - t0_:.1f} s", flush=True)
        os.makedirs(a.spectra_dir, exist_ok=True); np.save(fsp, ev)
    from src_renyi.mps_ancilla.block_ed import mre as mre_fn
    ref = {k: v for k, v in mre_fn(ev, T).items() if k in ("E", "S2", "F")}
    print(f"{tag}MRE exacto: F={ref['F']:.6f} E={ref['E']:.6f} S2={ref['S2']:.5f}  (E0/N={ev[0] / N:.6f})", flush=True)
    if N <= 12:
        idx = np.arange(D); all_s = (2 * ((idx[:, None] >> np.arange(N)[None, :]) & 1) - 1).astype(np.float64)
        Hd = dense2d(tl, a.Lx, a.Ly)
        lossx = jax.jit(make_loss_fns_ov(model, all_s, Hd, T, ov, chunk=16)[0])
        exact = lambda p: (lambda r: (float(r[0]), float(r[1][0]), float(r[1][1])))(lossx(p))


@jax.jit
def grads(p, key, den):
    k1, k2 = jax.random.split(key)
    s = sampler(p, k1)
    sc = s.reshape(-1, ec, N)
    Ebar = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, a.M)[1], sc))
    gE = jax.lax.map(lambda c: jax.grad(lambda q: terms(q, c, Ebar, a.M)[0])(p), sc)
    gE = jax.tree_util.tree_map(lambda x: jnp.sum(x, 0), gE)
    sp_ = s[: a.Mp]
    t, lq = mix(p, sp_, k2)
    nc = a.p_chunks; mc = a.Mp // nc
    sc_ = sp_.reshape(nc, mc, N); tc_ = t.reshape(nc, mc * a.K, N); lc_ = lq.reshape(nc, mc * a.K)
    P = jnp.mean(jax.lax.map(lambda c: purity(p, c[0], c[1], c[2], a.K)[1][0], (sc_, tc_, lc_)))
    Pf = jax.lax.stop_gradient(P)
    kc = jax.random.split(jax.random.fold_in(k2, 7), nc)

    def lossG(q, c):
        LX, VX, beta = dXb(q, c[0], c[1], c[2], a.K, c[3])
        cb = 1.0 / nG + beta * (nG - 1) / nG
        return cb * purity(q, c[0], c[1], c[2], a.K, den, Pf)[0] + T * LX / den, (VX, cb)
    gs, (dV, cbs) = jax.lax.map(lambda c: jax.grad(lossG, has_aux=True)(p, c), (sc_, tc_, lc_, kc))
    gP = jax.tree_util.tree_map(lambda x: jnp.mean(x, 0), gs)
    PG = jnp.mean(cbs) * Pf + jnp.mean(dV)
    return Ebar, -jnp.log(P), -jnp.log(PG), jax.tree_util.tree_map(jnp.add, gE, gP)


ev_sampler = make_sampler(model, N, a.eval_M)
ecv = max(1, min(a.e_chunk, a.eval_M))


@jax.jit
def eval_batch(p, key):
    k1, k2 = jax.random.split(key)
    s = ev_sampler(p, k1)
    E = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, a.eval_M)[1], s.reshape(-1, ecv, N)))
    t, lq = mix(p, s[: a.Mp], k2)
    nc = a.p_chunks; mc = a.Mp // nc
    cs_ = (s[: a.Mp].reshape(nc, mc, N), t.reshape(nc, mc * a.K, N), lq.reshape(nc, mc * a.K))
    P = jnp.mean(jax.lax.map(lambda c: purity(p, c[0], c[1], c[2], a.K)[1][0], cs_))
    kc = jax.random.split(jax.random.fold_in(k2, 11), nc)
    vb = jax.lax.map(lambda c: dXb(p, c[0], c[1], c[2], a.K, c[3]), cs_ + (kc,))
    cb = 1.0 / nG + vb[2] * (nG - 1) / nG
    return E, P, jnp.mean(cb) * P + jnp.mean(vb[1])


def evaluate(p, seed):
    key = jax.random.PRNGKey(seed); Es, Ps, PGs = [], [], []
    for _ in range(a.eval_batches):
        key, k = jax.random.split(key); E, P, PG = eval_batch(p, k); Es.append(float(E)); Ps.append(float(P)); PGs.append(float(PG))
    Es, Ps, PGs = np.array(Es), np.array(Ps), np.array(PGs); S2 = -np.log(Ps.mean()); S2G = -np.log(PGs.mean())
    nb = a.eval_batches
    return dict(E=Es.mean(), E_err=Es.std(ddof=1) / np.sqrt(nb), S2_rho=S2, S2=S2G, S2_err=PGs.std(ddof=1) / np.sqrt(nb) / PGs.mean(),
                F=Es.mean() - T * S2G, F_rho=Es.mean() - T * S2)


if a.dtype == "c64":
    # 32 bits: x64 se apaga DESPUES de construirlo todo (models*.py y netket lo activan al importarse); F exacta en 64 bits
    jax.config.update("jax_enable_x64", False)
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), jnp.float32), params)
    if exact:
        _exact64 = exact

        def exact(p):
            with jax.enable_x64(True):
                return _exact64(jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), jnp.float64), p))
    print(f"{tag}c64: x64={jax.config.jax_enable_x64} params {jax.tree_util.tree_leaves(params)[0].dtype}", flush=True)
print(f"{tag}eform={a.eform} pest={a.pest} psym={a.psym} dtype={a.dtype}", flush=True)
print(f"{tag}{a.model} {a.Lx}x{a.Ly} N={N} T={T} chi={chi} arch={a.arch} n_params={count_params(params)} M={a.M} Mp={a.Mp} K={a.K} "
      f"steps={a.steps} lr={a.lr}  {jax.devices()}", flush=True)
sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(a.warmup, max(a.steps // 5, 1)), a.steps, a.lr * a.end_frac)
tx = optax.chain(optax.clip_by_global_norm(a.clip), optax.adam(sched))
opt = tx.init(params); ema = params; params0 = params


@jax.jit
def update(p, opt, ema, g):
    u, opt = tx.update(g, opt, p); p = optax.apply_updates(p, u)
    return p, opt, jax.tree_util.tree_map(lambda e, x: a.ema * e + (1 - a.ema) * x, ema, p)


key = jax.random.PRNGKey(a.seed + 100); hist = []
_k0 = jax.random.PRNGKey(a.seed + 55); _pg = []
for _ in range(8):                                       # denominador inicial: media de 8 lotes de evaluación
    _k0, _k = jax.random.split(_k0); _pg.append(float(eval_batch(params, _k)[2]))
den = float(np.mean(_pg)); print(f"{tag}P_G inicial = {den:.6g} (S2_G = {-np.log(den):.5f})", flush=True)
t0 = t_last = time.time()
for it in range(1, a.steps + 1):
    key, k = jax.random.split(key)
    E, S2r, S2, g = grads(params, k, den)
    den = a.tsym_ema * den + (1 - a.tsym_ema) * float(np.exp(-float(S2)))
    params, opt, ema = update(params, opt, ema, g)
    F = float(E) - T * float(S2); hist.append((float(E), float(S2), F, float(S2r)))
    if it % a.log_every == 0 or it == 1:
        msg = f"{tag}{it:6d} {(time.time() - t_last) / (a.log_every if it > 1 else 1):.3f}s/paso | MC E={float(E):.4f} S2={float(S2r):.4f} S2_G={float(S2):.4f} F_G={F:.4f}"
        if ref:
            msg += f" dF/N={(F - ref['F']) / N:+.5f}"
        if exact and it % (5 * a.log_every) == 0:
            Fx, Ex, Sx = exact(params); msg += f" | exacto F={Fx:.5f} dF/N={(Fx - ref['F']) / N:+.6f}"
        print(msg, flush=True); t_last = time.time()
    if a.max_hours and time.time() - t0 > 3600 * a.max_hours:
        print(f"{tag}max_hours en el paso {it}", flush=True); break

ema_hat = jax.tree_util.tree_map(lambda e, p0: (e - a.ema ** it * p0) / (1 - a.ema ** it), ema, params0)
res = dict(args=vars(a), n_params=count_params(params), steps_done=it, time_s=time.time() - t0, ref=ref)
for name, p in (("last", params), ("ema", ema_hat)):
    r = evaluate(p, a.seed + 999); res[name] = r
    msg = f"{tag}FINAL {name}: E={r['E']:.5f}±{r['E_err']:.5f} S2(ρ)={r['S2_rho']:.5f} S2_G={r['S2']:.5f}±{r['S2_err']:.5f} F_G={r['F']:.5f}"
    if ref:
        r["dF_per_site"] = (r["F"] - ref["F"]) / N; msg += f" dF/N={r['dF_per_site']:+.5f}"
    if exact:
        Fx, Ex, Sx = exact(p); r.update(F_ex=Fx, E_ex=Ex, S2_ex=Sx, dF_ex_per_site=(Fx - ref["F"]) / N)
        msg += f" | exacto F={Fx:.5f} E={Ex:.5f} S2={Sx:.5f} dF/N={(Fx - ref['F']) / N:+.6f}"
    print(msg, flush=True)
    save_params(os.path.join(a.out_dir, f"{a.label}_params{'' if name == 'last' else '_ema'}.msgpack"), p)
np.save(os.path.join(a.out_dir, f"{a.label}_hist.npy"), np.array(hist))
json.dump(res, open(os.path.join(a.out_dir, f"{a.label}.json"), "w"), indent=1, default=float)
print(f"{tag}guardado {a.out_dir}/{a.label}.json  ({(time.time() - t0) / 60:.1f} min)", flush=True)
