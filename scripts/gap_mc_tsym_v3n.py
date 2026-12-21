"""
gap_mc_tsym_v3n.py: copia de gap_mc_tsym_v3.py que no calcula espectro ni MRE con N > 22 (barridos a N=100).

gap_mc_tsym_v3.py — gap_mc_tsym_v2 (código del barrido J1-J2, con --nan_guard) + flags de velocidad, apagados por defecto,
que NO cambian el estimador (src_renyi/mps_ancilla/tsym_fast.py; validación en scripts/test_tsym_fast.py):
  --one_pass 1     energía y pureza en una sola pasada (la pérdida es lineal en Ebar y en la base Pf)
  --fuse 1         pureza + dXb comparten apply(s), apply(t), normas y log<Φ_t|Φ_s> (solo c64)
  --lab_fast 1     contracciones sin recorrer los sitios de la etiqueta de Sz (label_fast.py; con --fuse, c64)
  --unroll 1       scan de sitios desenrollado (con --lab_fast; mismas operaciones)
  --remat 0        sin recomputar las contracciones en el gradiente (con --lab_fast; más memoria)
  --p_groups G     β y pesos de dXb por grupos de Mp/G muestras (= v2 con --p_chunks G) con trozos --p_chunks mayores
  --compact_eloc 1 E_loc solo con las conexiones de elemento de matriz no nulo (eloc_compact.py; camino exacto de desborde)
Con los tres apagados, el paso es el de v2 línea a línea.

gap_mc_tsym.py — copia de gap_mc_hybrid.py que entrena F_G = E − T·S2(ρ_G), ρ_G = (1/|G|) Σ_g U_g ρ U_g† (trans_sym.py):
  --tsym T2|trasl|trasl_P|trasl_R; pureza simetrizada con UN elemento del grupo por pareja y variable de control de β óptimo (make_tsym_dX_beta):
  P_G = c_β P + Σ_k w_k (h_k − β w_k), c_β = 1/|G| + β(|G|−1)/|G|, P con el estimador de sector (--pest u1/u1c, --psym 1, --sz_label 1 obligatorios);
  denominador = media móvil de P̂_G (--tsym_ema).  Evaluación: S2 de ρ y de ρ_G; N <= 10: F_G exacto.
(Resto del docstring: el de gap_mc_hybrid.)

gap_mc_hybrid.py — copia de gap_mc_generic.py con --exact_part {E,S2}: sustituye el gradiente MC de la energía
(E) o de la pureza (S2) por el exacto (Ψ densa, N <= 10), para separar qué estimador limita el entrenamiento.

gap_mc_generic.py
=================
Entrenamiento MC de ARViT + ancilla MPS (F = E − T S2) para CUALQUIER hamiltoniano de espines de
src_renyi/mps_ancilla/generic_eloc.py (tfim, tfim_hz, tfim_dis, xxz, j1j2).
  energía : E_loc genérica (conexiones de NetKet, suma exacta sobre la ancilla), score + camino como mc_loss
  pureza  : estimador inclinado con mezcla de κ (make_tilted_purity + make_mix_partners), como gap_mc_tilted
Referencia: MRE exacto. xxz/j1j2 con PBC por bloques Sz + k (block_ed.py, hasta N ~ 20); resto por H densa (N <= 14).
            N <= 10: además F exacta del estado (ρ completa).
Uso:
  python scripts/gap_mc_generic.py --model j1j2 --J2 0.5 --N 10 --T 1 --chi 8 --arch vit:mlp --steps 3000 \
      --lr 1e-3 --label j1j2_test --out_dir data/gap_arch/generic

Estimadores (25-11; notas.md "Estimador de pureza de baja varianza", "Etiqueta clásica de Sz"):
  opción                     | qué hace                                              | modelos
  ---------------------------+-------------------------------------------------------+---------------------------------
  --pest tilted (defecto)    | inclinado, parejas en todo el espacio                 | todos
  --pest lowvar [--lv_dsh d] | inclinado (todo el espacio) + cascarón Hamming <= d   | todos (TFIM: d=1 = un movimiento)
  --pest u1 / u1c            | parejas en el sector de Sz de s (u1c: carga transport.)| solo j1j2, xxz (conservan Sz)
  --pest u1shell/loc1/ham2/  | sector + cascarón exacto por máscaras                 | solo j1j2, xxz
         loc2                |                                                       |
  --psym 1                   | forma simétrica de la pureza (todo el score en s)     | con lowvar y los de sector (no tilted)
  --cv 1                     | variable de control en el score de t (sin --psym)     | lowvar, u1, u1shell, máscaras (no u1c)
  --eform vmc                | gradiente de E en forma VMC (menos varianza)          | todos
  --sz_label 1               | etiqueta de Sz en la ancilla (ρ diagonal por bloques) | solo j1j2, xxz; con estimadores de sector
  Gradiente "combinado": --eform vmc --psym 1 + (u1 --sz_label 1 en j1j2/xxz | lowvar en el TFIM).
  Todo lo nuevo está desactivado por defecto (comportamiento por defecto = gap_mc_generic).
"""
import argparse, json, os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, ".."))
sys.path.insert(0, script_dir)
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["tfim", "tfim_hz", "xxz", "j1j2"])
ap.add_argument("--N", type=int, required=True); ap.add_argument("--T", type=float, required=True)
ap.add_argument("--obc", action="store_true"); ap.add_argument("--J", type=float, default=None)
ap.add_argument("--h", type=float, default=-1.5); ap.add_argument("--hz", type=float, default=-0.5)
ap.add_argument("--Delta", type=float, default=1.0); ap.add_argument("--J2", type=float, default=0.5)
ap.add_argument("--chi", type=int, default=8); ap.add_argument("--arch", default="vit:conv:r=1")
ap.add_argument("--d", type=int, default=16); ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--blocks", type=int, default=2)
ap.add_argument("--log_shift", type=float, default=0.0, help="L > 0: purity weights in units of e^{-L} (log q -> log q - L), so that P ~ e^{-S2} stays inside float32 at large N (c64 at N=100: P ~ 1e-40).  Initial L = expected S2 (N ln 2 from scratch, the previous S2 when chaining); recentred to the current S2 when |S2 - L| > --shift_tol (recompiles)")
ap.add_argument("--shift_tol", type=float, default=5.0)
ap.add_argument("--ckpt_every", type=int, default=0, help="> 0: also save the parameters and their bias-corrected EMA every this many steps (<label>_step<it>_params[_ema].msgpack)")
ap.add_argument("--clip_rel", type=float, default=0.0, help="k > 0: relative clipping instead of --clip: scale the gradient down to k * (running mean of |g|) when |g| exceeds it; the running mean (--clip_rel_ema, bias-corrected) skips the clipped steps; no clipping in the first --clip_rel_warm steps")
ap.add_argument("--clip_rel_ema", type=float, default=0.99)
ap.add_argument("--clip_rel_warm", type=int, default=20)
ap.add_argument("--beta_ema", type=float, default=0.0, help="r in (0, 1): the control-variate beta of the symmetrized purity is one value for all groups, a running average (factor r, bias-corrected) of the per-group estimates of the PREVIOUS steps, instead of each group's own estimate (fast path only)")
ap.add_argument("--beta0", type=float, default=0.5, help="--beta_ema: beta of the first step")
ap.add_argument("--mix_chunks", type=int, default=1, help="> 1: draw the partners in this many consecutive chunks of samples (memory at large Mp*K; same distribution, different random stream)")
ap.add_argument("--grad_dump", default=None, help="path .npz: after the initial recentring, save E, S2, S2_G and the flattened gradient for --grad_dump_n fixed keys, then exit (no training)")
ap.add_argument("--grad_dump_n", type=int, default=4)
ap.add_argument("--grad_diag", default=None, help="path .npz: diagnostic of the S2_G gradient estimator on the initial parameters, then exit.  "
                "Paired batches (keys 30000+b, --diag_nb): energy gradient and, per --diag_groups and with one fixed beta, the purity "
                "pieces gs, gl (gP = gs - base 2T/den gl), P, P_G; reference batches (keys 20000+b, --diag_nref): fixed beta only, "
                "summed in 16 blocks; --diag_ab batches of per-pair log-weights for the A/B split.  Needs the fast path.")
ap.add_argument("--diag_groups", type=int, nargs="+", default=[64, 8], help="p_groups compared on the same batches (per-group beta)")
ap.add_argument("--diag_nb", type=int, default=64)
ap.add_argument("--diag_nref", type=int, default=256)
ap.add_argument("--diag_ab", type=int, default=16, help="batches of log-weights for the A/B split")
ap.add_argument("--diag_beta", type=float, default=None, help="fixed beta (default: mean per-group beta of the largest groups on the paired batches)")
ap.add_argument("--eval_parts", default=None, help="path .npz: on the initial parameters (after the recentring), save per batch and per p_groups group "
                "E, P_g, H_g = sum w_k h_k, W_g = sum w_k w_k and the in-group beta_g, for --eval_batches batches, then exit (no training).  "
                "P_G of a group for any beta: (1/|G| + beta (|G|-1)/|G|) P_g + H_g - beta W_g, so every beta estimator can be compared offline on the same batches")
ap.add_argument("--eval_seed", type=int, default=None, help="with --eval_parts: PRNG seed of the evaluation batches (default seed + 999)")
ap.add_argument("--dump_shift_offset", type=float, default=0.0, help="with --grad_dump: add this to L after the initial recentring (den, in units of e^{-L}, rescaled by e^{+offset}), to test that the gradient does not depend on L")
ap.add_argument("--kv_sample", type=int, default=0, help="1: autoregressive sampling with a key/value cache (kv_cache.py; same samples, ~1 forward pass instead of N)")
ap.add_argument("--kv_partners", type=int, default=0, help="1: u1c partner proposal with a key/value cache (kv_partners.py; same partners, ~1 ARViT pass instead of N)")
ap.add_argument("--eloc_window", type=int, default=0, help="1: thermal E_loc per flipped bond with the ARViT key/value cache and the ancilla environments (eloc_window.py; j1j2, vit:conv, --lab_fast; same value and gradient)")
ap.add_argument("--real_anc", type=int, default=0, help="1: ancilla contractions in real arithmetic (AltModel tensors are real; same values; with --lab_fast)")
ap.add_argument("--fused_contract", type=int, default=0, help="1: ancilla contractions with the fused Pallas kernel (fused_contract.py; with --real_anc; same values)")
ap.add_argument("--n_buckets", type=int, default=8, help="--eloc_window: start buckets of the key/value suffix")
ap.add_argument("--pair_chunk", type=int, default=256, help="--eloc_window: flipped bonds per chunk")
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
ap.add_argument("--nan_guard", type=int, default=0, help="1: salta los pasos con E, S2 o gradiente no finitos (sin tocar params, opt, EMA ni den); para tras 50 seguidos")
ap.add_argument("--e_chunk", type=int, default=128); ap.add_argument("--log_every", type=int, default=50)
ap.add_argument("--eval_M", type=int, default=4096); ap.add_argument("--eval_batches", type=int, default=16)
ap.add_argument("--max_hours", type=float, default=None)
ap.add_argument("--spectra_dir", default="data/gap_arch/generic/spectra", help="caché de espectros por bloques")
ap.add_argument("--exact_part", default="none", choices=["none", "E", "S2"])
ap.add_argument("--p_chunks", type=int, default=1, help="pureza por trozos de s (mismo estimador: P̂ global fijo como den y base)")
ap.add_argument("--pest", default="tilted", choices=["tilted", "u1", "u1shell", "loc1", "ham2", "loc2", "u1c", "lowvar"],
                help="estimador de pureza: tilted (make_tilted_purity) | u1 (parejas en el sector de Sz de s, "
                     "purity_lowvar) | u1shell (u1 + d=0 y d=2 exactos) | loc1/ham2/loc2 (sector + cascarón por máscaras)")
ap.add_argument("--lv_dsh", type=int, default=-1, help="pest lowvar: cascarón exacto de Hamming <= lv_dsh (-1 = ninguno)")
ap.add_argument("--psym", type=int, default=0, help="forma simétrica de la pureza (todo el score en s; purity_lowvar, sym)")
ap.add_argument("--eform", default="std", choices=["std", "vmc"],
                help="gradiente de la energía: std (score + camino, make_energy_terms) | vmc (vmc_energy, forma de estado puro)")
ap.add_argument("--cmu", type=float, default=0.3, help="pest u1c: μ de la carga transportada (purity_charge.py)")
ap.add_argument("--ckap", type=float, default=0.5, help="pest u1c: κ de las componentes c = -1, 0, +1")
ap.add_argument("--sz_label", type=int, default=0, help="1: etiqueta clásica de Sz en la ancilla (sz_label.py; ρ diagonal por bloques; solo j1j2/xxz y estimadores de sector)")
ap.add_argument("--cv", type=int, default=0, help="variable de control en el score de t (purity_lowvar)")
ap.add_argument("--tsym", required=True, choices=["T2", "trasl", "trasl_P", "trasl_R"])
ap.add_argument("--tsym_ema", type=float, default=0.99, help="media móvil del denominador P_G")
ap.add_argument("--dtype", default="c128", choices=["c128", "c64"],
                help="c64: entrenamiento en 32 bits con los log de solapes protegidos (trans_sym_safe, safe_logs); F exacta en 64 bits")
ap.add_argument("--one_pass", type=int, default=0, help="1: E y P en una pasada (tsym_fast, mismo estimador)")
ap.add_argument("--fuse", type=int, default=0, help="1: pureza + dXb con piezas comunes (tsym_fast, solo c64)")
ap.add_argument("--lab_fast", type=int, default=0, help="1: etiqueta de Sz analítica en las contracciones (label_fast)")
ap.add_argument("--unroll", type=int, default=0, help="1: scan de sitios desenrollado (con --lab_fast)")
ap.add_argument("--remat", type=int, default=1, help="0: sin jax.checkpoint por sitio en las contracciones (con --lab_fast)")
ap.add_argument("--p_groups", type=int, default=None,
                help="grupos de la pureza para β, n_g y el elemento del grupo (= --p_chunks de v2); con --fuse, los trozos de memoria "
                     "--p_chunks pueden ser mayores sin cambiar el estimador.  También fija los trozos de la evaluación.")
ap.add_argument("--compact_eloc", type=int, default=0, help="1: E_loc sin las conexiones de relleno (eloc_compact)")
ap.add_argument("--label", required=True); ap.add_argument("--out_dir", default="data/gap_arch/generic")
a = ap.parse_args()

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax
from src_renyi.mps_ancilla.training import make_sampler, make_loss_fns
if a.dtype == "c64":
    from src_renyi.mps_ancilla.safe_logs import enable_safe_logs   # log|<φ_t|φ_s>|^2 sin NaN en 32 bits
    enable_safe_logs()
from src_renyi.mps_ancilla.tilted_loss import make_mix_partners, make_tilted_purity
from src_renyi.mps_ancilla.models_alt import build_alt_model
from src_renyi.mps_ancilla.models import count_params
from src_renyi.mps_ancilla.ladder import init_params, load_params, save_params
from src_renyi.mps_ancilla.generic_eloc import build_hamiltonian, make_energy_terms

assert "/data/0" not in os.path.abspath(a.out_dir), "no escribir en data/0"
os.makedirs(a.out_dir, exist_ok=True)
N, T, chi, tag = a.N, a.T, a.chi, f"[{a.label}] "
H = build_hamiltonian(a.model, N, obc=a.obc, J=a.J, h=a.h, hz=a.hz, Delta=a.Delta, J2=a.J2)
model = build_alt_model(N, chi, a.arch, a.d, a.heads, a.blocks)
if a.sz_label:
    from src_renyi.mps_ancilla.sz_label import SzLabelModel
    assert a.pest not in ("tilted", "lowvar") and a.exact_part == "none", "--sz_label no vale con tilted/lowvar (parejas fuera del sector: log 0)"
    model = SzLabelModel(model, N); print(f"{tag}etiqueta de Sz en la ancilla: {model.n_label} sitios extra", flush=True)
if a.init == "scratch":
    params = init_params(model, N, a.seed)
elif a.init_chi and a.init_chi != chi:
    from pad_chi_mlp import pad_chi_mlp
    assert a.init_chi < chi
    p_small = load_params(a.init, build_alt_model(N, a.init_chi, a.arch, a.d, a.heads, a.blocks), N)
    params = pad_chi_mlp(p_small, init_params(model, N, a.seed), N, a.init_chi, chi, a.pad_noise, a.seed)
    print(f"{tag}init: {a.init} ampliado chi {a.init_chi} -> {chi} (ruido {a.pad_noise:g})", flush=True)
else:
    params = load_params(a.init, model, N)
if a.eform == "vmc":
    from src_renyi.mps_ancilla.vmc_energy import make_energy_terms_vmc
    terms = make_energy_terms_vmc(model, chi, H)
else:
    terms = make_energy_terms(model, chi, H)
from src_renyi.mps_ancilla.sz_label import assert_sz_ok
assert_sz_ok(a.model, a.pest, bool(a.sz_label))
if a.pest == "tilted":
    purity = make_tilted_purity(model, N, chi, T)
    mix = make_mix_partners(model, N, a.kappas, a.K)
elif a.pest == "lowvar":
    from src_renyi.mps_ancilla.purity_lowvar import make_lowvar_purity
    purity = make_lowvar_purity(model, N, chi, T, a.kappas, a.K, dsh=a.lv_dsh, cv_t=bool(a.cv), sym=bool(a.psym))
    mix = make_mix_partners(model, N, a.kappas, a.K)
else:
    from src_renyi.mps_ancilla.purity_lowvar import make_u1_mix_partners, make_u1_lowvar_purity, make_u1_mask_purity
    if a.pest == "u1c":
        from src_renyi.mps_ancilla.purity_charge import make_charge_mix_partners, charge_comps
        assert not a.cv, "u1c: la variable de control usa la densidad u1"
        purity = make_u1_lowvar_purity(model, N, chi, T, a.kappas, a.K, shell=False, cv_t=False, sym=bool(a.psym))
    elif a.pest in ("u1", "u1shell"):
        purity = make_u1_lowvar_purity(model, N, chi, T, a.kappas, a.K, shell=a.pest == "u1shell", cv_t=bool(a.cv),
                                       sym=bool(a.psym))
    else:
        purity = make_u1_mask_purity(model, N, chi, T, a.kappas, a.K, kind=a.pest, cv_t=bool(a.cv), sym=bool(a.psym))
    mix = (make_charge_mix_partners(model, N, charge_comps(a.ckap), a.cmu, a.K) if a.pest == "u1c"
           else make_u1_mix_partners(model, N, a.kappas, a.K))
assert not (a.psym and a.pest == "tilted"), "--psym solo con los estimadores de purity_lowvar"
if a.kv_partners:
    assert a.pest == "u1c", "--kv_partners: only the u1c proposal"
    from src_renyi.mps_ancilla.kv_partners import make_charge_mix_partners_cached
    mix = make_charge_mix_partners_cached(model, N, charge_comps(a.ckap), a.cmu, a.K)
SHIFT = [a.log_shift]          # read when tracing: change it only together with jax.clear_caches()
if a.log_shift:
    _mix_unshifted = mix

    def mix(p, s, k):
        """Partners with log q - L: every purity weight (w, h, P, VX, den) is multiplied by e^{L}; beta is invariant."""
        t, lq = _mix_unshifted(p, s, k)
        return t, lq - SHIFT[0]
if a.mix_chunks > 1:
    _mix_whole = mix

    def mix(p, s, k):
        """Partners of consecutive chunks of samples, one key per chunk; partner order (sample-major) unchanged."""
        n = a.mix_chunks; ks = jax.random.split(k, n)
        t, lq = jax.lax.map(lambda c: _mix_whole(p, c[0], c[1]), (s.reshape(n, -1, s.shape[1]), ks))
        return t.reshape(-1, t.shape[-1]), lq.reshape(-1)
if a.kv_sample:
    from src_renyi.mps_ancilla.kv_cache import make_cached_sampler
    make_sampler = lambda model, N, M: make_cached_sampler(model, M)
sampler = make_sampler(model, N, a.M)
assert a.pest in ("u1", "u1c") and a.sz_label and a.psym and a.p_chunks > 1, "--tsym: --pest u1/u1c, --sz_label 1, --psym 1, --p_chunks > 1"
from src_renyi.mps_ancilla.trans_sym import group_elements, representatives, make_tsym_dX_beta
_els = group_elements(N, a.tsym); _reps = representatives(_els); nG = len(_els)
if a.dtype == "c64":
    from src_renyi.mps_ancilla.trans_sym_safe import make_tsym_dX_beta_safe as make_tsym_dX_beta
dXb = make_tsym_dX_beta(model, chi, _reps, nG)          # β óptimo del lote (β=1 diff1, β=0 direct1)
print(f"{tag}simetrización {a.tsym}: |G| = {nG}, representantes {len(_reps)} (un g por pareja, variable de control con β óptimo)", flush=True)
ec = max(1, min(a.e_chunk, a.M)); assert a.M % ec == 0

# ── referencia exacta ──
# MRE: xxz / j1j2 con PBC -> espectro por bloques Sz + k (block_ed, cualquier N hasta ~20; caché en --spectra_dir);
#      resto -> H densa (N <= 14).  N <= 10: además F exacta del estado (ρ completa).
ref, exact, ev = None, None, None
D = 2 ** N
use_blocks = a.model in ("xxz", "j1j2") and not a.obc and N <= 22             # N grande: sin espectro ni MRE
if use_blocks:
    from src_renyi.mps_ancilla.block_ed import spectrum
    Jr = 1.0 if a.J is None else a.J
    stag = (f"{a.model}_J2{a.J2}_N{N}" if a.model == "j1j2" else f"{a.model}_D{a.Delta}_N{N}") + ("" if Jr == 1.0 else f"_J{Jr}")
    fsp = os.path.join(a.spectra_dir, stag + ".npy")
    if os.path.exists(fsp):
        ev = np.load(fsp); print(f"{tag}espectro leído de {fsp}", flush=True)
    else:
        t0 = time.time(); ev = spectrum(a.model, N, J=Jr, J2=a.J2, Delta=a.Delta)
        print(f"{tag}espectro por bloques Sz+k: {time.time() - t0:.1f} s", flush=True)
        if not os.path.abspath(a.spectra_dir).count("/data/0"):
            os.makedirs(a.spectra_dir, exist_ok=True); np.save(fsp, ev)
    assert len(ev) == D
if N <= 10 or (ev is None and N <= 14):
    idx = np.arange(D); all_s = (2 * ((idx[:, None] >> np.arange(N)[None, :]) & 1) - 1).astype(np.float64)
    sp, mels = H.to_jax_operator().get_conn_padded(jnp.asarray(all_s))
    sp, mels = np.asarray(sp), np.asarray(mels).real
    col = (((sp + 1) / 2).astype(np.int64) << np.arange(N)).sum(-1)
    Hd = np.zeros((D, D)); np.add.at(Hd, (np.repeat(idx, sp.shape[1]), col.ravel()), mels.ravel())
    assert np.allclose(Hd, Hd.T)
    if ev is None:
        ev = np.linalg.eigvalsh(Hd)
    else:
        assert np.abs(np.linalg.eigvalsh(Hd) - ev).max() < 1e-8, "espectro por bloques != H densa"
    if N <= 10:
        lossx = jax.jit(make_loss_fns(model, all_s, Hd, T, chunk=64)[0])
        exact = lambda p: (lambda r: (float(r[0]), float(r[1][0]), float(r[1][1])))(lossx(p))
if ev is not None:
    from src_renyi.mps_ancilla.block_ed import mre as mre_fn      # raíz de mínima F (puede haber varias)
    ref = {k: v for k, v in mre_fn(ev, T).items() if k in ("E", "S2", "F")}
    print(f"{tag}MRE exacto: F={ref['F']:.6f} E={ref['E']:.6f} S2={ref['S2']:.5f}  (E0/N={ev[0] / N:.6f})", flush=True)

if exact is not None:                                    # N <= 10: F_G exacto (ρ completa con la etiqueta, grupo entero)
    from src_renyi.mps_ancilla.training import compute_rho
    _J = [(((sg_ * all_s[:, pm] + 1) / 2).astype(np.int64) << np.arange(N)).sum(1) for pm, sg_ in _els]
    _cr = jax.jit(lambda p: compute_rho(model, p, jnp.asarray(all_s), 64))

    def exact(p):
        r = np.asarray(_cr(p)); E = float(np.real(np.sum(Hd.T * r)))
        PG = float(np.mean([np.real(np.sum(r * r[np.ix_(j, j)].T)) for j in _J]))
        return E - T * (-np.log(PG)), E, -np.log(PG)


assert a.exact_part == "none" or N <= 10
if a.exact_part != "none":
    Sx = jnp.asarray(all_s); Hx = jnp.asarray(Hd)

    def psi_dense(p):
        lA, Mt = model.apply({"params": p}, Sx)
        v = Mt[:, 0, :, 0, :]
        for k in range(1, N):
            v = jnp.einsum("sbi,saij->sbaj", v, Mt[:, k]).reshape(D, -1, Mt.shape[-1])
        phi = v[..., 0]; phi = phi / jnp.linalg.norm(phi, axis=1, keepdims=True)
        lA = lA - jnp.max(jnp.real(lA)); return jnp.exp(lA)[:, None] * phi

    def E_exact(p):
        Ps = psi_dense(p); tr = jnp.real(jnp.sum(jnp.abs(Ps) ** 2))
        return jnp.real(jnp.sum(Ps.conj() * (Hx @ Ps))) / tr

    def S2_exact(p):
        Ps = psi_dense(p); tr = jnp.real(jnp.sum(jnp.abs(Ps) ** 2)); G = Ps.conj().T @ Ps
        return -jnp.log(jnp.sum(jnp.abs(G) ** 2) / tr ** 2)


def grads_v2(p, key, den):
    k1, k2 = jax.random.split(key)
    s = sampler(p, k1)
    sc = s.reshape(-1, ec, N)
    Ebar = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, a.M)[1], sc))
    gE = jax.lax.map(lambda c: jax.grad(lambda q: terms(q, c, Ebar, a.M)[0])(p), sc)
    gE = jax.tree_util.tree_map(lambda x: jnp.sum(x, 0), gE)
    sp_ = s[: a.Mp]
    t, lq = mix(p, sp_, k2)
    if a.p_chunks == 1:
        (_, (P, _, _, _)), gP = jax.value_and_grad(purity, has_aux=True)(p, sp_, t, lq, a.K)
    else:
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
    if a.exact_part == "E":
        Ebar, gE = jax.value_and_grad(E_exact)(p)
    elif a.exact_part == "S2":
        S2x, gS = jax.value_and_grad(S2_exact)(p); gP = jax.tree_util.tree_map(lambda x: -T * x, gS); P = jnp.exp(-S2x)
    return Ebar, -jnp.log(P), -jnp.log(PG), jax.tree_util.tree_map(jnp.add, gE, gP)


assert a.p_groups is None or a.fuse, "--p_groups solo con --fuse"
assert not a.fuse or a.p_groups, ("--fuse exige --p_groups (β y n_g de dXb por grupo; para reproducir el barrido: "
                                  "--p_groups 64, el --p_chunks de v2)")
if a.one_pass or a.fuse or a.compact_eloc or a.lab_fast:
    assert a.exact_part == "none" and a.eform == "vmc" and a.pest == "u1c"
    from src_renyi.mps_ancilla.tsym_fast import make_grads_fast
    _B = dict(H=H, model=model, terms=terms, purity=purity, mix=mix, sampler=sampler, reps=_reps, nG=nG, dXb=dXb,
              N=N, chi=chi, T=T, M=a.M, Mp=a.Mp, K=a.K, kappas=a.kappas, dtype=a.dtype)
    _tfn = None
    if a.compact_eloc:
        from src_renyi.mps_ancilla.eloc_compact import make_energy_terms_compact
        _tfn = make_energy_terms_compact(_B)
    if a.eloc_window:
        assert a.model == "j1j2" and a.J in (None, 1.0) and a.lab_fast and not a.compact_eloc and not a.obc, "--eloc_window: j1j2 (J = 1, PBC) with --lab_fast"
        from src_renyi.mps_ancilla.eloc_window import make_energy_terms_window
        _tfn = make_energy_terms_window(_B, a.J2, n_buckets=a.n_buckets, pair_chunk=a.pair_chunk)
        terms = _tfn                                   # also in the evaluation (same values)
    grads = jax.jit(make_grads_fast(_B, a.e_chunk, a.p_chunks, one_pass=bool(a.one_pass), fuse=bool(a.fuse), terms_fn=_tfn, lab=bool(a.lab_fast),
                                     unroll=True if a.unroll else 1, remat=bool(a.remat), p_groups=a.p_groups,
                                     real_anc=bool(a.real_anc), fused_contract=bool(a.fused_contract)))
    print(f"{tag}paso rápido: kv_partners={a.kv_partners} eloc_window={a.eloc_window} real_anc={a.real_anc} fused_contract={a.fused_contract} one_pass={a.one_pass} fuse={a.fuse} compact_eloc={a.compact_eloc} lab_fast={a.lab_fast} unroll={a.unroll} remat={a.remat} p_groups={a.p_groups}", flush=True)
else:
    grads = jax.jit(grads_v2)


ev_sampler = make_sampler(model, N, a.eval_M)
ecv = max(1, min(a.e_chunk, a.eval_M))


@jax.jit
def eval_batch(p, key):
    k1, k2 = jax.random.split(key)
    s = ev_sampler(p, k1)
    E = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, a.eval_M)[1], s.reshape(-1, ecv, N)))
    t, lq = mix(p, s[: a.Mp], k2)
    if (a.p_groups or a.p_chunks) == 1:
        _, (P, _, _, _) = purity(p, s[: a.Mp], t, lq, a.K)
    else:
        nc = a.p_groups or a.p_chunks; mc = a.Mp // nc
        cs_ = (s[: a.Mp].reshape(nc, mc, N), t.reshape(nc, mc * a.K, N), lq.reshape(nc, mc * a.K))
        P = jnp.mean(jax.lax.map(lambda c: purity(p, c[0], c[1], c[2], a.K)[1][0], cs_))
        kc = jax.random.split(jax.random.fold_in(k2, 11), nc)
        vb = jax.lax.map(lambda c: dXb(p, c[0], c[1], c[2], a.K, c[3]), cs_ + (kc,))
        cb = 1.0 / nG + vb[2] * (nG - 1) / nG
        PGv = jnp.mean(cb) * P + jnp.mean(vb[1])
    return E, P, PGv


def evaluate(p, seed):
    key = jax.random.PRNGKey(seed); Es, Ps, PGs = [], [], []
    for _ in range(a.eval_batches):
        key, k = jax.random.split(key); E, P, PG = eval_batch(p, k); Es.append(float(E)); Ps.append(float(P)); PGs.append(float(PG))
    Es, Ps, PGs = np.array(Es), np.array(Ps), np.array(PGs); S2 = SHIFT[0] - np.log(Ps.mean()); S2G = SHIFT[0] - np.log(PGs.mean())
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
print(f"{tag}{a.model} N={N} T={T} chi={chi} arch={a.arch} n_params={count_params(params)} M={a.M} Mp={a.Mp} K={a.K} "
      f"steps={a.steps} lr={a.lr}  {jax.devices()}", flush=True)
sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(a.warmup, max(a.steps // 5, 1)), a.steps, a.lr * a.end_frac)
tx = optax.adam(sched) if a.clip_rel else optax.chain(optax.clip_by_global_norm(a.clip), optax.adam(sched))
assert not a.beta_ema or (a.lab_fast or a.one_pass or a.fuse), "--beta_ema: fast path only"
g_norm = jax.jit(optax.global_norm)
g_scale = jax.jit(lambda g, c: jax.tree_util.tree_map(lambda x: x * c, g))
cr_acc = cr_w = 0.0; n_cr = n_clipped = 0                       # --clip_rel running mean of |g|
b_acc = b_w = 0.0; beta_cur = a.beta0                           # --beta_ema running beta
opt = tx.init(params); ema = params; params0 = params


@jax.jit
def update(p, opt, ema, g):
    u, opt = tx.update(g, opt, p); p = optax.apply_updates(p, u)
    return p, opt, jax.tree_util.tree_map(lambda e, x: a.ema * e + (1 - a.ema) * x, ema, p)


key = jax.random.PRNGKey(a.seed + 100); hist = []
_k0 = jax.random.PRNGKey(a.seed + 55); _pg = []
for _ in range(8):                                       # denominador inicial: media de 8 lotes de evaluación
    _k0, _k = jax.random.split(_k0); _pg.append(float(eval_batch(params, _k)[2]))
den = float(np.mean(_pg)); print(f"{tag}P_G inicial = {den:.6g} (S2_G = {SHIFT[0] - np.log(den):.5f}, desplazamiento L = {SHIFT[0]:.4g})", flush=True)
if a.log_shift:
    if not (np.isfinite(den) and den > 0):
        raise FloatingPointError(f"initial P_G = {den} with --log_shift {a.log_shift}: choose L closer to the expected S2")
    SHIFT[0] -= float(np.log(den)); den = 1.0; jax.clear_caches()
    print(f"{tag}desplazamiento recentrado: L = {SHIFT[0]:.5f}", flush=True)
if a.eval_parts:
    if a.dtype == "c64":
        from src_renyi.mps_ancilla.trans_sym_safe import make_tsym_dX_one_safe as _make_one
    else:
        from src_renyi.mps_ancilla.trans_sym import make_tsym_dX_one as _make_one
    _one = _make_one(model, chi, _reps, nG, form="parts")
    _ng = a.p_groups or a.p_chunks; _mg = a.Mp // _ng

    def _group_parts(p, c):
        wk, _, hval, w, _ = _one(p, c[0], c[1], c[2], a.K, c[3])
        var_w = jnp.var(w)
        beta = jnp.mean((hval - hval.mean()) * (w - w.mean())) / jnp.maximum(var_w, jnp.finfo(w.dtype).tiny)
        return purity(p, c[0], c[1], c[2], a.K)[1][0], jnp.sum(wk * hval), jnp.sum(wk * w), beta

    @jax.jit
    def _parts_batch(p, key):
        k1, k2 = jax.random.split(key)
        s = ev_sampler(p, k1)
        E = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, a.eval_M)[1], s.reshape(-1, ecv, N)))
        t, lq = mix(p, s[: a.Mp], k2)
        cs_ = (s[: a.Mp].reshape(_ng, _mg, N), t.reshape(_ng, _mg * a.K, N), lq.reshape(_ng, _mg * a.K),
               jax.random.split(jax.random.fold_in(k2, 11), _ng))
        return (E,) + jax.lax.map(lambda c: _group_parts(p, c), cs_)

    _key = jax.random.PRNGKey(a.seed + 999 if a.eval_seed is None else a.eval_seed); _rows = []; _t = time.time()
    for b in range(a.eval_batches):
        _key, _k = jax.random.split(_key)
        _rows.append([np.asarray(x, np.float64) for x in _parts_batch(params, _k)])
        if (b + 1) % 64 == 0:
            print(f"{tag}eval_parts: batch {b + 1}/{a.eval_batches} ({time.time() - _t:.0f} s)", flush=True)
    _out = dict(L=SHIFT[0], nG=nG, T=T, N=N, Mp=a.Mp, M=a.eval_M, K=a.K, p_groups=_ng,
                E=np.array([r[0] for r in _rows]), P=np.stack([r[1] for r in _rows]), H=np.stack([r[2] for r in _rows]),
                W=np.stack([r[3] for r in _rows]), beta=np.stack([r[4] for r in _rows]))
    np.savez(a.eval_parts, **_out)
    _cb = 1.0 / nG + _out["beta"] * (nG - 1) / nG
    _pg_prod = _cb.mean(1) * _out["P"].mean(1) + (_out["H"] - _out["beta"] * _out["W"]).mean(1)
    print(f"{tag}eval_parts: E={_out['E'].mean():.5f} S2_G(per-group beta, product of means)={SHIFT[0] - np.log(_pg_prod.mean()):.5f} "
          f"saved {a.eval_parts}", flush=True)
    sys.exit(0)
if a.grad_dump:
    if a.dump_shift_offset:
        SHIFT[0] += a.dump_shift_offset; den *= float(np.exp(a.dump_shift_offset)); jax.clear_caches()
    rows = []
    for i in range(a.grad_dump_n):
        E, S2r, S2, g = grads(params, jax.random.PRNGKey(10_000 + i), den)
        flat = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(g)])
        rows.append((float(E), float(S2r) + SHIFT[0], float(S2) + SHIFT[0], flat))
        print(f"{tag}grad_dump key {i}: E={rows[-1][0]:.5f} S2={rows[-1][1]:.5f} S2_G={rows[-1][2]:.5f} |g|={np.linalg.norm(flat):.6g}", flush=True)
    np.savez(a.grad_dump, E=np.array([r[0] for r in rows]), S2=np.array([r[1] for r in rows]),
             S2_G=np.array([r[2] for r in rows]), g=np.stack([r[3] for r in rows]), L=SHIFT[0], den=den)
    sys.exit(0)
if a.grad_diag:
    import math
    from src_renyi.mps_ancilla.tsym_fast import make_grads_fast, make_pair_logw
    assert a.lab_fast and a.fuse and a.one_pass, "--grad_diag: fast path only (--lab_fast 1 --fuse 1 --one_pass 1)"
    _flat = lambda g: jnp.concatenate([jnp.ravel(x) for x in jax.tree_util.tree_leaves(g)])  # noqa: E731
    _den = jnp.float32(den)

    def _build(groups):
        chunks = math.gcd(groups, a.p_chunks)
        g = make_grads_fast(_B, a.e_chunk, chunks, one_pass=True, fuse=True, terms_fn=_tfn, lab=True,
                            unroll=True if a.unroll else 1, remat=bool(a.remat), p_groups=groups,
                            real_anc=bool(a.real_anc), fused_contract=bool(a.fused_contract))
        return g, chunks

    def _pairs_fn(groups, fixed):
        g, nc = _build(groups)

        def fn(p, key, beta):
            k1, k2 = jax.random.split(key)
            sp_ = sampler(p, k1)[: a.Mp]
            t, lq = mix(p, sp_, k2)
            kc = jax.random.split(jax.random.fold_in(k2, 7), groups).reshape(nc, groups // nc, 2)
            P, PG, gs, gl, cbs = g.pairs_parts(p, sp_, t, lq, kc, _den, beta if fixed else None)
            return P, PG, _flat(gs), _flat(gl), (jnp.ravel(cbs) - 1.0 / nG) * nG / (nG - 1)
        return jax.jit(fn)

    _gE, _ = _build(max(a.diag_groups))

    @jax.jit
    def _energy_fn(p, key):
        k1, _ = jax.random.split(key)
        Ebar, gE = _gE.energy(p, sampler(p, k1))
        return Ebar, _flat(gE)

    _logw = make_pair_logw(_B, lab=True)

    @jax.jit
    def _ab_fn(p, key):
        k1, k2 = jax.random.split(key)
        sp_ = sampler(p, k1)[: a.Mp]
        t, lq = mix(p, sp_, k2)
        nc = a.p_chunks; mc = a.Mp // nc
        cs = (sp_.reshape(nc, mc, N), t.reshape(nc, mc * a.K, N), lq.reshape(nc, mc * a.K))
        return jax.lax.map(lambda c: _logw(p, c[0], c[1], c[2]), cs).reshape(a.Mp, a.K)

    out = dict(L=SHIFT[0], den=float(den), T=T, K=a.K, Mp=a.Mp, M=a.M, nG=nG, groups=np.array(a.diag_groups))
    t_diag = time.time()
    keysB = [jax.random.PRNGKey(30_000 + b) for b in range(a.diag_nb)]
    E_B, gE_B = zip(*[(float(e), np.asarray(g, np.float32)) for e, g in (_energy_fn(params, k) for k in keysB)])
    out.update(E_B=np.array(E_B), gE_B=np.stack(gE_B))
    print(f"{tag}diag: energy on {a.diag_nb} paired batches ({time.time() - t_diag:.0f} s)", flush=True)
    for groups in a.diag_groups:
        fn = _pairs_fn(groups, False)
        rows = [fn(params, k, 0.0) for k in keysB]
        for i, name in enumerate(("P", "PG", "gs", "gl", "beta")):
            out[f"{name}_g{groups}"] = np.stack([np.asarray(r[i], np.float32 if name in ("gs", "gl") else np.float64) for r in rows])
        print(f"{tag}diag: p_groups {groups}: S2_G(pooled) {SHIFT[0] - np.log(out[f'PG_g{groups}'].mean()):.4f} "
              f"beta mean {out[f'beta_g{groups}'].mean():.4f} sd {out[f'beta_g{groups}'].std():.4f} ({time.time() - t_diag:.0f} s)", flush=True)
    beta_fixed = a.diag_beta if a.diag_beta is not None else float(out[f"beta_g{max(a.diag_groups)}"].mean())
    out["beta_fixed"] = beta_fixed
    fnx = _pairs_fn(max(a.diag_groups), True)
    rows = [fnx(params, k, beta_fixed) for k in keysB]
    for i, name in enumerate(("P", "PG", "gs", "gl")):
        out[f"{name}_fixed"] = np.stack([np.asarray(r[i], np.float32 if name in ("gs", "gl") else np.float64) for r in rows])
    print(f"{tag}diag: fixed beta {beta_fixed:.4f}: S2_G(pooled) {SHIFT[0] - np.log(out['PG_fixed'].mean()):.4f} ({time.time() - t_diag:.0f} s)", flush=True)
    nblk = 16
    acc = {n: np.zeros((nblk,) + sh, np.float64) for n, sh in (("gE", gE_B[0].shape), ("gs", gE_B[0].shape), ("gl", gE_B[0].shape),
                                                              ("E", ()), ("P", ()), ("PG", ()), ("n", ()))}
    for b in range(a.diag_nref):
        k = jax.random.PRNGKey(20_000 + b); j = b % nblk
        e, ge = _energy_fn(params, k); P_, PG_, gs_, gl_, _ = fnx(params, k, beta_fixed)
        for n, v in (("gE", ge), ("gs", gs_), ("gl", gl_), ("E", e), ("P", P_), ("PG", PG_), ("n", 1.0)):
            acc[n][j] += np.asarray(v, np.float64)
        if (b + 1) % 32 == 0:
            print(f"{tag}diag: reference batch {b + 1}/{a.diag_nref} ({time.time() - t_diag:.0f} s)", flush=True)
    out.update({f"ref_{n}_blk": v for n, v in acc.items()})
    out["ab_logw"] = np.stack([np.asarray(_ab_fn(params, jax.random.PRNGKey(40_000 + b)), np.float32) for b in range(a.diag_ab)])
    out["ab_comp"] = np.arange(a.K) % 3                                      # stratum of partner k (charge_comps: 3 components)
    if exact is not None:                                                    # N <= 10: exact T grad log P_G and grad E
        from src_renyi.mps_ancilla.training import compute_rho
        _Jx = [jnp.asarray(j) for j in _J]; _Hd = jnp.asarray(Hd, jnp.float32); _S = jnp.asarray(all_s, jnp.float32)

        def _logPG(p):
            r = compute_rho(model, p, _S, 64)
            return jnp.log(jnp.mean(jnp.stack([jnp.real(jnp.sum(r * r[j][:, j].T)) for j in _Jx])))

        def _Ex(p):
            r = compute_rho(model, p, _S, 64)
            return jnp.real(jnp.sum(_Hd.T * r))
        lPG, gl_ = jax.value_and_grad(_logPG)(params); Ex, ge_ = jax.value_and_grad(_Ex)(params)
        out.update(exact_S2G=-float(lPG), exact_E=float(Ex), exact_TglogPG=T * np.asarray(_flat(gl_)), exact_gE=np.asarray(_flat(ge_)))
        print(f"{tag}diag: exact S2_G {-float(lPG):.5f} E {float(Ex):.5f}", flush=True)
    np.savez(a.grad_diag, **out)
    print(f"{tag}diag: saved {a.grad_diag} ({time.time() - t_diag:.0f} s)", flush=True)
    sys.exit(0)
g_finite = jax.jit(lambda g: jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)])))
n_skip = n_bad = 0
t0 = t_last = time.time()
for it in range(1, a.steps + 1):
    key, k = jax.random.split(key)
    if a.beta_ema:
        E, S2r, S2, g, b_est = grads(params, k, den, jnp.float32(beta_cur))
    else:
        E, S2r, S2, g = grads(params, k, den)
    if a.nan_guard and not (np.isfinite(float(E)) and np.isfinite(float(S2)) and bool(g_finite(g))):
        n_skip += 1; n_bad += 1
        print(f"{tag}paso {it}: no finito (E={float(E):.4g}, S2={float(S2):.4g}), se salta ({n_skip} en total)", flush=True)
        if n_bad >= 50:
            print(f"{tag}50 pasos seguidos no finitos: se para en el paso {it}", flush=True); break
        continue
    n_bad = 0
    if a.clip_rel:
        gn = float(g_norm(g))
        if n_cr >= a.clip_rel_warm and gn > a.clip_rel * cr_acc / cr_w:
            g = g_scale(g, a.clip_rel * cr_acc / cr_w / gn); n_clipped += 1
        else:
            cr_acc = a.clip_rel_ema * cr_acc + (1 - a.clip_rel_ema) * gn; cr_w = a.clip_rel_ema * cr_w + (1 - a.clip_rel_ema); n_cr += 1
    if a.beta_ema and np.isfinite(float(b_est)):
        b_acc = a.beta_ema * b_acc + (1 - a.beta_ema) * float(b_est); b_w = a.beta_ema * b_w + (1 - a.beta_ema); beta_cur = b_acc / b_w
    den = a.tsym_ema * den + (1 - a.tsym_ema) * float(np.exp(-float(S2)))
    params, opt, ema = update(params, opt, ema, g)
    S2, S2r = float(S2) + SHIFT[0], float(S2r) + SHIFT[0]
    F = float(E) - T * float(S2); hist.append((float(E), float(S2), F, float(S2r)))
    if a.log_shift and abs(np.log(den)) > a.shift_tol:
        SHIFT[0] -= float(np.log(den)); den = 1.0; jax.clear_caches()
        print(f"{tag}paso {it}: desplazamiento recentrado, L = {SHIFT[0]:.5f}", flush=True)
    if it % a.log_every == 0 or it == 1:
        msg = f"{tag}{it:6d} {(time.time() - t_last) / (a.log_every if it > 1 else 1):.3f}s/paso | MC E={float(E):.4f} S2={float(S2r):.4f} S2_G={float(S2):.4f} F_G={F:.4f}"
        if ref:
            msg += f" dF/N={(F - ref['F']) / N:+.5f}"
        if a.clip_rel:
            msg += f" | |g|={gn:.3g} mean={cr_acc / max(cr_w, 1e-30):.3g} recortados={n_clipped}"
        if a.beta_ema:
            msg += f" | beta={beta_cur:.4f}"
        if exact and it % (5 * a.log_every) == 0:
            Fx, Ex, Sx = exact(params); msg += f" | exacto F={Fx:.5f} dF/N={(Fx - ref['F']) / N:+.6f}"
        print(msg, flush=True); t_last = time.time()
    if a.ckpt_every and it % a.ckpt_every == 0:
        os.makedirs(a.out_dir, exist_ok=True)
        save_params(os.path.join(a.out_dir, f"{a.label}_step{it}_params.msgpack"), params)
        save_params(os.path.join(a.out_dir, f"{a.label}_step{it}_params_ema.msgpack"),
                    jax.tree_util.tree_map(lambda e, p0: (e - a.ema ** it * p0) / (1 - a.ema ** it), ema, params0))
    if a.max_hours and time.time() - t0 > 3600 * a.max_hours:
        print(f"{tag}max_hours en el paso {it}", flush=True); break

ema_hat = jax.tree_util.tree_map(lambda e, p0: (e - a.ema ** it * p0) / (1 - a.ema ** it), ema, params0)
res = dict(args=vars(a), n_params=count_params(params), steps_done=it, time_s=time.time() - t0, ref=ref, n_skip=n_skip,
           n_clipped_rel=n_clipped, beta_final=beta_cur if a.beta_ema else None)
for name, p in (("last", params), ("ema", ema_hat)):
    r = evaluate(p, a.seed + 999); res[name] = r
    msg = f"{tag}FINAL {name}: E={r['E']:.5f}±{r['E_err']:.5f} S2={r['S2']:.5f}±{r['S2_err']:.5f} F={r['F']:.5f}"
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
