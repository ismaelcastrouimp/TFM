"""
src_renyi/mps_ancilla/tsym_fast.py
==================================
Paso de entrenamiento de F_G (gap_mc_tsym_v2: J1-J2/XXZ, --pest u1c --psym 1 --sz_label 1, --tsym, --eform vmc) en
versión de referencia y en versión rápida, con el MISMO estimador.

  build(cfg)            -> dict con model, terms, purity, mix, dXb, sampler, nG ... (igual que gap_mc_tsym_v2)
  make_grads_v2(B, ...) -> grads(p, key, den) idéntico al de gap_mc_tsym_v2 (referencia)
  make_grads_fast(B, ..., one_pass, fuse)  -> mismo valor y gradiente:
    one_pass: la pérdida VMC es lineal en Ebar y la de la pureza lo es en la base Pf:
        ∇Σ_c l_c(Ebar) = Σ_c ∇l_c(0) − Ebar Σ_c ∇b_c,     b_c = Σ_s 2Re[bra·Gd]/M   (solo s, sin vecinas)
        ∇Σ_c cβ_c L_c(Pf) = Σ_c cβ_c ∇L_c(0) − Pf (2T/den) Σ_c cβ_c ∇Σ_s lps/Mc  (solo el ARViT de s)
      así que Ebar y P salen de la misma pasada que el gradiente (en v2 se recorre el lote dos veces).
    fuse: la pureza (purity_lowvar u1, sym) y dXb (trans_sym_safe) comparten apply(s), apply(t), log_norm(s,t) y
      log<Φ_s|Φ_t> (= conj de log<Φ_t|Φ_s>) en vez de calcularlos dos veces.
Las fórmulas de purity_lowvar.make_u1_lowvar_purity(shell=False, cv_t=False, sym=True) y de
trans_sym_safe.make_tsym_dX_beta_safe se copian aquí tal cual (fuse); cualquier cambio en ellas debe repetirse.
"""
import numpy as np
import jax
import jax.numpy as jnp

sg = jax.lax.stop_gradient
tmap = jax.tree_util.tree_map


def build(cfg):
    """cfg: objeto con los atributos de los argumentos de gap_mc_tsym_v2 (model, N, J2, chi, arch, d, heads, blocks,
    K, kappas, cmu, ckap, M, Mp, tsym, dtype, ...).  Solo el camino del barrido: --pest u1c --psym 1 --sz_label 1
    --eform vmc.  Llamar con x64 activado (como v2); el paso a 32 bits lo hace to_c64()."""
    a = cfg
    assert a.pest == "u1c" and a.psym and a.sz_label and a.eform == "vmc", "solo el camino del barrido (u1c, psym, sz_label, vmc)"
    jax.config.update("jax_enable_x64", True)
    if a.dtype == "c64":
        from .safe_logs import enable_safe_logs
        enable_safe_logs()
    from . import vmc_energy, purity_lowvar
    from .models_alt import build_alt_model
    from .generic_eloc import build_hamiltonian
    from .sz_label import SzLabelModel
    from .purity_charge import make_charge_mix_partners, charge_comps
    from .training import make_sampler
    from .trans_sym import group_elements, representatives
    if a.dtype == "c64":
        from .trans_sym_safe import make_tsym_dX_beta_safe as make_dX
    else:
        from .trans_sym import make_tsym_dX_beta as make_dX
    N, chi = a.N, a.chi
    H = build_hamiltonian(a.model, N, J=getattr(a, "J", None), J2=a.J2, Delta=getattr(a, "Delta", 1.0))
    model = SzLabelModel(build_alt_model(N, chi, a.arch, a.d, a.heads, a.blocks), N)
    terms = vmc_energy.make_energy_terms_vmc(model, chi, H)          # safe si c64 (enable_safe_logs lo sustituye)
    purity = purity_lowvar.make_u1_lowvar_purity(model, N, chi, a.T, a.kappas, a.K, shell=False, cv_t=False, sym=True)
    mix = make_charge_mix_partners(model, N, charge_comps(a.ckap), a.cmu, a.K)
    sampler = make_sampler(model, N, a.M)
    els = group_elements(N, a.tsym); reps = representatives(els); nG = len(els)
    dXb = make_dX(model, chi, reps, nG)
    return dict(H=H, model=model, terms=terms, purity=purity, mix=mix, sampler=sampler, reps=reps, nG=nG, dXb=dXb,
                N=N, chi=chi, T=a.T, M=a.M, Mp=a.Mp, K=a.K, kappas=a.kappas, dtype=a.dtype)


def to_c64(params):
    """Como v2: x64 se apaga DESPUÉS de construir; params a float32."""
    jax.config.update("jax_enable_x64", False)
    return tmap(lambda x: jnp.asarray(np.asarray(x), jnp.float32), params)


# ─────────────────────────── referencia (copia de gap_mc_tsym_v2.grads) ───────────────────────────

def make_grads_v2(B, e_chunk, p_chunks):
    terms, purity, mix, sampler, dXb = B["terms"], B["purity"], B["mix"], B["sampler"], B["dXb"]
    N, M, Mp, K, T, nG = B["N"], B["M"], B["Mp"], B["K"], B["T"], B["nG"]
    ec = max(1, min(e_chunk, M)); assert M % ec == 0
    nc = p_chunks; mc = Mp // nc; assert nc > 1 and Mp % nc == 0

    def grads(p, key, den):
        k1, k2 = jax.random.split(key)
        s = sampler(p, k1)
        sc = s.reshape(-1, ec, N)
        Ebar = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, M)[1], sc))
        gE = jax.lax.map(lambda c: jax.grad(lambda q: terms(q, c, Ebar, M)[0])(p), sc)
        gE = tmap(lambda x: jnp.sum(x, 0), gE)
        sp_ = s[:Mp]
        t, lq = mix(p, sp_, k2)
        sc_ = sp_.reshape(nc, mc, N); tc_ = t.reshape(nc, mc * K, N); lc_ = lq.reshape(nc, mc * K)
        P = jnp.mean(jax.lax.map(lambda c: purity(p, c[0], c[1], c[2], K)[1][0], (sc_, tc_, lc_)))
        Pf = sg(P)
        kc = jax.random.split(jax.random.fold_in(k2, 7), nc)

        def lossG(q, c):
            LX, VX, beta = dXb(q, c[0], c[1], c[2], K, c[3])
            cb = 1.0 / nG + beta * (nG - 1) / nG
            return cb * purity(q, c[0], c[1], c[2], K, den, Pf)[0] + T * LX / den, (VX, cb)
        gs, (dV, cbs) = jax.lax.map(lambda c: jax.grad(lossG, has_aux=True)(p, c), (sc_, tc_, lc_, kc))
        gP = tmap(lambda x: jnp.mean(x, 0), gs)
        PG = jnp.mean(cbs) * Pf + jnp.mean(dV)
        return Ebar, -jnp.log(P), -jnp.log(PG), tmap(jnp.add, gE, gP)
    return grads


# ─────────────────────────── versión rápida ───────────────────────────

def make_fused_pairs(B, lab=False):
    """lossF(q, s, t, lq, keys, den) -> por grupo (G,): (T L0/den [pureza con base 0], T LX/den, (P_hat, VX, beta, Σ lps/Mg))
    con L0 = Σ w logf/(MK) + 2 Σ Zs lps/M  (purity_lowvar u1 sym, shell=False: todas las parejas "lejanas")
    y LX, VX, beta como trans_sym_safe.make_tsym_dX_beta_safe.  Comparte apply(s), apply(t), normas y log<Φ_t|Φ_s>."""
    from .safe_logs import log_ov, log_norm, LOGF_MIN
    model, chi, reps, nG, K = B["model"], B["chi"], B["reps"], B["nG"], B["K"]
    assert B["dtype"] == "c64", "fuse: solo el camino c64 (log_ov)"
    if lab:                                   # sin recorrer los sitios de la etiqueta de Sz (label_fast)
        from .label_fast import apply_nolabel, log_ov_lab, log_norm_lab
        app = lambda q, x: apply_nolabel(model, q, x)
        lov = lambda A, Bm: log_ov_lab(A[0], A[1], Bm[0], Bm[1], chi)
        lnr = lambda A: log_norm_lab(A[0], chi)
    else:
        app = lambda q, x: (lambda o: (o[0], o[1], None))(model.apply({"params": q}, x))
        lov = lambda A, Bm: log_ov(A[0], Bm[0], chi)
        lnr = lambda A: log_norm(A[0], chi)
    L = [(pm, sg_, m) for pm, sg_, m in reps for _ in range(m)]
    PERM = jnp.asarray(np.stack([pm for pm, _, _ in L])); SGN = jnp.asarray(np.array([s_ for _, s_, _ in L]))
    RID = jnp.asarray(np.array([ri for ri, (_, _, m) in enumerate(reps) for _ in range(m)]))
    MULT = np.array([m for _, _, m in reps], float)
    nL = len(L); nR = len(reps)
    rep = lambda x: jnp.repeat(x, K, axis=0)

    def lossF(q, s, t, lq, keys, den, beta_fixed=None):
        """keys: (G, 2): el trozo se reparte en G grupos consecutivos de Mc/G muestras (y sus parejas); el desplazamiento
        del elemento del grupo, los recuentos n_g, β y cβ se calculan POR GRUPO, como en v2 por trozo de pureza."""
        G = keys.shape[0]
        Mc = s.shape[0]; Pn = t.shape[0]; Pg = Pn // G; Mg = Mc // G
        # índices del elemento del grupo (como trans_sym_safe.make_tsym_dX_one_safe, en cada grupo)
        off = jax.vmap(lambda k: jax.random.randint(k, (), 0, nL))(keys)                  # (G,)
        li = ((jnp.arange(Pg)[None, :] + off[:, None]) % nL).reshape(-1)
        perm = PERM[li]; sgn = SGN[li][:, None]; rid = RID[li]
        ridg = rid.reshape(G, Pg)
        counts = jax.vmap(lambda r: jnp.zeros(nR).at[r].add(1.0))(ridg)                  # (G, nR)
        wk = (jnp.asarray(MULT)[ridg] / (nG * jnp.take_along_axis(counts, ridg, 1))).reshape(-1)
        # piezas comunes
        lA_s, M_s, q_s = app(q, s); lA_t, M_t, q_t = app(q, t)
        ln_s = lnr((M_s, q_s)); ln_t = lnr((M_t, q_t))
        lo_ts = lov((M_t, q_t), (tmap(rep, M_s), None if q_s is None else rep(q_s)))   # log Σ Φ_t Φ_s*
        # pureza (purity_lowvar.make_u1_lowvar_purity, shell=False, cv_t=False, sym=True; make_pair_logs_safe)
        lps = 2.0 * jnp.real(lA_s); lpt = 2.0 * jnp.real(lA_t)
        logf = jnp.maximum(2.0 * jnp.real(lo_ts) - ln_t - rep(ln_s), LOGF_MIN)
        w = jnp.exp(sg(lpt + logf - lq))
        Zs = w.reshape(Mc, K).mean(1)
        L0g = (jnp.sum((w * logf).reshape(G, Pg), 1) / (Mg * K) + 2.0 * jnp.sum((sg(Zs) * lps).reshape(G, Mg), 1) / Mg)  # (G,)
        P_hat = Zs.reshape(G, Mg).mean(1)                                                 # (G,)
        # dX (trans_sym_safe.make_tsym_dX_one_safe, form="parts", + make_tsym_dX_beta_safe)
        lG_st = jnp.conj(lo_ts) - 0.5 * (rep(ln_s) + ln_t)                        # log G(s,t) = log Σ Φ_s Φ_t* − ...
        lw = sg(lpt - lq)
        S = rep(s); lA_sr = rep(lA_s)
        gs = sgn * jnp.take_along_axis(S, perm, axis=1); gt = sgn * jnp.take_along_axis(t, perm, axis=1)
        lA_gs, M_gs, q_gs = app(q, gs); lA_gt, M_gt, q_gt = app(q, gt)
        lG_g = lov((M_gt, q_gt), (M_gs, q_gs)) - 0.5 * (lnr((M_gt, q_gt)) + lnr((M_gs, q_gs)))
        wx = sg(jnp.exp(lw + 2.0 * jnp.real(lG_st)))
        h = sg(jnp.exp(lw + (lA_gt - lA_t) + jnp.conj(lA_gs - lA_sr) + lG_st + lG_g))
        logF = lA_sr + jnp.conj(lA_t) + lG_st + lA_gt + jnp.conj(lA_gs) + lG_g
        logP = 2.0 * jnp.real(lA_sr) + 2.0 * jnp.real(lA_t) + 2.0 * jnp.real(lG_st)
        hterm = jnp.real(h * logF); hval = jnp.real(h); wlogP = wx * logP
        hv = hval.reshape(G, Pg); wv = wx.reshape(G, Pg)
        beta = sg(jnp.mean((hv - hv.mean(1, keepdims=True)) * (wv - wv.mean(1, keepdims=True)), 1)
                  / jnp.maximum(jnp.var(wv, 1), jnp.finfo(wv.dtype).tiny))                                # (G,)
        beta_est = beta
        if beta_fixed is not None:            # a beta independent of the batch (unbiased control variate)
            beta = jnp.full_like(beta, beta_fixed)
        LXg = jnp.sum(sg(wk).reshape(G, Pg) * (hterm.reshape(G, Pg) - beta[:, None] * wlogP.reshape(G, Pg)), 1)
        VX = sg(jnp.sum(wk.reshape(G, Pg) * (hv - beta[:, None] * wv), 1))
        lpsg = jnp.sum(lps.reshape(G, Mg), 1) / Mg
        return B["T"] * L0g / den, B["T"] * LXg / den, (sg(P_hat), VX, beta, lpsg, beta_est)
    return lossF


def make_grads_fast(B, e_chunk, p_chunks, one_pass=True, fuse=True, terms_fn=None, lab=False, unroll=1, remat=True,
                    p_groups=None, real_anc=False, fused_contract=False):
    """Mismo valor y gradiente que make_grads_v2 (hasta el redondeo).
    one_pass: energía y pureza en una sola pasada (lineales en Ebar y en Pf).  fuse: pureza + dXb con piezas comunes.
    terms_fn: sustituto de B['terms'] con la misma firma (p. ej. con las conexiones compactadas).
    p_groups: nº de grupos de la pureza para β, n_g y el desplazamiento del elemento del grupo (= nº de trozos de pureza
      de v2); por defecto = p_chunks.  Con p_groups = 64 y p_chunks = 8, mismo estimador que v2 con p_chunks = 64.
    real_anc: contracciones de la ancilla en aritmética real (label_fast.REAL; los tensores de AltModel son reales).
      Se lee al trazar: construir y trazar (jit) sin construir otro paso con otro valor entre medias.
    fused_contract (con real_anc): contracciones con el kernel de Pallas (fused_contract.py), mismo valor y gradiente."""
    if lab:
        assert fuse and B["dtype"] == "c64", "lab: con fuse y c64"
        from . import label_fast
        label_fast.set_unroll(unroll, remat)
        label_fast.set_real(real_anc, fused_contract)
        terms_fn = terms_fn or make_energy_terms_lab(B)
    else:
        assert unroll == 1 and remat and not real_anc, "unroll/remat/real_anc: solo con lab (label_fast)"
    terms = terms_fn or B["terms"]
    purity, mix, sampler, dXb, model = B["purity"], B["mix"], B["sampler"], B["dXb"], B["model"]
    N, M, Mp, K, T, nG = B["N"], B["M"], B["Mp"], B["K"], B["T"], B["nG"]
    ec = max(1, min(e_chunk, M)); assert M % ec == 0
    nc = p_chunks; mc = Mp // nc; assert Mp % nc == 0
    ng = p_groups or nc; assert ng % nc == 0 and Mp % ng == 0
    gpc = ng // nc                                         # grupos por trozo
    assert fuse or gpc == 1, "p_groups != p_chunks: solo con fuse"
    lossF = make_fused_pairs(B, lab) if fuse else None
    b_only = _make_b_only(B, lab)

    def lps_sum(q, c):                                    # Σ_s 2Re lA(s) / Mc  (solo s)
        lA, _ = model.apply({"params": q}, c)
        return jnp.sum(2.0 * jnp.real(lA)) / c.shape[0]

    def energy(p, s):
        sc = s.reshape(-1, ec, N)
        if one_pass:
            def one(c):
                (_, Ec), gA = jax.value_and_grad(lambda q: terms(q, c, 0.0, M), has_aux=True)(p)
                gB = jax.grad(b_only)(p, c)
                return Ec, gA, gB
            Ecs, gA, gB = jax.lax.map(one, sc)
            Ebar = jnp.sum(Ecs)
            return Ebar, tmap(lambda x, y: jnp.sum(x, 0) - Ebar * jnp.sum(y, 0), gA, gB)
        Ebar = jnp.sum(jax.lax.map(lambda c: terms(p, c, 0.0, M)[1], sc))
        gE = jax.lax.map(lambda c: jax.grad(lambda q: terms(q, c, Ebar, M)[0])(p), sc)
        return Ebar, tmap(lambda x: jnp.sum(x, 0), gE)

    def chunk_loss(q, c, den, base, beta_fixed=None):
        """(pérdida del trozo con base dada, (P_hat, VX, cβ))"""
        if fuse:                                           # media sobre los grupos del trozo (= trozos de v2)
            L0, LX, aux = lossF(q, c[0], c[1], c[2], c[3], den, beta_fixed)
            cb = 1.0 / nG + aux[2] * (nG - 1) / nG                                        # (G,)
            Lb = L0 - base * (2.0 * T / den) * aux[3] if base is not None else L0
            return jnp.mean(sg(cb) * Lb + LX), (aux[0], aux[1], cb, aux[4])
        assert beta_fixed is None, "beta_fixed: fuse only"
        LX, VX, beta = dXb(q, c[0], c[1], c[2], K, c[3])
        cb = 1.0 / nG + beta * (nG - 1) / nG
        Lp, (Ph, _, _, _) = purity(q, c[0], c[1], c[2], K, den, 0.0 if base is None else base)
        return cb * Lp + T * LX / den, (Ph, VX, cb, beta)

    def pairs(p, sp_, t, lq, kc, den, beta_fixed=None, with_beta=False):
        """beta_fixed: one beta for every group (instead of the per-group estimate); with_beta: also return the mean of
        the per-group estimates (to feed a running average of beta)."""
        cs = (sp_.reshape(nc, mc, N), t.reshape(nc, mc * K, N), lq.reshape(nc, mc * K), kc)
        if one_pass:
            def one(c):
                g, (Ph, VX, cb, be) = jax.grad(lambda q: chunk_loss(q, c, den, None, beta_fixed), has_aux=True)(p)
                if fuse:                                   # Σ_grupos sg(cβ_g) Σ lps_g / Mg  (media sobre grupos)
                    gl = jax.grad(lambda q: jnp.mean(sg(cb) * jnp.sum(
                        2.0 * jnp.real(model.apply({"params": q}, c[0])[0]).reshape(gpc, -1), 1) / (mc // gpc)))(p)
                else:
                    gl = tmap(lambda x: cb * x, jax.grad(lps_sum)(p, c[0]))
                return g, gl, Ph, VX, cb, be
            gs, gl, Ps, dV, cbs, bes = jax.lax.map(one, cs)
            P = jnp.mean(Ps); Pf = sg(P)
            # base Pf: + 2 Σ sg(Zs − Pf) lps / Mg  →  − Pf · (2T/den) · cβ_g · ∇(Σ lps / Mg), media sobre grupos
            gP = tmap(lambda x, y: jnp.mean(x, 0) - Pf * (2.0 * T / den) * jnp.mean(y, 0), gs, gl)
        else:
            P = jnp.mean(jax.lax.map(lambda c: purity(p, c[0], c[1], c[2], K)[1][0], cs[:3]))
            Pf = sg(P)
            gs, (_, dV, cbs, bes) = jax.lax.map(lambda c: jax.grad(lambda q: chunk_loss(q, c, den, Pf, beta_fixed), has_aux=True)(p), cs)
            gP = tmap(lambda x: jnp.mean(x, 0), gs)
        PG = jnp.mean(cbs) * Pf + jnp.mean(dV)
        return (P, PG, gP, jnp.mean(bes)) if with_beta else (P, PG, gP)

    def grads(p, key, den, beta_fixed=None):
        """beta_fixed (traced scalar) -> also returns the mean per-group beta estimate of the batch (5 outputs)."""
        k1, k2 = jax.random.split(key)
        s = sampler(p, k1)
        Ebar, gE = energy(p, s)
        sp_ = s[:Mp]
        t, lq = mix(p, sp_, k2)
        kc = jax.random.split(jax.random.fold_in(k2, 7), ng)          # una clave por grupo (= por trozo de v2)
        kc = kc.reshape(nc, gpc, 2) if fuse else kc
        if beta_fixed is None:
            P, PG, gP = pairs(p, sp_, t, lq, kc, den)
            return Ebar, -jnp.log(P), -jnp.log(PG), tmap(jnp.add, gE, gP)
        P, PG, gP, bm = pairs(p, sp_, t, lq, kc, den, beta_fixed, with_beta=True)
        return Ebar, -jnp.log(P), -jnp.log(PG), tmap(jnp.add, gE, gP), bm

    def pairs_parts(p, sp_, t, lq, kc, den, beta_fixed=None):
        """Diagnostics (one_pass, fuse): the pieces of pairs() kept apart, so that the baseline can be chosen afterwards,
        gP = gs - base (2T/den) gl.  beta_fixed: one beta for every group instead of the per-group estimate.
        Returns (P, PG, gs, gl, cbeta per group (nc, gpc))."""
        assert one_pass and fuse, "pairs_parts: one_pass and fuse only"
        cs = (sp_.reshape(nc, mc, N), t.reshape(nc, mc * K, N), lq.reshape(nc, mc * K), kc)

        def one(c):
            g, (Ph, VX, cb, _) = jax.grad(lambda q: chunk_loss(q, c, den, None, beta_fixed), has_aux=True)(p)
            gl = jax.grad(lambda q: jnp.mean(sg(cb) * jnp.sum(
                2.0 * jnp.real(model.apply({"params": q}, c[0])[0]).reshape(gpc, -1), 1) / (mc // gpc)))(p)
            return g, gl, Ph, VX, cb
        gs, gl, Ps, dV, cbs = jax.lax.map(one, cs)
        P = jnp.mean(Ps)
        PG = jnp.mean(cbs) * P + jnp.mean(dV)
        mean0 = lambda g: tmap(lambda x: jnp.mean(x, 0), g)  # noqa: E731
        return P, PG, mean0(gs), mean0(gl), cbs
    grads.energy = energy; grads.pairs = pairs; grads.pairs_parts = pairs_parts
    return grads


def make_energy_terms_lab(B):
    """safe_logs.make_energy_terms_vmc_safe sin recorrer los sitios de la etiqueta (label_fast); mismas fórmulas."""
    from .generic_eloc import _sign_map
    from .label_fast import apply_nolabel, log_ov_lab, log_norm_lab
    model, chi, H = B["model"], B["chi"], B["H"]
    conv = _sign_map(H)
    Hj = H.to_jax_operator()
    Hj.get_conn_padded(jnp.ones((1, H.hilbert.size)))

    def vmc_local(params, s, Ebar):
        s = sg(s)
        Bn, N = s.shape
        sp, mels = Hj.get_conn_padded(conv(s))
        C = sp.shape[1]
        sp = sp.reshape(Bn * C, N).astype(s.dtype)
        lA, Mt, q = apply_nolabel(model, params, s)
        lAp, Mp, qp = apply_nolabel(model, params, sp)
        Mp = sg(Mp); lAp = sg(lAp)
        ln2 = log_norm_lab(Mt, chi)
        ln2p = sg(log_norm_lab(Mp, chi))
        Mrep = jnp.repeat(Mt, C, axis=0)
        logG = log_ov_lab(Mp, qp, Mrep, jnp.repeat(q, C), chi) - 0.5 * (jnp.repeat(ln2, C) + ln2p)
        m = mels.reshape(-1)
        term = jnp.exp(lAp - sg(jnp.repeat(lA, C)) + logG)
        HPsi = jnp.sum(jnp.where(m != 0, m * term, 0.0).reshape(Bn, C), axis=1)
        Gd = jnp.exp(log_ov_lab(sg(Mt), q, Mt, q, chi) - 0.5 * (ln2 + sg(ln2)))
        bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
        l = 2.0 * jnp.real(bra * (HPsi - Ebar * Gd))
        return l, sg(jnp.real(HPsi))

    def terms(params, s, Ebar, Mtot):
        l, ReE = vmc_local(params, s, Ebar)
        return jnp.sum(l) / Mtot, jnp.sum(ReE) / Mtot
    return terms


def _make_b_only(B, lab=False):
    """b(q, c) = Σ_s 2Re[bra · Gd] / M: el coeficiente de −Ebar en la pérdida VMC (vmc_energy / safe_logs), sin vecinas."""
    model, chi, M = B["model"], B["chi"], B["M"]
    if lab:
        from .label_fast import apply_nolabel, log_ov_lab, log_norm_lab

        def b(q, c):
            lA, Mt, qq = apply_nolabel(model, q, c)
            ln2 = log_norm_lab(Mt, chi)
            Gd = jnp.exp(log_ov_lab(sg(Mt), qq, Mt, qq, chi) - 0.5 * (ln2 + sg(ln2)))
            bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
            return jnp.sum(2.0 * jnp.real(bra * Gd)) / M
    elif B["dtype"] == "c64":
        from .safe_logs import log_ov, log_norm

        def b(q, c):
            lA, Mt = model.apply({"params": q}, c)
            ln2 = log_norm(Mt, chi)
            Gd = jnp.exp(log_ov(tmap(sg, Mt), Mt, chi) - 0.5 * (ln2 + sg(ln2)))
            bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
            return jnp.sum(2.0 * jnp.real(bra * Gd)) / M
    else:
        from .models import mps_overlap_aligned

        def b(q, c):
            lA, Mt = model.apply({"params": q}, c)
            n2 = jnp.real(mps_overlap_aligned(Mt, Mt, chi))
            Gd = mps_overlap_aligned(tmap(sg, Mt), Mt, chi) / jnp.sqrt(n2 * sg(n2))
            bra = jnp.exp(jnp.conj(lA) - sg(jnp.conj(lA)))
            return jnp.sum(2.0 * jnp.real(bra * Gd)) / M
    return b


def make_pair_logw(B, lab=True):
    """Diagnostics: log w(s, t_k) = log p(t_k) + log f(s, t_k) - log q(t_k | s) of the purity estimator (as in
    make_fused_pairs: P_hat = mean_s mean_k w), shape (Mc * K,)."""
    from .safe_logs import log_ov, log_norm, LOGF_MIN
    model, chi, K = B["model"], B["chi"], B["K"]
    if lab:
        from .label_fast import apply_nolabel, log_ov_lab, log_norm_lab
        app = lambda q, x: apply_nolabel(model, q, x)  # noqa: E731
        lov = lambda A, Bm: log_ov_lab(A[0], A[1], Bm[0], Bm[1], chi)  # noqa: E731
        lnr = lambda A: log_norm_lab(A[0], chi)  # noqa: E731
    else:
        app = lambda q, x: (lambda o: (o[0], o[1], None))(model.apply({"params": q}, x))  # noqa: E731
        lov = lambda A, Bm: log_ov(A[0], Bm[0], chi)  # noqa: E731
        lnr = lambda A: log_norm(A[0], chi)  # noqa: E731
    rep = lambda x: jnp.repeat(x, K, axis=0)  # noqa: E731

    def logw(q, s, t, lq):
        lA_s, M_s, q_s = app(q, s); lA_t, M_t, q_t = app(q, t)
        lo_ts = lov((M_t, q_t), (tmap(rep, M_s), None if q_s is None else rep(q_s)))
        logf = jnp.maximum(2.0 * jnp.real(lo_ts) - lnr((M_t, q_t)) - rep(lnr((M_s, q_s))), LOGF_MIN)
        return 2.0 * jnp.real(lA_t) + logf - lq
    return logw
