# RUN 6 (COCO): why does the linear probe beat the ridge? Global features only ([CLS, mean patch] of the full-COCO parts), no re-extraction.
#  P1 nested learning sets n in {5k, 10k, 20k, 40k, 72k} (seed 0): G (ridge, old lambda grid) and LP-G (lr {3e-4, 1e-3}, wd 0, cosine 300 ep, eval every 10).
#  P2 at n = 72k: LP-MSE, G-std, IRLS-k (k = 1, 2, 3, 5), G-w (w = 2, 5, 10, balanced). Selection on the fixed holdout; test-C (main) and unused val.
import os, sys, json, glob, time
src = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/f2_merge.py").read(); exec(src[:src.index("# ============ 5. run")])
T06 = time.time(); RES.update({"run": 6, "P1": {}, "P2": {}}); RES["predictions"] = {}
def save6(): json.dump(RES, open(f"{WORK}/results_run6_coco_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save6
EPA = 300 if not DRYRUN else 20; EVERY = 10 if not DRYRUN else 5; LRS = [3e-4, 1e-3]; BS_ = 256; NB = 1000 if not DRYRUN else 20
R_LAM_OLD = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
def train(Xa, Ya, lr, wd, epochs, Xev=None, Yev=None, stop=None, loss="bce"):
    torch.manual_seed(0); mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; stop = stop or epochs
    Xs = torch.tensor((Xa - mu) / sd, device=dv); Yt = torch.tensor(Ya, dtype=torch.float32, device=dv); n = len(Xs); lin = torch.nn.Linear(Xs.shape[1], Ya.shape[1]).to(dv)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n + BS_ - 1) // BS_))
    g = torch.Generator().manual_seed(0); lossf = torch.nn.BCEWithLogitsLoss() if loss == "bce" else torch.nn.MSELoss(); curve = {}
    Xe = torch.tensor((Xev - mu) / sd, device=dv) if Xev is not None else None
    for ep in range(1, stop + 1):
        perm = torch.randperm(n, generator=g).to(dv)
        for a in range(0, n, BS_):
            i = perm[a:a + BS_]; opt.zero_grad(); lossf(lin(Xs[i]), Yt[i]).backward(); opt.step(); sch.step()
        if Xe is not None and ep % EVERY == 0:
            with torch.no_grad(): curve[ep] = mAP(lin(Xe).cpu().numpy(), Yev)
    return (lambda X: lin(torch.tensor((X - mu) / sd, device=dv)).detach().cpu().numpy().astype(np.float64)), curve
def lp(Xf, Yf, Xh, Yh, Xa, Ya, tag, loss="bce"):
    grid, curves = {}, {}
    for lr in LRS:
        t = time.time(); _, cv = train(Xf, Yf, lr, 0.0, EPA, Xh, Yh.astype(np.uint8), loss=loss); curves[str(lr)] = cv
        for ep, m in cv.items(): grid[(lr, ep)] = m
        print(f"[{tag}] lr={lr}: best epoch {max(cv, key=cv.get)} hold {max(cv.values()):.2f} ({time.time() - t:.0f}s)", flush=True)
    b = max(grid, key=grid.get); fa, _ = train(Xa, Ya, b[0], 0.0, EPA, stop=b[1], loss=loss)
    return fa, {"lr": b[0], "wd": 0.0, "epoch": b[1], "hold_mAP": grid[b], "curves": curves}
def ridge_sel(Xf, Yf, Xh, Yh, Xa, Ya, grid=R_LAM_OLD):
    rr = Ridge(torch.tensor(Xf, device=dv), torch.tensor(Yf, dtype=torch.float32, device=dv)); g = {r: mAP(rr.predict(torch.tensor(Xh, device=dv), rr.W(r)).cpu().numpy(), Yh.astype(np.uint8)) for r in grid}
    rb = max(g, key=g.get); del rr; rf = Ridge(torch.tensor(Xa, device=dv), torch.tensor(Ya, dtype=torch.float32, device=dv)); W = rf.W(rb)
    return (lambda X: rf.predict(torch.tensor(X, device=dv), W).cpu().numpy().astype(np.float64)), {"r_lam": rb, "hold_mAP": g[rb]}
# weighted paired bootstrap (Run 4/5), GPU, classes vectorised
def boot(scores, E, pairs, n=NB, seed=0):
    Mk = masks(E, list(range(C))); Y = torch.tensor(E["Y"], device=dv); N = len(Y); out = {p: {g: np.zeros(n) for g in GR} for p in pairs}; need = sorted({m for p in pairs for m in p})
    ORD = {m: torch.argsort(-torch.tensor(scores[m], dtype=torch.float32, device=dv), dim=0, stable=True) for m in need}
    YO = {m: torch.gather(Y, 0, o).double() for m, o in ORD.items()}; VO = {(m, g): torch.gather(torch.tensor(Mk[g], device=dv), 0, o).double() for m, o in ORD.items() for g in GR}
    def ap(w, m, g):
        ww = w[ORD[m]] * VO[(m, g)]; wy = ww * YO[m]; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
        for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
        npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return a
    one = torch.ones(N, dtype=torch.float64, device=dv); chk = max(abs(float(torch.nanmean(ap(one, need[0], g))) * 100 - evaluate(scores[need[0]], E)[g][0]) for g in GR); assert chk < 1e-3, chk
    gen = np.random.RandomState(seed)
    for b in range(n):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64, device=dv)
        for g in GR:
            cache = {m: float(torch.nanmean(ap(w, m, g))) * 100 for m in need}
            for a_, b_ in pairs: out[(a_, b_)][g][b] = cache[a_] - cache[b_]
    return {f"{a} - {b}": {g: [float(np.percentile(out[(a, b)][g], 2.5)), float(np.percentile(out[(a, b)][g], 97.5))] for g in GR} for a, b in pairs}
tab = lambda s, E: {g: v[0] for g, v in evaluate(s, E).items()}
XT = FEAT["train"].astype(np.float32); YT_ = Ytr.astype(np.float32); HOLDM = BLK["one|hold"]; SETS = ["testc", "val_unused"]
XE = {s: VF[s].astype(np.float32) for s in SETS}
# ================= P1 =================
NS = [5000, 10000, 20000, 40000, len(TR)] if not DRYRUN else [40, 80, len(TR)]
PERM = np.random.RandomState(0).permutation(len(TR)); SC1 = {s: {} for s in SETS}
with guard("P1"):
    for n in NS:
        t = time.time(); sub = np.sort(PERM[:n]); h = sub[HOLDM[sub]]; f = sub[~HOLDM[sub]]
        gfn, gsel = ridge_sel(XT[f], YT_[f], XT[h], YT_[h], XT[sub], YT_[sub]); lfn, lsel = lp(XT[f], YT_[f], XT[h], YT_[h], XT[sub], YT_[sub], f"P1 n={n}")
        rec = {"n": n, "n_hold": int(len(h)), "G": gsel, "LP-G": {k: v for k, v in lsel.items() if k != "curves"}, "LP-G_curves": lsel["curves"]}
        for s in SETS:
            gs, ls = gfn(XE[s]), lfn(XE[s]); SC1[s][f"G@{n}"] = gs; SC1[s][f"LP-G@{n}"] = ls; rec[s] = {"G": tab(gs, EV[s]), "LP-G": tab(ls, EV[s])}
        rec["seconds"] = round(time.time() - t, 1); RES["P1"][str(n)] = rec
        print(f"P1 n={n}: test-C all G {rec['testc']['G']['all']:.2f} LP-G {rec['testc']['LP-G']['all']:.2f} ({rec['seconds']}s)", flush=True)
    for s in SETS: RES["P1"][f"ci_{s}"] = boot(SC1[s], EV[s], [(f"LP-G@{n}", f"G@{n}") for n in NS])
    d = [RES["P1"][str(n)]["testc"]["LP-G"]["all"] - RES["P1"][str(n)]["testc"]["G"]["all"] for n in NS]
    ok = all(d[i + 1] >= d[i] for i in range(len(d) - 1)) and all(x <= 1.0 for n, x in zip(NS, d) if n <= 20000) and d[-1] >= 1.5
    RES["predictions"]["Q1"] = {"diff_by_n": dict(zip(map(str, NS), d)), "pass": ok}; print("Q1", RES["predictions"]["Q1"], "->", "ĐÚNG" if ok else "SAI")
# ================= P2 (n = 72k, fixed holdout) =================
H = np.where(HOLDM)[0]; F = np.where(~HOLDM)[0]; SC2 = {s: {} for s in SETS}; RES["P2"]["selected"] = {}
def put(name, fn, sel):
    RES["P2"]["selected"][name] = sel
    for s in SETS: SC2[s][name] = fn(XE[s]) if callable(fn) else fn[s]
with guard("P2_G_LP"):
    fn, sel = ridge_sel(XT[F], YT_[F], XT[H], YT_[H], XT, YT_); put("G", fn, sel)
    put("LP-G", *[(lambda r: (r[0], {k: v for k, v in r[1].items() if k != "curves"}))(lp(XT[F], YT_[F], XT[H], YT_[H], XT, YT_, "P2 LP-G"))][0])
with guard("P2a_LP-MSE"):
    fa, sel = lp(XT[F], YT_[F], XT[H], YT_[H], XT, YT_, "P2 LP-MSE", loss="mse"); put("LP-MSE", fa, {k: v for k, v in sel.items() if k != "curves"})
with guard("P2b_G-std"):   # per-dimension standardisation (statistics of the set the model is fitted on), then the same ridge
    mf, sf = XT[F].mean(0), XT[F].std(0) + 1e-6; ma, sa = XT.mean(0), XT.std(0) + 1e-6
    rr = Ridge(torch.tensor((XT[F] - mf) / sf, device=dv), torch.tensor(YT_[F], device=dv)); Xh_ = torch.tensor((XT[H] - mf) / sf, device=dv)
    g = {r: mAP(rr.predict(Xh_, rr.W(r)).cpu().numpy(), YT_[H].astype(np.uint8)) for r in R_LAM_OLD}; rb = max(g, key=g.get); del rr
    rf = Ridge(torch.tensor((XT - ma) / sa, device=dv), torch.tensor(YT_, device=dv)); W = rf.W(rb)
    put("G-std", lambda X: rf.predict(torch.tensor((X - ma) / sa, device=dv), W).cpu().numpy().astype(np.float64), {"r_lam": rb, "hold_mAP": g[rb]})
with guard("P2c_IRLS"):   # per-class logistic regression, k Newton (IRLS) steps from w = 0, L2 lambda = r * n (standardised features, bias unpenalised)
    KS = [1, 2, 3, 5]
    def irls(Xa, Ya, r, ks, Xev=None):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; X = torch.tensor(np.c_[(Xa - mu) / sd, np.ones(len(Xa))], dtype=torch.float32, device=dv); n, d = X.shape
        lam = r * n; R = torch.ones(d, dtype=torch.float64, device=dv); R[-1] = 0; Wk = {k: torch.zeros(d, C, dtype=torch.float64, device=dv) for k in ks}
        Y = torch.tensor(Ya, dtype=torch.float32, device=dv)
        for c in range(C):
            w = torch.zeros(d, dtype=torch.float64, device=dv)
            for step in range(1, max(ks) + 1):
                p = torch.sigmoid(X @ w.float()); s = (p * (1 - p)).clamp(min=1e-6)
                Hm = (X * s[:, None]).T @ X; gr = X.T @ (p - Y[:, c]); Hm = Hm.double() + lam * torch.diag(R); gr = gr.double() + lam * R * w
                w = w - torch.linalg.solve(Hm, gr)
                if step in ks: Wk[step][:, c] = w
        fx = lambda Xn, k: (torch.tensor(np.c_[(Xn - mu) / sd, np.ones(len(Xn))], dtype=torch.float64, device=dv) @ Wk[k]).cpu().numpy()
        return fx
    hold = {}
    for r in R_LAM_OLD:
        t = time.time(); fx = irls(XT[F], YT_[F], r, KS)
        for k in KS: hold[(k, r)] = mAP(fx(XT[H], k), YT_[H].astype(np.uint8))
        print(f"[IRLS] r={r}: hold " + " ".join(f"k{k}:{hold[(k, r)]:.2f}" for k in KS) + f" ({time.time() - t:.0f}s)", flush=True)
    for k in KS:
        rb = max(R_LAM_OLD, key=lambda r: hold[(k, r)]); fx = irls(XT, YT_, rb, [k]); put(f"IRLS-{k}", lambda X, fx=fx, k=k: fx(X, k), {"r": rb, "lambda": f"{rb} * n", "hold_mAP": hold[(k, rb)]})
with guard("P2d_G-w"):   # weighted centred ridge, positives of class c weighted w; closed form per class, lambda = r * trace(centred weighted Gram) / d
    def gw_fit(Xa, Ya, wmode, rs):
        X = torch.tensor(Xa, dtype=torch.float64, device=dv); n, d = X.shape; S = X.T @ X; s = X.sum(0); out = {r: torch.zeros(d, C, dtype=torch.float64, device=dv) for r in rs}; MU = torch.zeros(C, d, dtype=torch.float64, device=dv); YB = torch.zeros(C, dtype=torch.float64, device=dv)
        for c in range(C):
            pos = torch.tensor(Ya[:, c] > 0, device=dv); npos = float(pos.sum()); Xp = X[pos]; Sp = Xp.T @ Xp; sp = Xp.sum(0)
            w = (n - npos) / max(npos, 1) if wmode == "bal" else float(wmode)
            Nw = n + (w - 1) * npos; mu = (s + (w - 1) * sp) / Nw; Gc = S + (w - 1) * Sp - Nw * torch.outer(mu, mu); yb = w * npos / Nw; rhs = w * sp - Nw * mu * yb
            ev, V = torch.linalg.eigh(Gc); B = V.T @ rhs; sc = float(torch.trace(Gc)) / d
            for r in rs: out[r][:, c] = V @ (B / (ev + r * sc))
            MU[c] = mu; YB[c] = yb
        return lambda Xn, r: (torch.tensor(Xn, dtype=torch.float64, device=dv) @ out[r] - (MU * out[r].T).sum(1)[None] + YB[None]).cpu().numpy()
    f1 = gw_fit(XT[F], YT_[F], 1, [RES["P2"]["selected"]["G"]["r_lam"]]); rG = RES["P2"]["selected"]["G"]["r_lam"]   # check: w = 1 is the ridge G
    rr = Ridge(torch.tensor(XT[F], device=dv), torch.tensor(YT_[F], device=dv)); g0 = rr.predict(torch.tensor(XT[H], device=dv), rr.W(rG)).cpu().numpy(); del rr
    RES["checks"]["G-w1_vs_G_holdout_max_abs"] = float(np.abs(f1(XT[H], rG) - g0).max()); print("G-w with w=1 vs ridge G (holdout scores, max abs):", RES["checks"]["G-w1_vs_G_holdout_max_abs"])
    for wm in [2, 5, 10, "bal"]:
        t = time.time(); fh = gw_fit(XT[F], YT_[F], wm, R_LAM_OLD); g = {r: mAP(fh(XT[H], r), YT_[H].astype(np.uint8)) for r in R_LAM_OLD}; rb = max(g, key=g.get)
        fa = gw_fit(XT, YT_, wm, [rb]); put(f"G-w{wm}", lambda X, fa=fa, rb=rb: fa(X, rb), {"w": wm, "r_lam": rb, "hold_mAP": g[rb]}); print(f"[G-w {wm}] r={rb} hold {g[rb]:.2f} ({time.time() - t:.0f}s)", flush=True)
with guard("P2_report"):
    for s in SETS:
        RES["P2"][s] = {m: tab(v, EV[s]) for m, v in SC2[s].items()}
        RES["P2"][f"ci_{s}"] = boot(SC2[s], EV[s], [(m, "G") for m in SC2[s] if m != "G"] + [("IRLS-5", "LP-G")])
        for m, v in RES["P2"][s].items(): print(f"[P2 {s}] {m:8s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    T = RES["P2"]["testc"]; q2 = T["LP-MSE"]["all"] - T["G"]["all"]; q3 = T["G-std"]["all"] - T["G"]["all"]; q4 = T["IRLS-5"]["all"] - T["LP-G"]["all"]
    RES["predictions"]["Q2"] = {"diff": q2, "pass": abs(q2) <= 0.3}; RES["predictions"]["Q3"] = {"diff": q3, "pass": abs(q3) <= 0.2}; RES["predictions"]["Q4"] = {"diff": q4, "pass": abs(q4) <= 0.3}
    for k in ["Q2", "Q3", "Q4"]: print(k, RES["predictions"][k], "->", "ĐÚNG" if RES["predictions"][k]["pass"] else "SAI")
RES["seconds_run6"] = round(time.time() - T06, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save6(); print("status", RES["status"], RES["seconds_run6"], "s")
