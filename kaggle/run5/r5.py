# RUN 5: supplementary checks (no new features, algorithm unchanged). One GPU notebook per backbone, in the account holding its features.
#  A1 LP-G with a 300-epoch cosine schedule on the 20k subset (vs Run 4).  A2 LP-G on full COCO (72,081 images), U4[LP], S[LP].
#  B  lambda / eps grids extended with 1e-8, 1e-9, 1e-10 (non-continual, full COCO).  All CIs: weighted paired bootstrap of Run 4 (on GPU).
import os, sys, json, glob, time
src = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/f2_merge.py").read(); exec(src[:src.index("# ============ 5. run")])   # parts, patch sets, meta, NB4 code path
T0R5 = time.time(); RES.update({"run": 5, "A1": {}, "A2": {}, "B": {}}); RES["predictions"] = {}
def save5(): json.dump(RES, open(f"{WORK}/results_run5_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save5
EPA = 300 if not DRYRUN else 20; EVERY = 10 if not DRYRUN else 5; LRS = [3e-4, 1e-3, 3e-3]; WDS = [0.0, 1e-4]; BS_ = 256
# ---------- linear probe (as Run 4: per-dimension standardisation, BCE, AdamW, batch 256, cosine per step, seed 0) ----------
def train(Xa, Ya, lr, wd, epochs, Xev=None, Yev=None, stop=None):
    torch.manual_seed(0); mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; stop = stop or epochs
    Xs = torch.tensor((Xa - mu) / sd, device=dv); Yt = torch.tensor(Ya, dtype=torch.float32, device=dv); n = len(Xs); lin = torch.nn.Linear(Xs.shape[1], Ya.shape[1]).to(dv)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n + BS_ - 1) // BS_))
    g = torch.Generator().manual_seed(0); lossf = torch.nn.BCEWithLogitsLoss(); curve = {}
    Xe = torch.tensor((Xev - mu) / sd, device=dv) if Xev is not None else None
    for ep in range(1, stop + 1):
        perm = torch.randperm(n, generator=g).to(dv)
        for a in range(0, n, BS_):
            i = perm[a:a + BS_]; opt.zero_grad(); lossf(lin(Xs[i]), Yt[i]).backward(); opt.step(); sch.step()
        if Xe is not None and ep % EVERY == 0:
            with torch.no_grad(): curve[ep] = mAP(lin(Xe).cpu().numpy(), Yev)
    f = lambda X: lin(torch.tensor((X - mu) / sd, device=dv)).detach().cpu().numpy().astype(np.float64)
    return f, curve
def select_and_refit(Xfit, Yfit, Xhold, Yhold, Xall, Yall, tag, extend=True):
    grid, curves = {}, {}
    for lr in LRS:
        for wd in WDS:
            t = time.time(); _, cv = train(Xfit, Yfit, lr, wd, EPA, Xhold, Yhold.astype(np.uint8)); curves[f"{lr}|{wd}|{EPA}"] = cv
            for ep, m in cv.items(): grid[(lr, wd, EPA, ep)] = m
            be = max(cv, key=cv.get); print(f"[{tag}] lr={lr} wd={wd} ({EPA} ep): best epoch {be} hold mAP {cv[be]:.2f} ({time.time() - t:.0f}s)", flush=True)
    best = max(grid, key=grid.get); info = {"best_300": {"lr": best[0], "wd": best[1], "schedule": best[2], "epoch": best[3], "hold_mAP": grid[best]}}
    if extend and best[3] == EPA:   # chosen epoch at the edge: same config with a 600-epoch schedule; keep the better on the holdout
        _, cv = train(Xfit, Yfit, best[0], best[1], 2 * EPA, Xhold, Yhold.astype(np.uint8)); curves[f"{best[0]}|{best[1]}|{2 * EPA}"] = cv
        b6 = max(cv, key=cv.get); info["best_600"] = {"lr": best[0], "wd": best[1], "schedule": 2 * EPA, "epoch": b6, "hold_mAP": cv[b6]}
        print(f"[{tag}] edge -> 600-epoch schedule: best epoch {b6} hold mAP {cv[b6]:.2f}", flush=True)
        if cv[b6] > grid[best]: best = (best[0], best[1], 2 * EPA, b6)
    info["used"] = {"lr": best[0], "wd": best[1], "schedule": best[2], "epoch": best[3]}; print(f"[{tag}] used", info["used"], flush=True)
    fh, _ = train(Xfit, Yfit, best[0], best[1], best[2], stop=best[3])                 # model that did not see the holdout (z, b, alpha)
    fa, _ = train(Xall, Yall, best[0], best[1], best[2], stop=best[3])                  # retrained on all learning images, stopped at the chosen epoch
    return fh, fa, info, curves
# ---------- weighted paired bootstrap (Run 4), vectorised over classes on the GPU ----------
def boot(scores, E, pairs, n=1000, seed=0):
    Mk = masks(E, list(range(C))); Y = torch.tensor(E["Y"], device=dv); N = len(Y); out = {p: {g: np.zeros(n) for g in GR} for p in pairs}
    ORD = {m: torch.argsort(-torch.tensor(s, dtype=torch.float32, device=dv), dim=0, stable=True) for m, s in scores.items()}
    YO = {m: torch.gather(Y, 0, o).double() for m, o in ORD.items()}; VO = {(m, g): torch.gather(torch.tensor(Mk[g], device=dv), 0, o).double() for m, o in ORD.items() for g in GR}
    def ap(w, m, g):
        ww = w[ORD[m]] * VO[(m, g)]; wy = ww * YO[m]; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
        for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
        npos = wy.sum(0); tot = ww.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == tot)] = float("nan"); return a
    one = torch.ones(N, dtype=torch.float64, device=dv); chk = []
    for g in GR:   # unit weights must reproduce evaluate()
        for m in list(scores)[:2]: chk.append(abs(float(torch.nanmean(ap(one, m, g))) * 100 - evaluate(scores[m], E)[g][0]))
    RES["checks"][f"boot_identity_{len(Y)}"] = max(chk); assert max(chk) < 1e-3, chk
    gen = np.random.RandomState(seed)
    for b in range(n):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64, device=dv)
        for g in GR:
            cache = {}
            for a_, b_ in pairs:
                for m in (a_, b_):
                    if m not in cache: cache[m] = float(torch.nanmean(ap(w, m, g))) * 100
                out[(a_, b_)][g][b] = cache[a_] - cache[b_]
    return {f"{a} - {b}": {g: [float(np.percentile(out[(a, b)][g], 2.5)), float(np.percentile(out[(a, b)][g], 97.5))] for g in GR} for a, b in pairs}
def table(scores, E): return {m: {g: evaluate(s, E)[g][0] for g in GR} for m, s in scores.items()}
# ================= A1: 20k subset, 300-epoch schedule =================
with guard("A1"):
    t = time.time(); FD = os.path.dirname(sorted(x for x in glob.glob(f"{INPUT}/**/feats_{BACKBONE}/meta.npz", recursive=True) if "extract" in x)[0])
    M = np.load(f"{FD}/meta.npz"); Ys = M["train_labels"].astype(np.float32); Ns = len(Ys); Xs_ = np.concatenate([np.load(f"{FD}/train_cls.npy"), np.load(f"{FD}/train_meanpatch.npy")], 1).astype(np.float32)
    UD = os.path.dirname(sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/val_lscore.npy", recursive=True))[0]); MU = np.load(f"{UD}/meta.npz")
    Xu = np.concatenate([np.load(f"{UD}/val_cls.npy"), np.load(f"{UD}/val_meanpatch.npy")], 1).astype(np.float32); Yu = MU["val_labels"].astype(bool)
    p = np.random.RandomState(1000).permutation(Ns); nh = int(round(0.2 * Ns)); HO, FI = np.sort(p[:nh]), np.sort(p[nh:])
    _, fa, info, curves = select_and_refit(Xs_[FI], Ys[FI], Xs_[HO], Ys[HO], Xs_, Ys, "A1", extend=False)
    EU = {"Y": Yu, "A": MU["val_maxarea"], "big": MU["val_largest_cls"].astype(int)}
    RES["A1"] = {"selected": info, "hold_curves": curves, "unused_val_mAP": {g: v[0] for g, v in evaluate(fa(Xu), EU).items()}, "seconds": round(time.time() - t, 1)}
    print("A1 LP-G (300-epoch schedule) on the unused val:", RES["A1"]["unused_val_mAP"])
# ================= B: extended grids (non-continual, full COCO) =================
RP_DIMS = []   # only (1) = CLS ridge and G are reported; the RanPAC variants are not part of this check
with guard("B"):
    t = time.time(); BOUT = {}
    for tag, grid in [("old", [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]), ("new", [1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])]:
        R_LAM = grid; R_EPS = grid; MOD, SEL, ZS = run_noncl("one|hold", "one|nonhold", f"B-{tag}")
        BOUT[tag] = {"MOD": MOD, "SEL": SEL, "ZS": ZS, "HS": dict(LAST_HS), "H": LAST_H, "scores": {s: noncl_scores(MOD, SEL, ZS, s) for s in ["testc", "val_unused"]}}
        sel = {"(1)": SEL["1_cls"]["r_lam"], "G": SEL["2_cls+meanpatch"]["r_lam"], "L_eps": SEL["4"]["r_eps"], "L_k": SEL["4"]["k"], "U4_b": SEL["U4_b"], "S_alpha": SEL["S_alpha"]}
        edge = {k: (v == min(grid)) for k, v in sel.items() if k in ["(1)", "G", "L_eps"]}
        RES["B"][tag] = {"selected": sel, "at_lower_edge": edge, "testc": table({m: BOUT[tag]["scores"]["testc"][m] for m in ["(1)", "(2)", "(4)", "S", "U4"]}, EV["testc"])}
        print(f"B {tag}: selected {sel}, at lower edge {edge}", flush=True)
    F6 = sorted(glob.glob(f"{INPUT}/**/full_{BACKBONE}_final.csv", recursive=True))
    if F6:   # the old grid here must reproduce the full run
        ref = pd.read_csv(F6[0]); ref = ref[(ref.set == "testc") & ref.method.isin(["nonCL|(1)", "nonCL|(2)", "nonCL|(4)", "nonCL|S", "nonCL|U4"])]
        RES["checks"]["B_old_reproduces_full_run_max_abs"] = float(max(abs(RES["B"]["old"]["testc"][r.method.split("|")[1]][r.group] - r.mAP) for r in ref.itertuples()))
        print("B old grid vs full run (test-C, max |diff| mAP):", RES["checks"]["B_old_reproduces_full_run_max_abs"])
    d = {tag: {g: RES["B"][tag]["testc"]["U4"][g] - RES["B"][tag]["testc"]["(2)"][g] for g in GR} for tag in BOUT}
    RES["B"]["U4_minus_G"] = d; RES["B"]["U4_minus_S"] = {tag: {g: RES["B"][tag]["testc"]["U4"][g] - RES["B"][tag]["testc"]["S"][g] for g in GR} for tag in BOUT}
    ch = abs(d["new"]["all"] - d["old"]["all"]); RES["predictions"]["B"] = {"change_all": ch, "pass": ch < 0.2}; RES["B"]["seconds"] = round(time.time() - t, 1)
    print(f"PREDICTION B: U4 - G (all) changes {ch:.3f} between grids (< 0.2) -> {'ĐÚNG' if ch < 0.2 else 'SAI'}")
assert "B" not in FAILED, "stop"
# ================= A2: full COCO =================
with guard("A2"):
    t = time.time(); O = BOUT["old"]; H = O["H"]; Fi = np.where(BLK["one|nonhold"])[0]; Xtr = FEAT["train"].astype(np.float32); Yl = Ytr.astype(np.float32)
    fh, fa, info, curves = select_and_refit(Xtr[Fi], Yl[Fi], Xtr[H], Yl[H], Xtr, Yl, "A2", extend=True)
    hz = fh(Xtr[H]); zP = (hz.mean(0), hz.std(0) + 1e-8); zLh = (O["HS"]["4"] - O["ZS"]["4"][0]) / O["ZS"]["4"][1]; zPh = (hz - zP[0]) / zP[1]; Yh = Ytr[H].astype(np.uint8)
    gb = {b: mAP(np.maximum(zPh, zLh + b), Yh) for b in B_GRID}; bLP = max(gb, key=gb.get); ga = {a: mAP(zPh + a * zLh, Yh) for a in A_GRID}; aLP = max(ga, key=ga.get)
    RES["A2"] = {"selected": info, "hold_curves": curves, "U4[LP]_b": bLP, "S[LP]_alpha": aLP, "U4_b": O["SEL"]["U4_b"], "S_alpha": O["SEL"]["S_alpha"]}
    SAVE = {}; RES["A2"]["tables"] = {}; RES["A2"]["ci"] = {}
    for s in ["testc", "val_unused"]:
        sc = O["scores"][s]; lp = fa(VF[s].astype(np.float32)); zG = (sc["(2)"] - O["ZS"]["2_cls+meanpatch"][0]) / O["ZS"]["2_cls+meanpatch"][1]
        zL = (sc["(4)"] - O["ZS"]["4"][0]) / O["ZS"]["4"][1]; zl = (lp - zP[0]) / zP[1]
        S_ = {"G": sc["(2)"], "LP-G": lp, "L": sc["(4)"], "S": sc["S"], "U4": sc["U4"], "S[LP]": zl + aLP * zL, "U4[LP]": np.maximum(zl, zL + bLP)}
        SAVE[f"{s}_LP_G"] = lp.astype(np.float32); SAVE[f"{s}_z_LP"] = zl.astype(np.float16)
        RES["A2"]["tables"][s] = table(S_, EV[s])
        RES["A2"]["ci"][s] = boot(S_, EV[s], [("LP-G", "G"), ("U4", "LP-G"), ("U4[LP]", "LP-G"), ("S[LP]", "LP-G"), ("U4[LP]", "S[LP]")], n=1000 if not DRYRUN else 20)
        for m, v in RES["A2"]["tables"][s].items(): print(f"[A2 {s}] {m:8s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    np.savez_compressed(f"{WORK}/run5_{BACKBONE}_lpg_scores.npz", testc_ids=TC, val_unused_ids=L["val_unused_ids"], **SAVE)
    Tt = RES["A2"]["tables"]["testc"]; P = {"F1": ("U4[LP]", "area_medium", 3.0), "F2": ("U4[LP]", "all", 1.0), "F3": ("U4", "all", 0.7), "F4": ("U4[LP]", "area_large", -2.0)}
    for k, (m, g, th) in P.items():
        dd = Tt[m][g] - Tt["LP-G"][g]; RES["predictions"][k] = {"diff": dd, "thr": th, "pass": dd >= th}; print(f"{k}: {m} - LP-G, {g}: {dd:+.2f} (>= {th:+.1f}) -> {'ĐÚNG' if dd >= th else 'SAI'}")
    RES["A2"]["U4[LP]_minus_S[LP]_testc"] = {g: Tt["U4[LP]"][g] - Tt["S[LP]"][g] for g in GR}; RES["A2"]["seconds"] = round(time.time() - t, 1)
RES["seconds_run5"] = round(time.time() - T0R5, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save5(); print("status", RES["status"], RES["seconds_run5"], "s")
