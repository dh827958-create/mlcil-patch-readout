# RUN 4: linear-probe baseline on the stored frozen features (no new features, no change to the algorithm). CPU notebook.
# Data: 20k subset features [CLS, mean patch] (NB1/extract), NB4 seed 0 split (20% holdout: RandomState(1000)), NB4 frozen heads,
# unused val (30,137) features and L scores of NB7. LP-G: 1536 -> 80, LP-CLS: 768 -> 80, BCE per class, AdamW, batch 256, 100 epochs,
# cosine schedule (per step, no warm-up), seed 0, per-dimension standardisation. Grid lr x wd; config and epoch (every 5) chosen on
# the holdout mAP, then retrained on all 20k with the same 100-epoch schedule stopped at the chosen epoch.
import os, sys, json, glob, time, traceback, numpy as np, torch, pandas as pd
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"; WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); os.chdir(WORK); sys.path.insert(0, WORK)
from lib_nb2 import mAP
torch.set_num_threads(os.cpu_count() or 4); T0 = time.time()
RES = {"backbone": BACKBONE, "commit": COMMIT, "dryrun": DRYRUN, "checks": {}, "timings": {}, "failed": [], "notes": [], "predictions": {}}; FAILED = RES["failed"]
def save_res(): json.dump(RES, open(f"{WORK}/results_lp_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save_res(); return et is not None and et is not KeyboardInterrupt
def one(pat, hint=""):
    c = sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True)); c = [x for x in c if hint in x] or c; assert c, pat; return c[0]
LRS = [1e-4, 3e-4, 1e-3, 3e-3] if not DRYRUN else [1e-3, 3e-3]; WDS = [0.0, 1e-4, 1e-2] if not DRYRUN else [0.0, 1e-2]; EPOCHS = 100 if not DRYRUN else 10; BS = 256
B_GRID = [round(x, 2) for x in np.arange(-5, 5.001, 0.25)]; GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
with guard("inputs"):
    FD = os.path.dirname(one(f"feats_{BACKBONE}/meta.npz", FEATS_HINT)); M = np.load(f"{FD}/meta.npz"); Ytr = M["train_labels"].astype(np.float32); N, C = Ytr.shape
    Xtr = np.concatenate([np.load(f"{FD}/train_cls.npy"), np.load(f"{FD}/train_meanpatch.npy")], 1).astype(np.float32); D1 = Xtr.shape[1] // 2
    UD = os.path.dirname(one(f"feats_{BACKBONE}/val_lscore.npy")); MU = np.load(f"{UD}/meta.npz"); Yu = MU["val_labels"].astype(bool)
    Xu = np.concatenate([np.load(f"{UD}/val_cls.npy"), np.load(f"{UD}/val_meanpatch.npy")], 1).astype(np.float32)
    KJ = one(f"cl_frozen_{BACKBONE}/final_state.json"); KEYS = json.load(open(KJ))["keys"]; Lu = np.asarray(np.load(f"{UD}/val_lscore.npy", mmap_mode="r")[KEYS.index("A|0")], np.float64)
    FJ = one(f"frozen_{BACKBONE}/frozen.json"); FR = json.load(open(FJ)); f4 = np.load(f"{os.path.dirname(FJ)}/frozen_seed0.npz"); GH, LH = FR["G"], FR["L"]
    p = np.random.RandomState(1000).permutation(N); nh = int(round(0.2 * N)); HOLD, FIT = np.sort(p[:nh]), np.sort(p[nh:])
    RES["data"] = {"N_train": N, "N_hold": int(nh), "N_unused_val": int(len(Yu)), "features": FD, "unused": UD}; print(RES["data"])
# ---------- NB4 seed-0 heads on the unused val (as NB7) ----------
with guard("nb4_heads"):
    G1 = (Xu[:, :D1] - f4["1_cls|mx"]) @ f4["1_cls|W"] + f4["1_cls|my"]; G2 = (Xu - f4[f"{GH}|mx"]) @ f4[f"{GH}|W"] + f4[f"{GH}|my"]
    zG = (G2 - f4[f"{GH}|zmu"]) / f4[f"{GH}|zsd"]; zL = (Lu - f4[f"{LH}|zmu"]) / f4[f"{LH}|zsd"]; U4 = np.maximum(zG, zL + float(f4["U4_b"]))
    N7 = sorted(glob.glob(f"{INPUT}/**/nb7_{BACKBONE}_unused_val_per_seed.csv", recursive=True))
    if N7:
        r = pd.read_csv(N7[0]); r = r[(r.seed == 0) & (r.group == "all") & (r.protocol == r.protocol.iloc[0])]
        RES["checks"]["reproduce_NB7"] = {m: [mAP(s, Yu), float(r[r.method == m]["mAP"].iloc[0])] for m, s in [("NB4 (1) CLS ridge", G1), ("NB4 (2) G", G2), ("NB4 (4) L", Lu), ("NB4 U4", U4)]}
        print("NB4 heads reproduce NB7 (here, NB7):", RES["checks"]["reproduce_NB7"]); assert all(abs(a - b) < 0.01 for a, b in RES["checks"]["reproduce_NB7"].values())
# ---------- NB4 L head fitted on the 80% (needed for b of U4[LP] on the holdout) ----------
with guard("L_fit_holdout"):
    Pm = np.load(f"{FD}/train_patch_pca.npy", mmap_mode="r"); _, NP, Dp = Pm.shape; d = int(f4[f"{LH}|d"]); kL = int(f4[f"{LH}|k"]); epsL = float(FR["params"]["0"]["L_eps"])
    G = torch.zeros(Dp, Dp, dtype=torch.float64); ps = torch.zeros(N, Dp, dtype=torch.float64); Gh = torch.zeros(Dp, Dp, dtype=torch.float64); ish = np.zeros(N, bool); ish[HOLD] = True
    for a in range(0, N, 256):   # as NB4: chunk Gram in fp32, accumulated in fp64; per-image patch sums
        x = torch.from_numpy(np.ascontiguousarray(Pm[a:a + 256])).float(); ps[a:a + len(x)] = x.sum(1).double(); G += (x.reshape(-1, Dp).T @ x.reshape(-1, Dp)).double()
        xh = x[torch.from_numpy(ish[a:a + 256])]
        if len(xh): Gh += (xh.reshape(-1, Dp).T @ xh.reshape(-1, Dp)).double()
    def readout(Gm, psr, Yr, n_img, r):
        nP = n_img * NP; mu = psr.sum(0) / nP; S = Gm / nP - torch.outer(mu, mu); S, mu, psr = S[:d, :d], mu[:d], psr[:, :d]
        Yd = torch.tensor(Yr, dtype=torch.float64); nc = Yd.sum(0); muc = (Yd.T @ psr) / (NP * nc.clamp(min=1))[:, None]
        return torch.linalg.solve(S + r * torch.trace(S) / d * torch.eye(d, dtype=S.dtype), (muc - mu).T).float()
    WLf = readout(G - Gh, ps[torch.from_numpy(FIT)], Ytr[FIT], len(FIT), epsL); hl = []
    for a in range(0, nh, 256):
        x = torch.from_numpy(np.ascontiguousarray(Pm[HOLD[a:a + 256]])).float(); hl.append(((x[:, :, :d] @ WLf).topk(kL, dim=1).values.mean(1) + torch.tensor(f4[f"{LH}|b"])).numpy())
    hL = np.concatenate(hl).astype(np.float64); zmu, zsd = hL.mean(0), hL.std(0) + 1e-8
    RES["checks"]["L_holdout_z_vs_NB4"] = {"mu_max_abs": float(np.abs(zmu - f4[f"{LH}|zmu"]).max()), "sd_max_rel": float(np.abs(zsd / f4[f"{LH}|zsd"] - 1).max())}
    print("L head refitted on 80%: holdout z statistics vs NB4 frozen:", RES["checks"]["L_holdout_z_vs_NB4"]); assert RES["checks"]["L_holdout_z_vs_NB4"]["sd_max_rel"] < 1e-3
    zLh = (hL - f4[f"{LH}|zmu"]) / f4[f"{LH}|zsd"]; del G, Gh, ps
# ---------- linear probes ----------
def train(Xa, Ya, lr, wd, Xev=None, Yev=None, stop=EPOCHS):
    torch.manual_seed(0); mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    Xs = torch.tensor((Xa - mu) / sd); Yt = torch.tensor(Ya); n = len(Xs); lin = torch.nn.Linear(Xs.shape[1], C)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd); steps = EPOCHS * ((n + BS - 1) // BS); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(0); curve = {}; lossf = torch.nn.BCEWithLogitsLoss()
    for ep in range(1, stop + 1):
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, BS):
            i = perm[a:a + BS]; opt.zero_grad(); loss = lossf(lin(Xs[i]), Yt[i]); loss.backward(); opt.step(); sch.step()
        if Xev is not None and ep % 5 == 0:
            with torch.no_grad(): curve[ep] = mAP(lin(torch.tensor((Xev - mu) / sd)).numpy(), Yev)
    f = lambda X: lin(torch.tensor((X - mu) / sd)).detach().numpy().astype(np.float64)
    return f, curve
LP = {}
for name, sl in [("LP-G", slice(None)), ("LP-CLS", slice(0, D1))]:
    with guard(f"select_{name}"):
        grid = {}
        for lr in LRS:
            for wd in WDS:
                t = time.time(); _, cv = train(Xtr[FIT][:, sl], Ytr[FIT], lr, wd, Xtr[HOLD][:, sl], Ytr[HOLD].astype(np.uint8))
                for ep, m in cv.items(): grid[(lr, wd, ep)] = m
                be = max(cv, key=cv.get); print(f"[{name}] lr={lr} wd={wd}: best epoch {be} hold mAP {cv[be]:.2f} ({time.time() - t:.0f}s)", flush=True)
        best = max(grid, key=grid.get); RES.setdefault("selected", {})[name] = {"lr": best[0], "wd": best[1], "epochs": best[2], "hold_mAP": grid[best]}
        RES.setdefault("grid", {})[name] = {f"{a}|{b}|{c}": v for (a, b, c), v in grid.items()}; print(f"[{name}] selected", RES["selected"][name])
    with guard(f"refit_{name}"):
        lr, wd, ep = best
        ffit, _ = train(Xtr[FIT][:, sl], Ytr[FIT], lr, wd, stop=ep); hz = ffit(Xtr[HOLD][:, sl])   # holdout scores of the model that did not see it (z, b)
        fall, _ = train(Xtr[:, sl], Ytr, lr, wd, stop=ep); LP[name] = {"hold": hz, "val": fall(Xu[:, sl])}
# ---------- U4[LP] ----------
with guard("u4_lp"):
    hz = LP["LP-G"]["hold"]; zs = (hz.mean(0), hz.std(0) + 1e-8); zLP_h = (hz - zs[0]) / zs[1]; Yh = Ytr[HOLD].astype(np.uint8)
    gb = {b: mAP(np.maximum(zLP_h, zLh + b), Yh) for b in B_GRID}; bLP = max(gb, key=gb.get); RES["selected"]["U4[LP]_b"] = bLP
    zLP = (LP["LP-G"]["val"] - zs[0]) / zs[1]; U4LP = np.maximum(zLP, zL + bLP); print("U4[LP]: b =", bLP, "hold mAP", gb[bLP])
    np.savez_compressed(f"{WORK}/lp_{BACKBONE}_unused_val_scores.npz", LP_G=LP["LP-G"]["val"].astype(np.float32), LP_CLS=LP["LP-CLS"]["val"].astype(np.float32),
                        z_LP=zLP.astype(np.float16), z_G=zG.astype(np.float16), z_L=zL.astype(np.float16), image_id=MU["val_image_id"])
# ---------- metrics on the unused val ----------
A = MU["val_maxarea"]; LG = MU["val_largest_cls"]; neg = ~Yu
VAL = {"area_small": neg | (Yu & (A < 32 ** 2)), "area_medium": neg | (Yu & (A >= 32 ** 2) & (A < 96 ** 2)), "area_large": neg | (Yu & (A >= 96 ** 2)),
       "not_largest": neg | (Yu & (LG[:, None] != np.arange(C)[None])), "all": np.ones_like(Yu)}
SC = {"(1) CLS ridge": G1, "LP-CLS": LP["LP-CLS"]["val"], "(2) G": G2, "LP-G": LP["LP-G"]["val"], "(4) L": Lu, "U4": U4, "U4[LP]": U4LP}
def ap_boot(s, w):
    """AP per class on a resample given by multiplicities w (exact: identical to AP on the resampled set with a stable sort)."""
    out = np.full(C, np.nan)
    for c in range(C):
        o = ORD[id(s)][:, c]; ww = w[o] * VM[c][o]; y = Yu[o, c]; wy = ww * y; npos = wy.sum()
        if npos == 0 or npos == ww.sum(): continue
        Bb = np.cumsum(ww) - ww; Ab = np.cumsum(wy) - wy; mw = int(wy.max()); acc = np.zeros(len(o))
        for j in range(1, mw + 1): acc += np.where(wy >= j, (Ab + j) / (Bb + j), 0.0)
        out[c] = acc.sum() / npos
    return out
with guard("metrics"):
    from lib_nb2 import ap_per_class
    rows = []
    for m, s in SC.items():
        for g in GR:
            ap = ap_per_class(s, Yu, VAL[g]); rows.append({"method": m, "group": g, "mAP": float(np.nanmean(ap) * 100), "n_classes": int((~np.isnan(ap)).sum())})
    T = pd.DataFrame(rows); T.to_csv(f"{WORK}/lp_{BACKBONE}_unused_val.csv", index=False); q = lambda m, g: float(T[(T.method == m) & (T.group == g)]["mAP"].iloc[0])
    for m in SC: print(f"   {m:16s} " + " ".join(f"{g}:{q(m, g):6.2f}" for g in GR))
with guard("bootstrap"):
    NB = 1000 if not DRYRUN else 20; rng = np.random.RandomState(0); need = ["(2) G", "LP-G", "U4", "U4[LP]"]
    ORD = {id(SC[m]): np.argsort(-SC[m], axis=0, kind="stable") for m in need}
    BT = {m: {g: np.zeros(NB) for g in GR} for m in need}
    errs = []
    for g in GR:   # check: with every multiplicity 1 the weighted AP equals the AP of NB4/NB7 (lib ap_per_class)
        VM = VAL[g].T.astype(np.float64); a1 = ap_boot(SC["U4"], np.ones(len(Yu))); a2 = ap_per_class(SC["U4"], Yu, VAL[g]); errs.append(float(np.nanmax(np.abs(a1 - a2))))
    RES["checks"]["bootstrap_ap_identity_max_err"] = max(errs); print("weighted AP with unit weights vs ap_per_class:", max(errs)); assert max(errs) < 1e-9
    for b in range(NB):
        w = np.bincount(rng.randint(0, len(Yu), len(Yu)), minlength=len(Yu)).astype(np.float64)
        for g in GR:
            VM = VAL[g].T.astype(np.float64)
            for m in need: BT[m][g][b] = np.nanmean(ap_boot(SC[m], w)) * 100
        if b % 100 == 0: print("bootstrap", b, f"({time.time() - T0:.0f}s)", flush=True)
    CI = []
    for a_, b_ in [("LP-G", "(2) G"), ("U4", "LP-G"), ("U4[LP]", "LP-G")]:
        for g in GR:
            dd = BT[a_][g] - BT[b_][g]; CI.append({"diff": f"{a_} - {b_}", "group": g, "point": q(a_, g) - q(b_, g), "lo": float(np.percentile(dd, 2.5)), "hi": float(np.percentile(dd, 97.5))})
    CI = pd.DataFrame(CI); CI.to_csv(f"{WORK}/lp_{BACKBONE}_bootstrap_ci.csv", index=False); print(CI.round(3).to_string())
with guard("predictions"):
    P = {"L1": ("U4", "area_medium", 3.0), "L2": ("U4", "all", 1.0), "L3": ("U4[LP]", "area_medium", 3.0), "L4": ("U4[LP]", "all", 1.0), "L5": ("U4[LP]", "area_large", -0.7)}
    for k, (m, g, th) in P.items():
        d_ = q(m, g) - q("LP-G", g); RES["predictions"][k] = {"diff": d_, "thr": th, "pass": d_ >= th}
        print(f"{k}: {m} - LP-G, {g}: {d_:+.2f} (>= {th:+.1f}) -> {'ĐÚNG' if d_ >= th else 'SAI'}")
RES["seconds_total"] = round(time.time() - T0, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"], RES["seconds_total"], "s")
