"""RUN 17 combination (CPU): AP trained online at 72k (selected lr / epoch on the holdout) with the RUN 16 rebuilt 72k scores (L fit-only, L refit, LP-G).
Main: z(AP) + alpha z(L fit-only) (z statistics and alpha on the holdout); auxiliary: z(AP) + alpha z(L refit) with the alpha and z statistics of the main one.
S[LP] = z(LP-G) + alpha z(L) as RUN 9 (holdout of the fit-only models, test-C of the refit models). test-C: 5 area groups and 4 class-count groups;
weighted paired bootstrap (1000, RandomState(0)) for main - AP, L fit-only - AP, AP - LP-G, main - S[LP].
usage: python r17_combine.py <lists npz> <instances_train2014.json> <run16 72k npz> <out json> <ap npz>... (the AP npz of every lr; selection on the holdout)"""
import sys, os, json, numpy as np, torch
LF, ANN, R16, OUT = sys.argv[1:5]; APS = sys.argv[5:]; torch.set_num_threads(int(os.environ.get("NT", os.cpu_count()))); NB = int(os.environ.get("NB", 1000))
L = dict(np.load(LF)); C = 80; Ylab = np.unpackbits(L["train_labels_packed"], axis=1)[:, :C].astype(bool); row = {int(i): r for r, i in enumerate(L["train_ids"])}; lab = lambda ids: Ylab[[row[int(i)] for i in ids]]
A_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
def mapf(S, Y):
    s = torch.as_tensor(S, dtype=torch.float32); y = torch.as_tensor(Y); o = torch.argsort(-s, dim=0, stable=True); yo = torch.gather(y, 0, o).double()
    npos = yo.sum(0); prec = yo.cumsum(0) / torch.arange(1, len(yo) + 1, dtype=torch.float64)[:, None]; ap = (prec * yo).sum(0) / npos.clamp(min=1); ok = (npos > 0) & (npos < len(yo)); return float(ap[ok].mean() * 100)
z16 = np.load(R16); HID = z16["hold_ids"]; TC = z16["testc_ids"]; Yh = lab(HID); YT = lab(TC)
# ---- AP: (lr, epoch) with the best holdout mAP over every given lr ----
cand = {}
for f in APS:
    z = np.load(f); assert (z["hold_ids"] == HID).all(), f; lr = os.path.basename(f).split("_lr")[1][:-4]
    for k in z.files:
        if k.startswith("hold_") and k[5:].isdigit(): cand[(lr, int(k[5:]))] = (mapf(z[k], Yh), f)
best = max(cand, key=lambda k: cand[k][0]); zb = np.load(cand[best][1]); assert int(zb["testc_epoch"]) == best[1] and (zb["testc_ids"] == TC).all(), "test-C logits are not those of the selected epoch"
HA, TA = zb[f"hold_{best[1]}"].astype(np.float64), zb["testc"].astype(np.float64); lrs = sorted({k[0] for k in cand}, key=float); eps_ = sorted({k[1] for k in cand})
SEL = {"lr": best[0], "epoch": best[1], "hold_mAP": cand[best][0], "lr_grid": lrs, "lr_at_grid_edge": best[0] in (lrs[0], lrs[-1]), "epoch_at_edge": best[1] in (eps_[0], eps_[-1]),
       "curves": {lr: {e: cand[(lr, e)][0] for e in eps_ if (lr, e) in cand} for lr in lrs}}
HLf, HP = z16["hold_L"].astype(np.float64), z16["hold_LP-G"].astype(np.float64); TLf, TLr, TP = (z16[k].astype(np.float64) for k in ("testc_L_fitonly", "testc_L", "testc_LP-G"))
zs = lambda h: (h.mean(0), h.std(0) + 1e-8); zz = lambda a, s: (a - s[0]) / s[1]; sA, sL, sP = zs(HA), zs(HLf), zs(HP)
g = {x: mapf(zz(HA, sA) + x * zz(HLf, sL), Yh) for x in A_GRID}; aM = max(g, key=g.get); g2 = {x: mapf(zz(HP, sP) + x * zz(HLf, sL), Yh) for x in A_GRID}; aS = max(g2, key=g2.get)
SEL.update({"alpha_main": aM, "alpha_main_at_edge": aM in (A_GRID[0], A_GRID[-1]), "alpha_S[LP]": aS, "hold_mAP_main": g[aM], "hold_mAP_S[LP]": g2[aS]})
T = {"LP-G": TP, "L fit-only": TLf, "L refit": TLr, "AP": TA, "S[LP]": zz(TP, sP) + aS * zz(TLr, sL), "main: z(AP)+a z(L fit-only)": zz(TA, sA) + aM * zz(TLf, sL), "aux: z(AP)+a z(L refit)": zz(TA, sA) + aM * zz(TLr, sL)}
# ---- groups: 5 area groups (largest non-crowd instance per class) and 4 class-count groups ----
J = json.load(open(ANN)); cats = sorted(J["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: i for i, c_ in enumerate(cats)}; rr = {int(i): r for r, i in enumerate(TC)}
A = np.zeros((len(TC), C), np.float32); big = np.full(len(TC), -1); bestA = np.full(len(TC), -1.0)
for a in J["annotations"]:
    r = rr.get(a["image_id"])
    if r is None or a["iscrowd"]: continue
    c_ = cid[a["category_id"]]; A[r, c_] = max(A[r, c_], a["area"])
    if a["area"] > bestA[r]: bestA[r] = a["area"]; big[r] = c_
del J; neg = ~YT; nT = YT.sum(1)
GRP = {"area_small": neg | (YT & (A < 32 ** 2)), "area_medium": neg | (YT & (A >= 32 ** 2) & (A < 96 ** 2)), "area_large": neg | (YT & (A >= 96 ** 2)), "not_largest": neg | (YT & (big[:, None] != np.arange(C)[None])),
       "all": np.ones_like(YT), "1": neg | (YT & (nT == 1)[:, None]), "2": neg | (YT & (nT == 2)[:, None]), "3-4": neg | (YT & ((nT >= 3) & (nT <= 4))[:, None]), "5+": neg | (YT & (nT >= 5)[:, None])}
Yt = torch.tensor(YT); N = len(YT)
def prep(S):
    o = torch.argsort(-torch.tensor(S, dtype=torch.float32), dim=0, stable=True); return o, torch.gather(Yt, 0, o).double(), {g_: torch.gather(torch.tensor(M), 0, o).double() for g_, M in GRP.items()}
def apw(w, P, g_):
    o, yo, vo = P; ww = w[o] * vo[g_]; wy = ww * yo; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
    for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
    npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return float(torch.nanmean(a)) * 100
P_ = {m: prep(s) for m, s in T.items()}; one = torch.ones(N, dtype=torch.float64); TAB = {m: {g_: apw(one, P_[m], g_) for g_ in GRP} for m in T}
for m, v in TAB.items(): print(f"{m:30s} " + " ".join(f"{g_}:{v[g_]:6.2f}" for g_ in GRP), flush=True)
MN = "main: z(AP)+a z(L fit-only)"; pairs = [(MN, "AP"), ("L fit-only", "AP"), ("AP", "LP-G"), (MN, "S[LP]")]; need = sorted({m for p in pairs for m in p})
bs = {p: {g_: np.zeros(NB) for g_ in GRP} for p in pairs}; gen = np.random.RandomState(0)
for b in range(NB):
    w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64); cc = {(m, g_): apw(w, P_[m], g_) for m in need for g_ in GRP}
    for a_, b_ in pairs:
        for g_ in GRP: bs[(a_, b_)][g_][b] = cc[(a_, g_)] - cc[(b_, g_)]
    if b % 100 == 0: print("boot", b, flush=True)
CI = {f"{a} - {b}": {g_: [float(np.percentile(bs[(a, b)][g_], 2.5)), float(np.percentile(bs[(a, b)][g_], 97.5))] for g_ in GRP} for a, b in pairs}
d = lambda a, b, g_="all": TAB[a][g_] - TAB[b][g_]
PR = {"H1": {"diff": d("AP", "LP-G"), "pass": bool(d("AP", "LP-G") >= 3.0)}, "H2": {"diff": d(MN, "AP"), "ci_low": CI[f"{MN} - AP"]["all"][0], "pass": bool(d(MN, "AP") >= 0.5 and CI[f"{MN} - AP"]["all"][0] > 0)},
      "H3": {"diff": d("L fit-only", "AP"), "pass": bool(-3.0 <= d("L fit-only", "AP") <= -1.0)}, "H4": {"diff": d(MN, "S[LP]"), "pass": bool(d(MN, "S[LP]") >= 0.5)}, "H5": {"diff": d(MN, "AP", "5+"), "pass": bool(d(MN, "AP", "5+") >= 1.0)}}
json.dump({"selected": SEL, "testc": TAB, "ci": CI, "predictions": PR, "n": {"hold": int(len(HID)), "testc": int(N)}, "inputs": {"ap": APS, "run16": R16}}, open(OUT, "w"), indent=1)
print("selected", SEL["lr"], SEL["epoch"], "predictions", PR, flush=True)
