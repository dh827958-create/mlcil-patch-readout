# (2a) non-continual ablation on the OLD val (report only): PCA dim {64,128,256} x k {1,3,5,10} x b {0, chosen, per-class}
# x normalisation {z per class, z over all classes, none}. lambda, eps from NB4 (relative); split = NB4 split (seed s).
# The "chosen" b and the per-class b are chosen on the 20% holdout (never on val). For "none"/"z all classes" the b grid is
# scaled by the holdout SD of the L scores (so the grid has the same meaning as for z per class).
from lib_nb2 import Ridge, mAP, evaluate, make_groups, ap_per_class
ap_one = lambda s, y: ap_per_class(s[:, None], y[:, None])[0]
dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
Ytr = META["train_labels"].astype(np.float32); N = len(Ytr)
X = torch.tensor(np.concatenate([np.load(f"{FEATS}/train_cls.npy"), np.load(f"{FEATS}/train_meanpatch.npy")], 1), dtype=torch.float32, device=dv)
Xv = torch.tensor(np.concatenate([np.load(f"{FEATS}/val_cls.npy"), np.load(f"{FEATS}/val_meanpatch.npy")], 1), dtype=torch.float32, device=dv)
Pm = np.load(f"{FEATS}/train_patch_pca.npy", mmap_mode="r"); Pv = np.load(f"{FEATS}/val_patch_pca.npy", mmap_mode="r"); NP_, D = Pm.shape[1], Pm.shape[2]
DIMS = [d for d in [64, 128, 256] if d <= D] or [D]; KS = [1, 3, 5, 10]; DMAX = max(DIMS)
def stream(mm, idx=None, B=128):
    n = mm.shape[0] if idx is None else len(idx)
    for a in range(0, n, B): yield a, torch.from_numpy(np.ascontiguousarray(mm[a:a + B] if idx is None else mm[idx[a:a + B]])).to(dv).float()
G_, PS = torch.zeros(D, D, dtype=torch.float64, device=dv), torch.zeros(N, D, dtype=torch.float64, device=dv)
for a, x in stream(Pm): PS[a:a + len(x)] = x.sum(1).double(); xx = x.reshape(-1, D); G_ += (xx.T @ xx).double()
def Lw(Gm, ps, Y, n, d, r):
    nP = n * NP_; mu = ps.sum(0) / nP; S = (Gm / nP - torch.outer(mu, mu))[:d, :d]; mu = mu[:d]; Yd = torch.tensor(Y, dtype=torch.float64, device=dv)
    muc = (Yd.T @ ps[:, :d]) / (NP_ * Yd.sum(0).clamp(min=1))[:, None]
    return torch.linalg.solve(S + r * torch.trace(S) / d * torch.eye(d, dtype=S.dtype, device=dv), (muc - mu).T).float()
def pool(mm, idx, Ws):
    out = {(d, k): [] for d in Ws for k in KS}
    for a, x in stream(mm, idx):
        for d, W in Ws.items():
            top = (x[:, :, :d] @ W).topk(max(KS), dim=1).values
            for k in KS: out[(d, k)].append(top[:, :k].mean(1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}
Lv_ = META["val_labels"]; GRP = make_groups(Lv_, META["val_nobj"], META["val_maxarea"], META["val_largest_cls"])
ROWS2 = []
with guard("ablation_2a"):
    for seed in SEEDS:
        prm = PARAMS[str(seed)]; p = np.random.RandomState(1000 + seed).permutation(N); nh = int(round(0.2 * N)); hold, fit = np.sort(p[:nh]), np.sort(p[nh:])
        rr = Ridge(X[fit], torch.tensor(Ytr[fit], device=dv)); gh = rr.predict(X[hold], rr.W(prm["G_lam"])).cpu().numpy()
        rf = Ridge(X, torch.tensor(Ytr, device=dv)); gv = rf.predict(Xv, rf.W(prm["G_lam"])).cpu().numpy()
        Gh = 0
        for a, x in stream(Pm, hold): xx = x.reshape(-1, D); Gh = Gh + (xx.T @ xx).double()
        hidx = torch.as_tensor(hold, device=dv); fidx = torch.as_tensor(fit, device=dv)
        Wf = {d: Lw(G_ - Gh, PS[fidx], Ytr[fit], len(fit), d, prm["L_eps"]) for d in DIMS}; Wa = {d: Lw(G_, PS, Ytr, N, d, prm["L_eps"]) for d in DIMS}
        LH = pool(Pm, hold, Wf); LV = pool(Pv, None, Wa); Yh = Ytr[hold]
        for (d, k) in LH:
            lh, lv = LH[(d, k)], LV[(d, k)]
            for norm in ["z_class", "z_all", "none"]:
                if norm == "z_class": f = lambda s, h: (s - h.mean(0)) / (h.std(0) + 1e-8); scale = 1.0
                elif norm == "z_all": f = lambda s, h: (s - h.mean()) / (h.std() + 1e-8); scale = 1.0
                else: f = lambda s, h: s; scale = float(lh.std())
                ngh, nlh, ngv, nlv = f(gh, gh), f(lh, lh), f(gv, gh), f(lv, lh)
                grid = [b * scale for b in B_GRID]
                gb = {b: mAP(np.maximum(ngh, nlh + b), Yh) for b in grid}; bch = max(gb, key=gb.get)
                bpc = np.array([max(grid, key=lambda b: float(np.nan_to_num(ap_one(np.maximum(ngh[:, c], nlh[:, c] + b), Yh[:, c])))) for c in range(Yh.shape[1])]) if (d == DMAX and k == prm["L_k"]) else None
                for bmode, bval in [("0", 0.0), ("chosen", bch)] + ([("per_class", bpc)] if bpc is not None else []):
                    s = np.maximum(ngv, nlv + bval)
                    full = (d == DMAX and k == prm["L_k"]) or (norm == "z_class" and bmode == "chosen")      # AUROC + groups for one-factor variants
                    r = evaluate(s.astype(np.float32), Lv_, GRP) if full else {"all": {"mAP": mAP(s, Lv_), "AUROC": float("nan")}}
                    for g, v in r.items(): ROWS2.append({"seed": seed, "pca_dim": d, "k": k, "norm": norm, "b": bmode, "group": g, "mAP": v["mAP"], "AUROC": v["AUROC"]})
        print(f"seed {seed}: ablation grid done", flush=True)
A2 = pd.DataFrame(ROWS2); A2.to_csv(f"{WORK}/w1a_{BACKBONE}_ablation_2a.csv", index=False)
def one(col, vals, fixed):
    print(f"\n  vary {col} (others: {fixed}); mAP mean±SD over seeds")
    for v in vals:
        q = A2.copy()
        for c, x in {**fixed, col: v}.items(): q = q[q[c] == x]
        print(f"   {col}={v!s:10s} " + " ".join(f"{g}:{q[q.group == g]['mAP'].mean():6.2f}±{q[q.group == g]['mAP'].std(ddof=1):.2f}/AUROC {q[q.group == g]['AUROC'].mean():6.2f}" for g in GR if (q.group == g).any()))
K0 = PARAMS["0"]["L_k"]
with guard("report_2a"):
    print("== (2a) non-continual ablation, old val (report only)")
    one("pca_dim", DIMS, {"k": K0, "norm": "z_class", "b": "chosen"}); one("k", KS, {"pca_dim": DMAX, "norm": "z_class", "b": "chosen"})
    one("b", ["0", "chosen", "per_class"], {"pca_dim": DMAX, "k": K0, "norm": "z_class"}); one("norm", ["z_class", "z_all", "none"], {"pca_dim": DMAX, "k": K0, "b": "chosen"})
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
