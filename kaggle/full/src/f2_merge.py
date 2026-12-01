# Full-COCO MERGE notebook (one per backbone): reads the NPARTS part outputs from the inputs (nothing copied), checks them,
# then NB4 (non-continual) and NB6 (continual) on the merged statistics. MODE "gate": section 4 (a) original NB4/NB6 splits vs
# the stored NB4/NB6 results, (b) new fixed per-image holdout vs (a). MODE "full": section 5 + predictions of section 6.
import os, sys, json, time, glob, traceback, hashlib, base64, io
import numpy as np, pandas as pd, torch
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"; WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); os.chdir(WORK); sys.path.insert(0, WORK)
from lib_nb2 import Ridge, mAP
dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
RES = {"backbone": BACKBONE, "mode": MODE, "nparts": NPARTS, "commit": COMMIT, "checks": {}, "timings": {}, "failed": [], "notes": [], "predictions": {}}
FAILED = RES["failed"]
def save_res(): json.dump(RES, open(f"{WORK}/results_merge_{MODE}_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save_res(); return et is not None and et is not KeyboardInterrupt
exec(open(f"{WORK}/f0_common.py").read())
C = 80; GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
R_LAM = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]; R_EPS = R_LAM; TOPK = [1, 3, 5, 10]; RP_DIMS = [2048, 10000] if not DRYRUN else [64, 256]
B_GRID = [round(-5 + 0.25 * i, 2) for i in range(41)]; A_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
# ============ 1. parts: inventory checks, block statistics, features ============
with guard("parts"):
    INV = {}
    for p in range(NPARTS):
        c = [f for f in glob.glob(f"{INPUT}/**/p{p}/inventory.json", recursive=True) if json.load(open(f))["mode"] == MODE]
        assert len(c) == 1, f"part {p}: {len(c)} inventories"; INV[p] = (os.path.dirname(c[0]), json.load(open(c[0])))
    ck = {}
    for p, (d, inv) in INV.items():
        assert inv["lists_sha256"] == RES["lists_sha256"] and inv["nparts"] == NPARTS and inv["block_names"] == BN, f"part {p}: lists / blocks differ"
        assert inv["backbone"] == BACKBONE
        for sp in ["train", "val", "testc"]:
            ids = np.load(f"{d}/ids_{sp}.npy"); assert hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest() == inv[f"ids_{sp}_sha256"]
            assert ((ids % NPARTS) == p).all()
        assert all(v == 0 for k, v in inv.items() if k.endswith("nonfinite"))
    assert len({inv["pca_sha256"] for _, inv in INV.values()}) == 1, "parts used different PCA bases"
    ids_all = {sp: np.concatenate([np.load(f"{d}/ids_{sp}.npy") for d, _ in INV.values()]) for sp in ["train", "val", "testc"]}
    for sp, ref in [("train", TR), ("val", VAL), ("testc", TC)]:
        a = ids_all[sp]; ck[sp] = {"n": int(len(a)), "expected": int(len(ref)), "duplicates": int(len(a) - len(np.unique(a))), "missing": int(len(np.setdiff1d(ref, a))), "extra": int(len(np.setdiff1d(a, ref)))}
        assert ck[sp]["duplicates"] == 0 and ck[sp]["missing"] == 0 and ck[sp]["extra"] == 0, (sp, ck[sp])
    RES["checks"]["parts_cover"] = ck; RES["checks"]["pca_sha256"] = INV[0][1]["pca_sha256"]; print("parts cover the lists exactly:", ck)
    # block statistics: sums over parts
    iu = None; BS = {}
    for p, (d, _) in INV.items():
        z = np.load(f"{d}/blocks.npz")
        for b in BN:
            for k in ["n", "sf", "sff", "sy", "sfy", "nP", "sp", "spp", "cps", "cn"]:
                v = z[f"{b}|{k}"].astype(np.float64); BS.setdefault(b, {})[k] = BS.get(b, {}).get(k, 0) + v
    DF_ = BS[BN[0]]["sf"].shape[0]; iu = np.triu_indices(DF_)
    for b in BN:
        m = np.zeros((DF_, DF_)); m[iu] = BS[b]["sff"]; m = m + m.T - np.diag(np.diag(m)); BS[b]["sff"] = m
        assert all(np.isfinite(v).all() for v in BS[b].values()), b
    # features in sorted-id order per set
    def gather(sp, key):
        a = np.concatenate([np.load(f"{d}/{key}_{sp}.npy") for d, _ in INV.values()]); return a[np.argsort(ids_all[sp], kind="stable")]
    srt = {sp: np.sort(ids_all[sp]) for sp in ids_all}
    FEAT = {sp: np.concatenate([gather(sp, "cls"), gather(sp, "mp")], 1) for sp in ["train", "val", "testc"] if len(srt[sp])}
    PS = gather("train", "ps"); assert (srt["train"] == TR).all()
    for sp in FEAT: assert np.isfinite(FEAT[sp].astype(np.float32)).all()
    # check: block counts and G Gram of the train blocks vs the per-image features (recomputed here)
    errs = []
    for b in BN[:6] + BN[-4:]:
        m_ = BLK[b]; f = FEAT["train"][m_].astype(np.float64); errs.append(float(np.abs(f.T @ f - BS[b]["sff"]).max() / (np.abs(BS[b]["sff"]).max() + 1e-30)))
        assert BS[b]["n"] == m_.sum()
    RES["checks"]["block_gram_vs_features_rel"] = max(errs); print("block Gram vs per-image features (max rel):", max(errs))
assert "parts" not in FAILED, "part check failed: stop"
class PatchSet:
    """patch tensors of a set of images (sorted-id positions), RAM-cached (fp16) or streamed from the part files."""
    def __init__(self, sp, ids_ref, which, cache):
        self.chunks = []; pos = {int(i): r for r, i in enumerate(ids_ref)}
        for d, _ in INV.values():
            f = f"{d}/patch_{sp}.npy"
            if not os.path.exists(f): continue
            ids = np.load(f"{d}/ids_patch_train.npy") if sp == "train" else np.load(f"{d}/ids_{sp}.npy")
            mm = np.load(f, mmap_mode="r"); ps_ = np.array([pos.get(int(i), -1) for i in ids]); sel = np.where(ps_ >= 0)[0]
            if not len(sel): continue
            self.chunks.append((torch.from_numpy(np.ascontiguousarray(mm[sel])) if cache else (mm, sel), ps_[sel]))
        self.n = len(ids_ref); self.have = np.zeros(self.n, bool)
        for _, p_ in self.chunks: self.have[p_] = True
    def score(self, Ws, rows=None):
        """Ws: list of (W [D x C], k). Returns list of arrays (n_rows x C), rows = positions (default: all)."""
        rows = np.arange(self.n) if rows is None else np.asarray(rows); assert self.have[rows].all(), "patches missing for some rows"
        want = np.full(self.n, -1); want[rows] = np.arange(len(rows)); out = [np.zeros((len(rows), C), np.float32) for _ in Ws]
        Wt = [(torch.as_tensor(W, dtype=torch.float32, device=dv), int(k)) for W, k in Ws]
        for src, p_ in self.chunks:
            tgt = want[p_]; s = np.where(tgt >= 0)[0]
            for a in range(0, len(s), 256):
                ss = s[a:a + 256]
                x = (src[ss] if isinstance(src, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(src[0][src[1][ss]]))).to(dv).float()
                for o, (W, k) in zip(out, Wt): o[tgt[ss]] = (x[:, :, :W.shape[0]] @ W).topk(k, dim=1).values.mean(1).cpu().numpy()
        return out
with guard("patch_sets"):
    PSET = {"train": PatchSet("train", TR, None, True), "val_old": PatchSet("val", L["val_old_ids"], None, True)}
    if MODE == "full":
        PSET["val_unused"] = PatchSet("val", L["val_unused_ids"], None, False); PSET["testc"] = PatchSet("testc", TC, None, False)
    print({k: int(v.have.sum()) for k, v in PSET.items()})
# ============ 2. metadata of the evaluation sets (from the COCO json, as NB1) ============
with guard("meta"):
    def meta(split, ids):
        J = json.load(open(sorted(glob.glob(f"{INPUT}/**/instances_{split}.json", recursive=True))[0])); cats = sorted(J["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: i for i, c_ in enumerate(cats)}
        row = {int(i): r for r, i in enumerate(ids)}; n = len(ids); Y = np.zeros((n, C), bool); A = np.zeros((n, C), np.float32); big = np.full(n, -1); best = np.full(n, -1.0)
        for a in J["annotations"]:
            r = row.get(a["image_id"])
            if r is None or a["iscrowd"]: continue
            c_ = cid[a["category_id"]]; Y[r, c_] = True; A[r, c_] = max(A[r, c_], a["area"])
            if a["area"] > best[r]: best[r] = a["area"]; big[r] = c_
        return {"Y": Y, "A": A, "big": big}
    EV = {"val_old": meta("val2014", L["val_old_ids"])}
    if MODE == "full":
        EV["val_unused"] = meta("val2014", L["val_unused_ids"]); TRM = meta("train2014", TC); EV["testc"] = TRM
        assert (EV["testc"]["Y"] == Ylab[[lab_row[int(i)] for i in TC]].astype(bool)).all()
    for k, v in EV.items(): assert v["Y"].any(1).all(), k
    VF = {"val_old": FEAT["val"][np.searchsorted(srt["val"], L["val_old_ids"])]}
    if MODE == "full": VF["val_unused"] = FEAT["val"][np.searchsorted(srt["val"], L["val_unused_ids"])]; VF["testc"] = FEAT["testc"]
    print({k: v["Y"].shape for k, v in EV.items()})
def masks(E, cols):
    Y = E["Y"][:, cols]; A = E["A"][:, cols]; neg = ~Y
    return {"area_small": neg | (Y & (A < 32 ** 2)), "area_medium": neg | (Y & (A >= 32 ** 2) & (A < 96 ** 2)), "area_large": neg | (Y & (A >= 96 ** 2)),
            "not_largest": neg | (Y & (E["big"][:, None] != np.array(cols)[None])), "all": np.ones_like(Y)}
def ap_gpu(s, y, v):
    """per-class AP and AUROC (positives outside the group dropped, negatives kept); NaN for a class without positives."""
    o = torch.argsort(-s, dim=0, stable=True); y = torch.gather(y, 0, o); v = torch.gather(v, 0, o); yv = (y & v).float(); nv = (~y & v).float()
    prec = yv.cumsum(0) / v.float().cumsum(0).clamp(min=1); npos = yv.sum(0); nneg = nv.sum(0)
    ap = (prec * yv).sum(0) / npos.clamp(min=1); auc = (yv * (nneg[None] - nv.cumsum(0))).sum(0) / (npos * nneg).clamp(min=1)
    bad = (npos == 0) | (nneg == 0); ap[bad] = float("nan"); auc[bad] = float("nan"); return ap, auc
def evaluate(s, E, cols=None, rows=None):
    cols = list(range(C)) if cols is None else list(cols); rows = np.ones(len(E["Y"]), bool) if rows is None else rows; M = masks(E, cols); out = {}
    st = torch.tensor(np.asarray(s, np.float32)[rows][:, cols], device=dv); yt = torch.tensor(E["Y"][rows][:, cols], device=dv)
    for g in GR:
        ap, auc = ap_gpu(st, yt, torch.tensor(M[g][rows], device=dv)); ok = ~torch.isnan(ap)
        out[g] = (float(ap[ok].mean() * 100), float(auc[ok].mean() * 100), int(ok.sum()))
    return out
def bootstrap(scores, E, n=1000, seed=0):
    """paired bootstrap over the images of the evaluation set: same resamples for every method. Returns per method/group arrays of mAP and AUROC."""
    g = torch.Generator(device=dv).manual_seed(seed); N = len(E["Y"]); M = masks(E, list(range(C)))
    Yt = torch.tensor(E["Y"], device=dv); Mt = {k: torch.tensor(v, device=dv) for k, v in M.items()}; St = {m: torch.tensor(s, dtype=torch.float32, device=dv) for m, s in scores.items()}
    out = {m: {gg: np.zeros((n, 2)) for gg in GR} for m in scores}
    for b in range(n):
        idx = torch.randint(0, N, (N,), generator=g, device=dv)
        for gg in GR:
            y, v = Yt[idx], Mt[gg][idx]
            for m, s in St.items():
                ap, auc = ap_gpu(s[idx], y, v); ok = ~torch.isnan(ap); out[m][gg][b] = (float(ap[ok].mean() * 100), float(auc[ok].mean() * 100))
    return out
# ============ 3. non-continual (NB4 code path) ============
def run_noncl(hold_blk, fit_blk, tag):
    """selection on the holdout with models that have not seen it, refit on the whole train (NB4). Returns models + chosen params."""
    hold = BLK[hold_blk]; fit = BLK[fit_blk]; H = np.where(hold)[0]; Fi = np.where(fit)[0]
    X = torch.tensor(FEAT["train"][:, :FEAT["train"].shape[1] // 2], dtype=torch.float32, device=dv); MP = torch.tensor(FEAT["train"][:, FEAT["train"].shape[1] // 2:], dtype=torch.float32, device=dv)
    Yt = torch.tensor(Ytr, dtype=torch.float32, device=dv); labs = Ytr.astype(np.uint8); SEL = {}; MOD = {}; HS = {}
    RP = {}
    def feat(v, x, mp):
        if v == "1_cls": return x
        if v == "2_cls+meanpatch": return torch.cat([x, mp], 1)
        m = int(v[4:])
        if v not in RP: gg = torch.Generator(device=dv).manual_seed(0 * 100003 + m); RP[v] = torch.randn(x.shape[1], m, generator=gg, device=dv)
        return torch.relu(x @ RP[v])
    for v in ["1_cls"] + [f"1_rp{m}" for m in RP_DIMS] + ["2_cls+meanpatch"]:
        Ft = feat(v, X, MP); dt = torch.float64 if Ft.shape[1] <= 2048 else torch.float32
        rr = Ridge(Ft[Fi], Yt[Fi], dt); g = {r: mAP(rr.predict(Ft[H], rr.W(r)).cpu().numpy(), labs[H]) for r in R_LAM}
        rb = max(g, key=g.get); HS[v] = rr.predict(Ft[H], rr.W(rb)).cpu().numpy(); del rr
        rf = Ridge(Ft, Yt, dt); MOD[v] = {"W": rf.W(rb), "mx": rf.mx, "my": rf.my, "R": RP.get(v)}; del rf, Ft
        SEL[v] = {"r_lam": rb, "hold_mAP": g[rb]}; print(f"[{tag}] {v}: r={rb} hold mAP {g[rb]:.2f}", flush=True)
        if dv.type == "cuda": torch.cuda.empty_cache()
    # (4) positive-only patch readout, statistics from the blocks (NB4 readouts(); eps relative, k on the holdout)
    def readout(Gm, psum_rows, Y_rows, n_img, r):
        NPI_ = INV[0][1]["patches_per_image"]; nP = n_img * NPI_; Gt = torch.tensor(Gm, device=dv); ps = torch.tensor(psum_rows, device=dv)
        mu = ps.sum(0) / nP; S = Gt / nP - torch.outer(mu, mu); d = S.shape[0]; Yd = torch.tensor(Y_rows, dtype=torch.float64, device=dv); nc = Yd.sum(0)
        muc = (Yd.T @ ps) / (NPI_ * nc.clamp(min=1))[:, None]
        return torch.linalg.solve(S + r * torch.trace(S) / d * torch.eye(d, dtype=S.dtype, device=dv), (muc - mu).T).float()
    Gh, Gf = BS[hold_blk]["spp"], BS[fit_blk]["spp"]
    Ws = {r: readout(Gf, PS[Fi], Ytr[Fi], len(Fi), r) for r in R_EPS}
    sc = PSET["train"].score([(Ws[r], k) for r in R_EPS for k in TOPK], rows=H); cand = {}
    for i, (r, k) in enumerate([(r, k) for r in R_EPS for k in TOPK]): cand[(r, k)] = mAP(sc[i], labs[H])
    rb, kb = max(cand, key=cand.get); HS["4"] = sc[[(r, k) for r in R_EPS for k in TOPK].index((rb, kb))]
    MOD["4"] = {"W": readout(Gh + Gf, PS, Ytr, len(TR), rb), "k": kb}; SEL["4"] = {"r_eps": rb, "k": kb, "hold_mAP": cand[(rb, kb)]}
    print(f"[{tag}] (4): eps={rb} k={kb} hold mAP {cand[(rb, kb)]:.2f}", flush=True)
    # union on the holdout: z statistics, b of U4, alpha of S
    zs = {n: (HS[n].mean(0), HS[n].std(0) + 1e-8) for n in ["2_cls+meanpatch", "4"]}
    zG = (HS["2_cls+meanpatch"] - zs["2_cls+meanpatch"][0]) / zs["2_cls+meanpatch"][1]; zL = (HS["4"] - zs["4"][0]) / zs["4"][1]; Yh = labs[H]
    gb = {b: mAP(np.maximum(zG, zL + b), Yh) for b in B_GRID}; bb = max(gb, key=gb.get); ga = {a: mAP(zG + a * zL, Yh) for a in A_GRID}; aS = max(ga, key=ga.get)
    SEL["U4_b"] = bb; SEL["S_alpha"] = aS; SEL["z"] = {k: [v[0].tolist(), v[1].tolist()] for k, v in zs.items()}
    globals()["LAST_HS"] = HS; globals()["LAST_H"] = H   # holdout scores of the models that did not see the holdout (used by Run 5)
    return MOD, SEL, zs
def noncl_scores(MOD, SEL, zs, setname):
    F_ = torch.tensor(VF[setname].astype(np.float32), device=dv); h = F_.shape[1] // 2; out = {}
    for v, m in MOD.items():
        if v == "4": continue
        x = F_[:, :h] if v.startswith("1_") else F_
        if m["R"] is not None: x = torch.relu(x @ m["R"])
        out[v] = ((x - m["mx"]) @ m["W"] + m["my"]).cpu().numpy()
    out["4"] = PSET[setname].score([(MOD["4"]["W"], MOD["4"]["k"])])[0]
    zG = (out["2_cls+meanpatch"] - zs["2_cls+meanpatch"][0]) / zs["2_cls+meanpatch"][1]; zL = (out["4"] - zs["4"][0]) / zs["4"][1]
    return {"(1)": out["1_cls"], **{f"(1) {v}": out[v] for v in out if v.startswith("1_rp")}, "(2)": out["2_cls+meanpatch"], "(4)": out["4"],
            "S": zG + SEL["S_alpha"] * zL, "U4": np.maximum(zG, zL + SEL["U4_b"])}
# ============ 4. continual (NB6 code path, from block statistics) ============
class St:
    """additive statistics; G uses (n, sf, sff) with X^T Y given separately; L uses (nP, sp, spp) and class sums (cps, cn)."""
    K = ["n", "sf", "sff", "nP", "sp", "spp"]
    def __init__(s, d=None): s.v = {k: (0 if d is None else d[k]) for k in St.K}
    def __add__(s, o): r = St(); r.v = {k: s.v[k] + o.v[k] for k in St.K}; return r
def blk(name): return St(BS[name])
def ridge_sums(st, sy, sfy, r):
    v = {k: torch.as_tensor(np.asarray(x, np.float64), device=dv) for k, x in [("n", st.v["n"]), ("sf", st.v["sf"]), ("sff", st.v["sff"]), ("sy", sy), ("sfy", sfy)]}
    n = float(v["n"]); mu = v["sf"] / n; Gc = v["sff"] - n * torch.outer(mu, mu); yb = v["sy"] / n; XtY = v["sfy"] - n * torch.outer(mu, yb); d = Gc.shape[0]
    W = torch.linalg.solve(Gc + r * torch.trace(Gc) / d * torch.eye(d, dtype=Gc.dtype, device=dv), XtY); return mu, W, yb
def gpred(m, X): mu, W, yb = m; return ((torch.as_tensor(np.asarray(X, np.float64), device=dv) - mu) @ W + yb).cpu().numpy()
def lweights(st, cps, cn, classes, r):
    nP = float(st.v["nP"]); mu = torch.as_tensor(st.v["sp"], device=dv) / nP; S = torch.as_tensor(st.v["spp"], device=dv) / nP - torch.outer(mu, mu); D_ = S.shape[0]
    W = torch.zeros(D_, C, dtype=torch.float64, device=dv); NPI_ = INV[0][1]["patches_per_image"]; cl = list(classes)
    muc = torch.as_tensor(cps[cl], device=dv) / (NPI_ * torch.as_tensor(cn[cl], device=dv).clamp(min=1))[:, None]
    W[:, cl] = torch.linalg.solve(S + r * torch.trace(S) / D_ * torch.eye(D_, dtype=S.dtype, device=dv), (muc - mu).T); return W.float()
def zstat(a): return (a.mean(0), a.std(0) + 1e-8)
def z(a, s): return (a - s[0]) / s[1]
def best_b(zg, zl, y, cols): g = {b: mAP(np.maximum(zg[:, cols], zl[:, cols] + b), y[:, cols]) for b in B_GRID}; return max(g, key=g.get)
def run_cl(prot, rule, prm):
    """rule 'nb6': original per-task 20% holdout of NB6 (gate a); rule 'new': fixed per-image holdout. Returns per-task val-old scores and final models."""
    tasks = PROT[prot]; r_l, r_e, k = prm["G_lam"], prm["L_eps"], prm["L_k"]; acc = {}; xy = {}; cl = {}; learned = []; T = []; b0 = {}
    seen_hold = np.zeros(len(TR), bool); allc = list(range(C))
    for t, cls in enumerate(tasks):
        learned = learned + list(cls)
        if rule == "nb6": nh, hb = f"nb6|{prot}|t{t}|fit", f"nb6|{prot}|t{t}|hold"; dn, dh = None, None
        else: nh, hb = f"{prot}|t{t}|rep|nonhold", f"{prot}|t{t}|rep|hold"; dn, dh = f"{prot}|t{t}|ded|nonhold", f"{prot}|t{t}|ded|hold"
        H = np.where(BLK[hb])[0]; seen_hold |= BLK[hb]
        def models(stage_blocks):
            """models after adding the given blocks of THIS task to the previous tasks' complete statistics."""
            a = dict(acc); x = dict(xy); c_ = dict(cl)
            def A(name, s): a[name] = s if name not in a else a[name] + s
            def XY(name, b, cols):
                sy, sfy = x.get(name, (np.zeros(C), np.zeros((DF_, C)))); sy = sy.copy(); sfy = sfy.copy(); sy[cols] += BS[b]["sy"][cols]; sfy[:, cols] += BS[b]["sfy"][:, cols]; x[name] = (sy, sfy)
            def CL(name, b, cols):
                cps, cn = c_.get(name, (np.zeros((C, BS[b]["cps"].shape[1])), np.zeros(C))); cps = cps.copy(); cn = cn.copy(); cps[cols] += BS[b]["cps"][cols]; cn[cols] += BS[b]["cn"][cols]; c_[name] = (cps, cn)
            for which in stage_blocks:
                rb_ = nh if which == "non" else hb
                A("rep", blk(rb_)); XY("naive", rb_, cls); XY("oracle", rb_, allc); CL("own", rb_, cls); CL("all", rb_, allc)
                if dn: A("ded", blk(dn if which == "non" else dh))
            M = {"G-naive": ridge_sums(a["rep"], *x["naive"], r_l), "B: G": ridge_sums(a["rep"], *x["oracle"], r_l)}
            L_ = {"L-cl": lweights(a["rep"], *c_["own"], learned, r_e), "B: L": lweights(a["rep"], *c_["all"], learned, r_e)}
            if dn: M["G-dedup"] = ridge_sums(a["ded"], *x["naive"], r_l); L_["L-dedup"] = lweights(a["ded"], *c_["own"], learned, r_e)
            return M, L_, (a, x, c_)
        M1, L1, _ = models(["non"])                                                # pass 1: holdout of task t unseen
        hz = {m: gpred(g, FEAT["train"][H]) for m, g in M1.items()}; lk = list(L1); sc = PSET["train"].score([(L1[m], k) for m in lk], rows=H)
        hz.update({m: s for m, s in zip(lk, sc)}); zs = {m: zstat(v) for m, v in hz.items()}; yh = Ytr[H]
        pairs = {"U4-cl[G-naive]": ("G-naive", "L-cl"), "B: U4": ("B: G", "B: L")}
        if dn: pairs.update({"U4-cl[G-dedup]": ("G-dedup", "L-cl"), "U4-cl[G-dedup,L-dedup]": ("G-dedup", "L-dedup")})
        bt = {u: best_b(z(hz[g], zs[g]), z(hz[l], zs[l]), yh, list(cls)) for u, (g, l) in pairs.items()}
        if t == 0: b0 = dict(bt)
        if dn:   # z and b on the holdout of ALL images seen so far (each once), pass-1 models of this task
            S_ = np.where(seen_hold)[0]; gs = gpred(M1["G-dedup"], FEAT["train"][S_]); ls = PSET["train"].score([(L1["L-dedup"], k)], rows=S_)[0]
            zsg, zsl = zstat(gs), zstat(ls); bseen = best_b(z(gs, zsg), z(ls, zsl), Ytr[S_], learned)
        M2, L2, state = models(["non", "hold"])                                    # pass 2: + holdout -> final models of task t
        acc, xy, cl = state
        V = {m: gpred(g, VF["val_old"]) for m, g in M2.items()}; lk2 = list(L2); sv = PSET["val_old"].score([(L2[m], k) for m in lk2])
        V.update({m: s for m, s in zip(lk2, sv)})
        V16 = {m: v.astype(np.float16).astype(np.float32) for m, v in V.items()}   # NB6 stored per-task val scores in fp16 (used only to compare with NB6)
        for u, (g, l) in pairs.items():
            V[u] = np.maximum(z(V[g], zs[g]), z(V[l], zs[l]) + b0[u]); V16[u] = np.maximum(z(V16[g], zs[g]), z(V16[l], zs[l]) + b0[u])
        if dn: V["U4-cl[G-dedup,L-dedup|seen]"] = np.maximum(z(V["G-dedup"], zsg), z(V["L-dedup"], zsl) + bseen)
        T.append({"t": t, "classes": list(cls), "learned": list(learned), "n_hold": int(len(H)), "b": bt, "val_old": V, "val_old16": V16, "zs": zs, "zs_seen": (zsg, zsl, bseen) if dn else None})
        print(f"[{rule}|{prot}] task {t}: hold {len(H)}, b={bt}", flush=True)
    return {"tasks": T, "final": {"G": M2, "L": L2}, "b0": b0, "k": k}
def run_oneshot(non_b, hold_b, prm):
    """reference A: every train image once, all 80 labels; z and b on the holdout (pass 1 = non-holdout)."""
    r_l, r_e, k = prm["G_lam"], prm["L_eps"], prm["L_k"]; allc = list(range(C)); H = np.where(BLK[hold_b])[0]
    def mods(bl):
        s = blk(bl[0]); sy = BS[bl[0]]["sy"].copy(); sfy = BS[bl[0]]["sfy"].copy(); cps = BS[bl[0]]["cps"].copy(); cn = BS[bl[0]]["cn"].copy()
        for b in bl[1:]: s = s + blk(b); sy += BS[b]["sy"]; sfy += BS[b]["sfy"]; cps += BS[b]["cps"]; cn += BS[b]["cn"]
        return ridge_sums(s, sy, sfy, r_l), lweights(s, cps, cn, allc, r_e)
    G1, L1 = mods([non_b]); hg = gpred(G1, FEAT["train"][H]); hl = PSET["train"].score([(L1, k)], rows=H)[0]; zg, zl = zstat(hg), zstat(hl)
    b = best_b(z(hg, zg), z(hl, zl), Ytr[H], allc); G2, L2 = mods([non_b, hold_b]); return {"G": G2, "L": L2, "zg": zg, "zl": zl, "b": b, "k": k}
def score_final(R, setname):
    """final-state scores of a continual run on an evaluation set."""
    Xf = VF[setname]; G = {m: gpred(g, Xf) for m, g in R["final"]["G"].items()}; lk = list(R["final"]["L"]); sc = PSET[setname].score([(R["final"]["L"][m], R["k"]) for m in lk])
    V = {**G, **{m: s for m, s in zip(lk, sc)}}; last = R["tasks"][-1]; zs = last["zs"]
    pairs = {"U4-cl[G-naive]": ("G-naive", "L-cl"), "B: U4": ("B: G", "B: L")}
    if "G-dedup" in V: pairs.update({"U4-cl[G-dedup]": ("G-dedup", "L-cl"), "U4-cl[G-dedup,L-dedup]": ("G-dedup", "L-dedup")})
    for u, (g, l) in pairs.items(): V[u] = np.maximum(z(V[g], zs[g]), z(V[l], zs[l]) + R["b0"][u])
    if last["zs_seen"] is not None: zsg, zsl, bs = last["zs_seen"]; V["U4-cl[G-dedup,L-dedup|seen]"] = np.maximum(z(V["G-dedup"], zsg), z(V["L-dedup"], zsl) + bs)
    return V
def score_A(A, setname):
    g = gpred(A["G"], VF[setname]); l = PSET[setname].score([(A["L"], A["k"])])[0]
    return {"A: G": g, "A: L": l, "A: U4": np.maximum(z(g, A["zg"]), z(l, A["zl"]) + A["b"])}
def per_task_rows(R, prot, extra=None, key="val_old"):
    rows = []
    for rec in R["tasks"]:
        lr = rec["learned"]; krt = EV["val_old"]["Y"][:, lr].any(1); V = dict(rec[key])
        if extra: V.update(extra)
        for m, s in V.items():
            for g, (ap, auc, nc) in evaluate(s, EV["val_old"], lr, krt).items(): rows.append({"protocol": prot, "method": m, "task": rec["t"], "group": g, "mAP": ap, "AUROC": auc, "n_classes": nc})
    return rows
# ============ 5. run ============
if MODE == "gate":
    with guard("gate_a_noncl"):
        MOD, SEL, ZS = run_noncl("nb4|hold", "nb4|fit", "gate-a"); RES["gate_a_selected"] = {k: v for k, v in SEL.items() if k != "z"}
        NC = noncl_scores(MOD, SEL, ZS, "val_old")
        FJ = sorted(glob.glob(f"{INPUT}/**/frozen_{BACKBONE}/frozen.json", recursive=True)); FR = json.load(open(FJ[0])); f4 = np.load(f"{os.path.dirname(FJ[0])}/frozen_seed0.npz")
        GH, LH = FR["G"], FR["L"]; par = FR["params"]["0"] if "0" in FR["params"] else FR["params"][0]
        Xo = VF["val_old"].astype(np.float32); h = Xo.shape[1] // 2
        ref = {"(2)": (Xo - f4[f"{GH}|mx"]) @ f4[f"{GH}|W"] + f4[f"{GH}|my"], "(1)": (Xo[:, :h] - f4["1_cls|mx"]) @ f4["1_cls|W"] + f4["1_cls|my"]}
        ref["(4)"] = PSET["val_old"].score([(f4[f"{LH}|W"], int(f4[f"{LH}|k"]))])[0] + f4[f"{LH}|b"]
        zg4 = (ref["(2)"] - f4[f"{GH}|zmu"]) / f4[f"{GH}|zsd"]; zl4 = (ref["(4)"] - f4[f"{LH}|zmu"]) / f4[f"{LH}|zsd"]
        ref["U4"] = np.maximum(zg4, zl4 + float(f4["U4_b"])); ref["S"] = zg4 + float(f4["S_alpha"]) * zl4
        cmp = {}
        for m in ["(1)", "(2)", "(4)", "S", "U4"]:
            e1, e2 = evaluate(NC[m], EV["val_old"]), evaluate(ref[m], EV["val_old"])
            cmp[m] = {"max_abs_score": float(np.abs(NC[m] - ref[m]).max()), **{g: [e1[g][0], e2[g][0], e1[g][0] - e2[g][0]] for g in GR}}
        RES["gate_a_noncl_vs_NB4"] = {"selected_here": RES["gate_a_selected"], "selected_NB4": {k: par.get(k) for k in ["G_lam", "L_eps", "L_k", "U4_b", "S_alpha"]}, "methods": cmp}
        print("gate (a) non-continual: selected here", RES["gate_a_selected"], "| NB4 seed 0", RES["gate_a_noncl_vs_NB4"]["selected_NB4"])
        for m, v in cmp.items(): print(f"   {m:4s} max|score diff| {v['max_abs_score']:.2e} | " + " ".join(f"{g}: {v[g][0]:.2f} vs {v[g][1]:.2f} ({v[g][2]:+.3f})" for g in GR))
    PRM = {"G_lam": RES["gate_a_selected"]["2_cls+meanpatch"]["r_lam"], "L_eps": RES["gate_a_selected"]["4"]["r_eps"], "L_k": RES["gate_a_selected"]["4"]["k"]}
    with guard("gate_cl"):
        N6 = pd.read_csv(sorted(glob.glob(f"{INPUT}/**/nb6_{BACKBONE}_per_task_per_seed.csv", recursive=True))[0]); N6 = N6[(N6.seed == 0) & (N6.testset == "KRT")]
        A_old = run_oneshot("nb4|fit", "nb4|hold", PRM); A_new = run_oneshot("one|nonhold", "one|hold", PRM)
        ROWS = []; GA = {}
        for prot in PROT:
            if prot not in set(N6.protocol): RES["notes"].append(f"NB6 has no {prot} for this backbone: gate (a) continual compared on B40-C10 only");
            Ra = run_cl(prot, "nb6", PRM); Rb = run_cl(prot, "new", PRM)
            sA16 = {m: v.astype(np.float16).astype(np.float32) for m, v in score_A(A_old, "val_old").items() if m != "A: U4"}
            sA16["A: U4"] = np.maximum(z(sA16["A: G"], A_old["zg"]), z(sA16["A: L"], A_old["zl"]) + A_old["b"])
            r16 = per_task_rows(Ra, prot, sA16, key="val_old16"); ra = per_task_rows(Ra, prot, score_A(A_old, "val_old")); rb = per_task_rows(Rb, prot, score_A(A_new, "val_old"))
            for r in r16: r["rule"] = "a_nb6_fp16"
            for r in ra: r["rule"] = "a_nb6"
            for r in rb: r["rule"] = "b_new"
            ROWS += r16 + ra + rb
        D = pd.DataFrame(ROWS); D.to_csv(f"{WORK}/gate_{BACKBONE}_per_task.csv", index=False)
        nm = {"A: G": "A one-shot: G", "A: L": "A one-shot: L", "A: U4": "A one-shot: U4", "B: G": "B oracle: G", "B: L": "B oracle: L", "B: U4": "B oracle: U4"}
        da = D[D.rule == "a_nb6_fp16"].assign(method=lambda x: x.method.replace(nm)).merge(N6[["protocol", "method", "task", "group", "mAP"]], on=["protocol", "method", "task", "group"], suffixes=("", "_nb6"))
        da["diff"] = da["mAP"] - da["mAP_nb6"]; RES["gate_a_cl_vs_NB6"] = {"rows": int(len(da)), "max_abs_diff": float(da["diff"].abs().max()),
                                                                         "by_method": da.groupby("method")["diff"].apply(lambda x: float(x.abs().max())).to_dict()}
        print("gate (a) continual vs NB6 seed 0 (old val, KRT, per task):", RES["gate_a_cl_vs_NB6"])
        last = {p: len(PROT[p]) - 1 for p in PROT}; out = {}
        for prot in PROT:
            for m in ["G-naive", "L-cl", "U4-cl[G-naive]"]:
                for g in GR:
                    q = lambda rule: D[(D.rule == rule) & (D.protocol == prot) & (D.method == m) & (D.group == g) & (D.task == last[prot])]["mAP"].iloc[0]
                    out[f"{prot}|{m}|{g}"] = [q("b_new"), q("a_nb6"), q("b_new") - q("a_nb6")]
        RES["gate_b_vs_a"] = out; worst = max(abs(v[2]) for k, v in out.items() if k.endswith("|all"))
        RES["predictions"]["gate_b_all_below_0.3"] = {"max_abs_diff_all": worst, "pass": worst < 0.3}
        print("gate (b) new rule - original rule, last task, old val:")
        for k, v in out.items(): print(f"   {k:40s} {v[0]:6.2f} vs {v[1]:6.2f} ({v[2]:+.3f})")
        print(f"PREDICTION gate (b): |diff| < 0.3 mAP (all) for G-naive, L-cl, U4-cl[G-naive]: max {worst:.3f} -> {'ĐẠT' if worst < 0.3 else 'KHÔNG ĐẠT'}")
else:
    with guard("noncl"):
        MOD, SEL, ZS = run_noncl("one|hold", "one|nonhold", "full"); RES["selected"] = {k: v for k, v in SEL.items() if k != "z"}
        PRM = {"G_lam": SEL["2_cls+meanpatch"]["r_lam"], "L_eps": SEL["4"]["r_eps"], "L_k": SEL["4"]["k"]}; RES["params_cl"] = PRM
        NC = {s: noncl_scores(MOD, SEL, ZS, s) for s in ["val_old", "val_unused", "testc"]}
    with guard("cl"):
        A = run_oneshot("one|nonhold", "one|hold", PRM); CL = {p: run_cl(p, "new", PRM) for p in PROT}
        ROWS = []
        for p in PROT: ROWS += per_task_rows(CL[p], p, score_A(A, "val_old"))
        pd.DataFrame(ROWS).to_csv(f"{WORK}/full_{BACKBONE}_cl_per_task_val_old.csv", index=False)
        # checks: G-dedup and L-dedup after the last task vs reference A
        ck = {}
        for p in PROT:
            mu, W, yb = CL[p]["final"]["G"]["G-dedup"]; ma, Wa, ya = A["G"]; Ld, La = CL[p]["final"]["L"]["L-dedup"], A["L"]
            ck[p] = {"G_W_max_abs": float((W - Wa).abs().max()), "G_W_max_rel": float((W - Wa).abs().max() / Wa.abs().max()), "G_mu_max_abs": float((mu - ma).abs().max()),
                     "L_W_max_abs": float((Ld - La).abs().max()), "L_W_max_rel": float((Ld - La).abs().max() / La.abs().max())}
        RES["checks"]["dedup_vs_A"] = ck; print("G-dedup / L-dedup after the last task vs reference A:", ck)
    with guard("final_scores"):
        FS = {}
        for s in ["val_old", "val_unused", "testc"]:
            FS[s] = {**{f"nonCL|{m}": v for m, v in NC[s].items()}, **{f"A|{m}": v for m, v in score_A(A, s).items()}}
            for p in PROT: FS[s].update({f"{p}|{m}": v for m, v in score_final(CL[p], s).items()})
        TAB = []
        for s, d in FS.items():
            for m, v in d.items():
                for g, (ap, auc, nc) in evaluate(v, EV[s]).items(): TAB.append({"set": s, "method": m, "group": g, "mAP": ap, "AUROC": auc, "n_classes": nc})
        TB = pd.DataFrame(TAB); TB.to_csv(f"{WORK}/full_{BACKBONE}_final.csv", index=False)
        np.savez_compressed(f"{WORK}/full_{BACKBONE}_testc_scores.npz", **{m.replace("|", "__"): v.astype(np.float16) for m, v in FS["testc"].items()})
    with guard("bootstrap"):
        CI = []
        for s in ["val_old", "val_unused", "testc"]:
            main = {m: v for m, v in FS[s].items() if not m.startswith("nonCL|(1) 1_rp")}
            bt = bootstrap(main, EV[s], n=1000 if not DRYRUN else 20, seed=0)
            for m in main:
                for g in GR:
                    a = bt[m][g]; CI.append({"set": s, "method": m, "group": g, "mAP_lo": np.nanpercentile(a[:, 0], 2.5), "mAP_hi": np.nanpercentile(a[:, 0], 97.5), "AUROC_lo": np.nanpercentile(a[:, 1], 2.5), "AUROC_hi": np.nanpercentile(a[:, 1], 97.5)})
            for a_, b_ in [("nonCL|U4", "nonCL|(2)")] + [(f"{p}|{u}", f"{p}|{g_}") for p in PROT for u, g_ in [("U4-cl[G-dedup,L-dedup]", "G-dedup"), ("U4-cl[G-dedup]", "G-dedup")]] + \
                          [(f"{p}|G-dedup", "A|A: G") for p in PROT] + [(f"{p}|{u}", "A|A: U4") for p in PROT for u in ["U4-cl[G-dedup]", "U4-cl[G-dedup,L-dedup]"]]:
                for g in GR:
                    dd = bt[a_][g][:, 0] - bt[b_][g][:, 0]; CI.append({"set": s, "method": f"{a_} - {b_}", "group": g, "mAP_lo": np.nanpercentile(dd, 2.5), "mAP_hi": np.nanpercentile(dd, 97.5)})
        pd.DataFrame(CI).to_csv(f"{WORK}/full_{BACKBONE}_bootstrap_ci.csv", index=False)
    with guard("predictions"):
        q = lambda m, g, s="testc": TB[(TB.set == s) & (TB.method == m) & (TB.group == g)]["mAP"].iloc[0]
        th = {"area_medium": 3.5, "not_largest": 2.5, "all": 1.5, "area_large": -0.5}; d = {g: q("nonCL|U4", g) - q("nonCL|(2)", g) for g in GR}
        RES["predictions"]["nonCL_U4_vs_2"] = {"diff": d, "thr": th, "pass": all(d[g] >= th[g] for g in th)}
        print("PREDICTION non-continual U4 - (2) on test-C: " + " ".join(f"{g}:{d[g]:+.2f}" + (f" (>= {th[g]:+.1f})" if g in th else " (report only)") for g in GR) + f" -> {'ĐẠT' if RES['predictions']['nonCL_U4_vs_2']['pass'] else 'KHÔNG ĐẠT'}")
        for p in PROT:
            d1 = {g: q(f"{p}|G-dedup", g) - q("A|A: G", g) for g in GR}; d2 = q(f"{p}|U4-cl[G-dedup]", "all") - q("A|A: U4", "all")
            d3 = {g: q(f"{p}|U4-cl[G-dedup,L-dedup]", g) - q(f"{p}|G-dedup", g) for g in ["area_medium", "all", "area_large"]}; t3 = {"area_medium": 3.5, "all": 1.5, "area_large": -0.5}
            d4 = q(f"{p}|U4-cl[G-dedup,L-dedup]", "all") - q("A|A: U4", "all")
            P = RES["predictions"]; P[f"D1|{p}"] = {"diff": d1, "pass": all(abs(v) <= 0.1 for v in d1.values())}; P[f"D2|{p}"] = {"diff": d2, "pass": abs(d2) <= 0.3}
            P[f"D3|{p}"] = {"diff": d3, "pass": all(d3[g] >= t3[g] for g in t3)}; P[f"D4|{p}"] = {"diff": d4, "pass": abs(d4) <= 0.3}
            v_ = lambda k: "ĐẠT" if P[k]["pass"] else "KHÔNG ĐẠT"
            print(f"[{p}] D1 G-dedup - A:G (|.|<=0.1 every group): " + " ".join(f"{g}:{v:+.3f}" for g, v in d1.items()) + f" -> {v_(f'D1|{p}')}")
            print(f"[{p}] D2 U4-cl[G-dedup] - A:U4 (all, |.|<=0.3, report): {d2:+.3f} -> {v_(f'D2|{p}')}")
            print(f"[{p}] D3 U4-cl[G-dedup,L-dedup] - G-dedup: " + " ".join(f"{g}:{v:+.2f} (>= {t3[g]:+.1f})" for g, v in d3.items()) + f" -> {v_(f'D3|{p}')}")
            print(f"[{p}] D4 U4-cl[G-dedup,L-dedup] - A:U4 (all, |.|<=0.3): {d4:+.3f} -> {v_(f'D4|{p}')}")
        for s in ["val_old", "val_unused", "testc"]:
            print(f"\n== {s}: final mAP")
            for m in sorted(TB[TB.set == s].method.unique()): print(f"   {m:44s} " + " ".join(f"{g}:{q(m, g, s):6.2f}" for g in GR))
RES["output_GB"] = round(sum(os.path.getsize(f) for f in glob.glob(f"{WORK}/*") if os.path.isfile(f)) / 1e9, 3)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"], "output GB", RES["output_GB"])
