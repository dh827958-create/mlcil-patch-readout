# M1-M4: four separation measures on the stored 448 px features (old val 10k; train 20k for fitting), one backbone per notebook.
#  G and L are refitted here exactly as NB4 seed 0 (80/20 split RandomState(1000), lambda/eps/k of NB4 seed 0, z statistics on the 20% holdout).
#  M1 cosine(patch, CLS) of the same image after removing each token type's global (train) mean. Patches are stored only after PCA-256,
#     so CLS is centred and projected with the SAME patch PCA; the cosine is taken in that 256-d space (approximation, noted).
#  M2 Pearson / Spearman correlation of z(G) and z(L) over (image, class) pairs, positives and negatives separately.
#  M3 for each positive pair: is the patch with the highest L score (class c) inside the mask of a class-c object?
#     hit = that patch is covered >= 50% by the union of class-c masks (also: any overlap); chance = fraction of patches meeting the same rule.
#  M4 closed-form linear classifier patch token -> class of the object covering the patch (81 classes, background = 80).
#     label = class whose union mask covers >= 50% of the patch; background = no mask at all; partially covered / crowd patches ignored.
#     Fitted on all 20k train images (ridge, lambda = 1e-3 relative, fixed, not tuned), scored on the old val.
# Masks: COCO instances polygons of non-crowd objects, drawn on the stretched SxS image (as the backbone saw it).
import os, sys, json, glob, time, traceback, numpy as np, torch
from multiprocessing import Pool
from PIL import Image, ImageDraw
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"
WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); os.chdir(WORK)
dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
RES = {"backbone": BACKBONE, "dryrun": DRYRUN, "params": PRM, "checks": {}, "timings": {}, "failed": [], "notes": []}; FAILED = RES["failed"]
def save_res(): json.dump(RES, open(f"{WORK}/results_m14_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save_res(); return et is not None and et is not KeyboardInterrupt
c = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/meta.npz", recursive=True)); c = [x for x in c if FEATS_HINT in x] or c; F = os.path.dirname(c[0])
M = np.load(f"{F}/meta.npz"); P = np.load(f"{F}/pca.npz"); print("features:", F)
Ytr, Yv = M["train_labels"].astype(bool), M["val_labels"].astype(bool); N, C = Ytr.shape; NV = len(Yv)
Ptr = np.load(f"{F}/train_patch_pca.npy", mmap_mode="r"); Pv = np.load(f"{F}/val_patch_pca.npy", mmap_mode="r"); _, NP, D = Ptr.shape; GRID = int(round(NP ** 0.5)); assert GRID * GRID == NP
S = GRID * PATCH if not DRYRUN else GRID * 4; CELL = S // GRID
Xtr = torch.tensor(np.concatenate([np.load(f"{F}/train_cls.npy"), np.load(f"{F}/train_meanpatch.npy")], 1), dtype=torch.float64, device=dv)
Xv = torch.tensor(np.concatenate([np.load(f"{F}/val_cls.npy"), np.load(f"{F}/val_meanpatch.npy")], 1), dtype=torch.float64, device=dv)
RES["shape"] = {"N_train": N, "N_val": NV, "patches": NP, "grid": GRID, "pca_dim": D, "image_side": S}; print(RES["shape"])
GR = ["area_small", "area_medium", "area_large"]
def size_group(a): return "area_small" if a < 32 ** 2 else ("area_medium" if a < 96 ** 2 else "area_large")
# ---------------- masks ----------------
def find(pat):
    r = sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True)); assert r, pat; return r[0]
def load_ann(split, ids):
    J = json.load(open(find(f"instances_{split}.json"))); cats = sorted(J["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: i for i, c_ in enumerate(cats)}
    row = {int(i): r for r, i in enumerate(ids)}; A = [[] for _ in ids]
    for a in J["annotations"]:
        r = row.get(a["image_id"])
        if r is not None: A[r].append((cid[a["category_id"]], a["iscrowd"], a.get("segmentation"), a["bbox"]))
    del J; return A
def cover(args):
    """per image: coverage (GRID x GRID, float16) of each present class's union mask, and of crowd regions. polygons scaled to SxS."""
    anns, w, h = args; sx, sy = S / w, S / h; out = {}; nbox = 0
    for cl, crowd, seg, bb in anns:
        key = -1 if crowd else cl
        im = out.get(key)
        if im is None: im = out[key] = Image.new("L", (S, S), 0)
        dr = ImageDraw.Draw(im)
        if isinstance(seg, list) and seg:
            for poly in seg:
                if len(poly) >= 6: dr.polygon([(poly[i] * sx, poly[i + 1] * sy) for i in range(0, len(poly), 2)], fill=255)
        else:                                                                     # RLE (crowd) or missing polygon: use the box
            x, y, bw, bh = bb; dr.rectangle([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy], fill=255); nbox += (not crowd)
    res = {k: (np.asarray(v, np.float32) / 255).reshape(GRID, CELL, GRID, CELL).mean((1, 3)).astype(np.float16) for k, v in out.items()}
    return res, nbox
with guard("masks"):
    t0 = time.time(); COV = {}
    for sp, ids, wh in [("val2014", M["val_image_id"], M["val_wh"]), ("train2014", M["train_image_id"], M["train_wh"])]:
        A = load_ann(sp, ids)
        with Pool(min(8, os.cpu_count() or 1)) as pool: r = pool.map(cover, [(A[i], *wh[i]) for i in range(len(ids))], chunksize=64)
        COV[sp] = [x[0] for x in r]; RES["checks"][f"{sp}_box_fallback_objects"] = int(sum(x[1] for x in r)); del A
        print(sp, "masks done", len(r), f"({time.time() - t0:.0f}s)", "box fallbacks:", RES["checks"][f"{sp}_box_fallback_objects"], flush=True)
    # consistency: every positive label has a mask, and the mask area (rescaled to original pixels) is close to COCO's area for single objects
    miss = sum(1 for i in range(NV) for c_ in np.where(Yv[i])[0] if c_ not in COV["val2014"][i]); RES["checks"]["val_pos_without_mask"] = miss; print("val positives without mask:", miss)
def label_map(cv):
    """M4 labels per patch: class with >= 50% coverage; background (C) if no mask touches the patch; -1 = ignored."""
    lab = np.full((GRID, GRID), C, np.int16); best = np.zeros((GRID, GRID), np.float32); anyc = np.zeros((GRID, GRID), np.float32)
    for k, m in cv.items():
        m = m.astype(np.float32); anyc = np.maximum(anyc, m)
        if k >= 0: upd = m > best; lab[upd] = k; best[upd] = m[upd]
    lab[(best < 0.5) & (anyc > 0)] = -1; lab[(cv.get(-1, np.zeros((GRID, GRID))).astype(np.float32) > 0)] = -1
    return lab.reshape(-1)
# ---------------- refit G and L as NB4 seed 0 ----------------
with guard("fit_G_L"):
    perm = np.random.RandomState(1000).permutation(N); nh = int(round(0.2 * N)); hold, fit = np.sort(perm[:nh]), np.sort(perm[nh:])
    def ridge(X, Y, r):
        mu = X.mean(0); Xc = X - mu; G = Xc.T @ Xc; yb = Y.mean(0)
        W = torch.linalg.solve(G + r * torch.trace(G) / X.shape[1] * torch.eye(X.shape[1], dtype=X.dtype, device=dv), Xc.T @ (Y - yb)); return mu, W, yb
    Yt = torch.tensor(Ytr, dtype=torch.float64, device=dv)
    gm, gW, gy = ridge(Xtr[fit], Yt[fit], PRM["G_lam"]); gpred = lambda X: ((X - gm) @ gW + gy).cpu().numpy()
    # L: positive-only patch readout W = (S_T + eps I)^-1 (mu_c+ - mu), statistics over the patches of the fit images; M4 Gram shares the stream
    sp_ = torch.zeros(D, dtype=torch.float64, device=dv); spp = torch.zeros(D, D, dtype=torch.float64, device=dv); cps = torch.zeros(C, D, dtype=torch.float64, device=dv)
    xx4 = torch.zeros(D, D, dtype=torch.float64, device=dv); sx4 = torch.zeros(D, dtype=torch.float64, device=dv); xy4 = torch.zeros(D, C + 1, dtype=torch.float64, device=dv); n4 = 0; cnt4 = np.zeros(C + 1)
    isfit = np.zeros(N, bool); isfit[fit] = True; B = 64 if not DRYRUN else 8
    for a in range(0, N, B):
        x = torch.tensor(np.asarray(Ptr[a:a + B], dtype=np.float32), device=dv).double()                      # b x NP x D
        f = torch.tensor(isfit[a:a + B], device=dv)
        xf = x[f].reshape(-1, D); sp_ += xf.sum(0); spp += xf.T @ xf
        cps += torch.tensor(Ytr[a:a + B][isfit[a:a + B]], dtype=torch.float64, device=dv).T @ x[f].sum(1)
        lab = torch.tensor(np.stack([label_map(COV["train2014"][i]) for i in range(a, min(a + B, N))]), device=dv).reshape(-1).long(); keep = lab >= 0
        xa = x.reshape(-1, D)[keep]; la = lab[keep]; oh = torch.zeros(len(la), C + 1, dtype=torch.float64, device=dv); oh[torch.arange(len(la)), la] = 1
        xx4 += xa.T @ xa; sx4 += xa.sum(0); xy4 += xa.T @ oh; n4 += len(la); cnt4 += np.bincount(la.cpu().numpy(), minlength=C + 1)
    nP = len(fit) * NP; mu = sp_ / nP; ST = spp / nP - torch.outer(mu, mu); cn = torch.tensor(Ytr[fit].sum(0), dtype=torch.float64, device=dv)
    WL = torch.linalg.solve(ST + PRM["L_eps"] * torch.trace(ST) / D * torch.eye(D, dtype=torch.float64, device=dv), (cps / (NP * cn.clamp(min=1))[:, None] - mu).T).float()
    def lscore(Pm, rows, k):
        o = []
        for a in range(0, len(rows), 256):
            x = torch.tensor(np.asarray(Pm[rows[a:a + 256]], dtype=np.float32), device=dv); o.append((x @ WL).topk(k, dim=1).values.mean(1).cpu().numpy())
        return np.concatenate(o)
    K = int(PRM["L_k"]); gh, lh = gpred(Xtr[hold]), lscore(Ptr, hold, K); gv, lv = gpred(Xv), lscore(Pv, np.arange(NV), K)
    zG = (gv - gh.mean(0)) / (gh.std(0) + 1e-8); zL = (lv - lh.mean(0)) / (lh.std(0) + 1e-8)
    sys.path.insert(0, WORK); from lib_nb2 import mAP
    RES["checks"]["val_mAP_G_L_U4b0"] = [mAP(gv, Yv), mAP(lv, Yv), mAP(np.maximum(zG, zL + PRM.get("U4_b", 0.0)), Yv)]
    print("refit seed 0, old val mAP: G %.2f  L %.2f  U4 %.2f" % tuple(RES["checks"]["val_mAP_G_L_U4b0"]), "(compare NB4 (2), (4), U4 seed 0)")
assert "fit_G_L" not in FAILED, "fit failed: stop"
# ---------------- M1 ----------------
with guard("M1"):
    Dfull = int(P["W"].shape[0]); clsm = np.load(f"{F}/train_cls.npy", mmap_mode="r").astype(np.float32).mean(0)
    cp = torch.tensor((np.load(f"{F}/val_cls.npy").astype(np.float32) - clsm) @ P["W"].astype(np.float32), device=dv)   # CLS centred, projected with the patch PCA
    pm = torch.tensor(np.asarray(Ptr[:min(N, 200)], dtype=np.float32).reshape(-1, D).mean(0), device=dv)             # residual patch mean in PCA space (~0)
    cos = []
    for a in range(0, NV, 256):
        x = torch.tensor(np.asarray(Pv[a:a + 256], dtype=np.float32), device=dv) - pm
        cos.append(torch.nn.functional.cosine_similarity(x, cp[a:a + 256, None, :], dim=2).mean(1).cpu().numpy())
    cos = np.concatenate(cos); ev = P["eigvals"].astype(np.float64); frac = float(ev[:D].sum() / ev.sum())
    RES["M1"] = {"mean": float(cos.mean()), "sd_images": float(cos.std()), "median": float(np.median(cos)), "pca_var_kept": frac,
                 "note": "cosine in the 256-d patch PCA space (CLS centred with its train mean and projected with the patch PCA)"}
    print("M1 mean cos(patch, CLS) = %.4f (SD over images %.4f); patch PCA keeps %.1f%% of patch variance" % (cos.mean(), cos.std(), 100 * frac))
# ---------------- M2 ----------------
with guard("M2"):
    from scipy.stats import spearmanr
    pos, neg = Yv, ~Yv; r = {}
    for nm, m in [("positive", pos), ("negative", neg)]:
        a, b = zG[m], zL[m]; r[nm] = {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b).correlation), "n_pairs": int(m.sum())}
    RES["M2"] = r; print("M2 corr(z(G), z(L)):", r)
# ---------------- M3 ----------------
with guard("M3"):
    rows = []
    for a in range(0, NV, 256):
        x = torch.tensor(np.asarray(Pv[a:a + 256], dtype=np.float32), device=dv); arg = (x @ WL).argmax(1).cpu().numpy()   # b x C: best patch per class
        for i in range(a, min(a + 256, NV)):
            for c_ in np.where(Yv[i])[0]:
                cv = COV["val2014"][i].get(int(c_))
                if cv is None: continue
                cv = cv.astype(np.float32).reshape(-1); j = arg[i - a, c_]
                rows.append((size_group(M["val_maxarea"][i, c_]), cv[j] >= 0.5, cv[j] > 0, float((cv >= 0.5).mean()), float((cv > 0).mean())))
    R3 = {}
    for g in GR + ["all"]:
        s = [x for x in rows if g == "all" or x[0] == g]
        R3[g] = {"n_pairs": len(s), "hit50": float(np.mean([x[1] for x in s])), "chance50": float(np.mean([x[3] for x in s])),
                 "hit_any": float(np.mean([x[2] for x in s])), "chance_any": float(np.mean([x[4] for x in s]))}
    RES["M3"] = R3
    for g, v in R3.items(): print(f"M3 {g:12s} n={v['n_pairs']:6d}  hit(>=50% covered) {100 * v['hit50']:5.1f}% vs chance {100 * v['chance50']:5.1f}% | hit(any overlap) {100 * v['hit_any']:5.1f}% vs chance {100 * v['chance_any']:5.1f}%")
# ---------------- M4 ----------------
with guard("M4"):
    m4 = sx4 / n4; Gc = xx4 - n4 * torch.outer(m4, m4); yb4 = torch.tensor(cnt4 / n4, device=dv); XtY = xy4 - n4 * torch.outer(m4, yb4)
    W4 = torch.linalg.solve(Gc + 1e-3 * torch.trace(Gc) / D * torch.eye(D, dtype=torch.float64, device=dv), XtY).float(); m4f = m4.float()
    RES["M4_train"] = {"n_patches": int(n4), "background_frac": float(cnt4[C] / n4), "lambda_rel": 1e-3}
    hit = {g: [0, 0] for g in GR + ["object_all", "background"]}; percls = np.zeros((C + 1, 2))
    for a in range(0, NV, 256):
        x = torch.tensor(np.asarray(Pv[a:a + 256], dtype=np.float32), device=dv).reshape(-1, D); pr = ((x - m4f) @ W4).argmax(1).cpu().numpy()
        lab = np.concatenate([label_map(COV["val2014"][i]) for i in range(a, min(a + 256, NV))])
        ar = np.concatenate([np.append(M["val_maxarea"][i], 0)[np.where(label_map(COV["val2014"][i]) >= 0, label_map(COV["val2014"][i]), C)] for i in range(a, min(a + 256, NV))])
        sz = np.where(ar < 32 ** 2, "area_small", np.where(ar < 96 ** 2, "area_medium", "area_large"))
        ok = pr == lab; v = lab >= 0
        np.add.at(percls[:, 0], lab[v], ok[v]); np.add.at(percls[:, 1], lab[v], 1)
        bg = lab == C; hit["background"][0] += int(ok[bg].sum()); hit["background"][1] += int(bg.sum())
        ob = v & ~bg; hit["object_all"][0] += int(ok[ob].sum()); hit["object_all"][1] += int(ob.sum())
        for g in GR: m_ = ob & (sz == g); hit[g][0] += int(ok[m_].sum()); hit[g][1] += int(m_.sum())
    pc = percls[:, 0] / np.maximum(percls[:, 1], 1)
    RES["M4"] = {g: {"acc": h[0] / max(h[1], 1), "n_patches": h[1]} for g, h in hit.items()}; RES["M4"]["mean_class_acc_objects"] = float(pc[:C][percls[:C, 1] > 0].mean())
    for g, v in RES["M4"].items(): print("M4", g, v)
# ---------------- illustrations ----------------
with guard("figures"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    OD = f"{WORK}/m14_maps_{BACKBONE}"; os.makedirs(OD, exist_ok=True); rs = np.random.RandomState(0); pick = rs.choice(NV, 30 if not DRYRUN else 3, replace=False)
    names = M["class_names"]
    for i in pick:
        c_ = int(M["val_largest_cls"][i]); fn = str(M["val_files"][i]); x = torch.tensor(np.asarray(Pv[i], dtype=np.float32), device=dv)
        sm = (x @ WL[:, c_]).cpu().numpy().reshape(GRID, GRID)
        try: im = Image.open(fn if os.path.exists(fn) else find(os.path.basename(fn))).convert("RGB").resize((S, S))
        except Exception: im = Image.new("RGB", (S, S))
        fig, ax = plt.subplots(1, 2, figsize=(8, 4)); ax[0].imshow(im); ax[0].set_title(f"{os.path.basename(fn)}"); ax[1].imshow(im); ax[1].imshow(sm, cmap="jet", alpha=0.5, extent=(0, S, S, 0))
        cv = COV["val2014"][i].get(c_)
        if cv is not None: ax[1].contour(np.kron(cv.astype(np.float32), np.ones((CELL, CELL))) >= 0.5, levels=[0.5], colors="w", linewidths=1)
        ax[1].set_title(f"L score: {names[c_]} ({BACKBONE})"); [a_.axis("off") for a_ in ax]; fig.tight_layout(); fig.savefig(f"{OD}/{i:05d}_{names[c_].replace(' ', '_')}.png", dpi=80); plt.close(fig)
    print("saved", len(pick), "maps to", OD)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
