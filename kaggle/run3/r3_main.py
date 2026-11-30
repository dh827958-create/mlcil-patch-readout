# RUN 3: second dataset, Objects365 v2 val (boxes), non-continual, algorithm of NB4 unchanged. One notebook per backbone, 2 GPUs.
# 20,000 learning images (20% fixed holdout) + 10,000 evaluation images (shared lists, embedded, checksum printed).
# Stretch to 448x448, frozen backbone. PCA-256 fitted on patches of 2,000 learning images (as NB1). Each image through the backbone ONCE:
# CLS + mean patch of every image, unnormalised train statistics (holdout / non-holdout), PCA patches (fp16) only of holdout and evaluation images.
# G = closed-form ridge on [CLS, mean patch]; L = (S_T + eps I)^-1 (mu_c+ - mu), image score = top-1 patch (k = 1, as the prompt fixes);
# lambda, eps, b, alpha chosen on the holdout with models that did not see it (NB4 grids), then refit on all 20,000.
import os, sys, json, time, glob, subprocess, threading, traceback, hashlib, base64, io, shutil
import numpy as np
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"; WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); os.chdir(WORK); sys.path.insert(0, WORK)
if not DRYRUN: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
import torch, timm, pandas as pd
from lib_nb2 import Ridge, mAP
T0 = time.time(); dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
RES = {"backbone": BACKBONE, "model": MODEL, "fp32": FP32, "commit": COMMIT, "dryrun": DRYRUN, "versions": {"torch": torch.__version__, "timm": timm.__version__},
       "checks": {}, "timings": {}, "workers": {}, "failed": [], "notes": [], "predictions": {}, "selected": {}}
FAILED = RES["failed"]
def save_res(): json.dump(RES, open(f"{WORK}/results_run3_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save_res(); return et is not None and et is not KeyboardInterrupt
# ---------- lists ----------
LB = base64.b64decode(LISTS_B64); RES["lists_sha256"] = hashlib.sha256(LB).hexdigest(); print("LISTS sha256", RES["lists_sha256"]); assert RES["lists_sha256"] == LISTS_SHA256
L = dict(np.load(io.BytesIO(LB)))
if "file_learn" not in L:   # slim lists (ids only): labels, box-area ratios, largest class and file names rebuilt from the dataset json (same code as make_lists_o365.py)
    JF = sorted(glob.glob(f"{INPUT}/**/zhiyuan_objv2_val.json", recursive=True) or glob.glob(f"{INPUT}/**/instances_train2014.json", recursive=True))[0]
    J = json.load(open(JF)); cats = sorted(J["categories"], key=lambda c: c["id"]); cid = {c["id"]: i for i, c in enumerate(cats)}; Cc = len(cats)
    ims = {im["id"]: im for im in J["images"]}; boxes = {}
    for a in J["annotations"]:
        if a.get("iscrowd", 0): continue
        boxes.setdefault(a["image_id"], []).append((cid[a["category_id"]], float(a["bbox"][2]) * float(a["bbox"][3])))
    L["class_names"] = np.array([c["name"] for c in cats])
    for k, ids in [("learn", L["learn_ids"]), ("eval", L["eval_ids"])]:
        n = len(ids); Y = np.zeros((n, Cc), bool); R = np.zeros((n, Cc), np.float32); big = np.full(n, -1, np.int16); nobj = np.zeros(n, np.int16)
        for r, i in enumerate(ids):
            im = ims[int(i)]; area = float(im["width"]) * float(im["height"]); best = -1
            for c, a in boxes[int(i)]:
                Y[r, c] = True; R[r, c] = max(R[r, c], a / area); nobj[r] += 1
                if a > best: best = a; big[r] = c
        L[f"{k}_labels_packed"] = np.packbits(Y, axis=1); r_, c_ = np.nonzero(Y); L[f"{k}_ratio_rc"] = np.stack([r_, c_]).astype(np.int32); L[f"{k}_ratio_v"] = R[r_, c_]
        L[f"{k}_largest"] = big; L[f"{k}_nobj"] = nobj; L[f"file_{k}"] = np.array([ims[int(i)]["file_name"].split("/")[-1] for i in ids])
    print("metadata rebuilt from", JF); del J, ims, boxes
C = len(L["class_names"])
for k in ["learn_ids", "eval_ids", "hold_ids"]: RES[f"{k}_sha256"] = hashlib.sha256(np.ascontiguousarray(L[k]).tobytes()).hexdigest(); print(k, len(L[k]), RES[f"{k}_sha256"])
def lab(k): return np.unpackbits(L[f"{k}_labels_packed"], axis=1)[:, :C].astype(bool)
def ratio(k, n):
    R = np.zeros((n, C), np.float32); rc = L[f"{k}_ratio_rc"]; R[rc[0], rc[1]] = L[f"{k}_ratio_v"]; return R
YL, YE = lab("learn"), lab("eval"); RE = ratio("eval", len(YE)); BIG = L["eval_largest"].astype(int)
LEARN, EVAL = L["learn_ids"], L["eval_ids"]; HOLD = np.isin(LEARN, L["hold_ids"])
with guard("files"):
    idx = {}
    for p in glob.glob(f"{INPUT}/**/*.jpg", recursive=True): idx.setdefault(os.path.basename(p), p)
    FL = [idx[f] for f in L["file_learn"]]; FE = [idx[f] for f in L["file_eval"]]; print("images indexed", len(idx), "| learning", len(FL), "evaluation", len(FE))
assert "files" not in FAILED, "image files missing: stop"
WORKER = f"{WORK}/worker_nb1.py"; NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
NPI = (IMG_SIZE // PATCH) ** 2
def run(mode, jobs_by_gpu, tag):
    procs, jobs = [], []
    for g, extra in jobs_by_gpu.items():
        job = dict(mode=mode, model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"{tag}:g{g}", out=f"{WORK}/_out_{tag}_{g}" + (".npz" if mode == "pcafit" else ".json"), row0=0, **extra)
        jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); jobs.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pr = subprocess.Popen([sys.executable, WORKER, jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    rcs = [pr.wait() for pr in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"{tag}: worker rc {rcs}"
    for j in jobs: RES["workers"][j["tag"]] = json.load(open(j["out"] + ".stats.json"))
    return jobs
with guard("selfcheck"):
    fl = f"{WORK}/_files_check.json"; json.dump(FL[:16], open(fl, "w")); j = run("check", {0: dict(files=fl)}, "check")[0]; ck = json.load(open(j["out"]))
    ck["pass"] = ck["fp16_vs_fp32_cls_cos_min"] > 0.995 and ck["gpu_vs_pil_preproc_cls_cos_min"] > 0.98 and ck["n_patches"] == NPI; RES["checks"]["selfcheck"] = ck; print("selfcheck", ck); assert ck["pass"]
assert "selfcheck" not in FAILED, "self-check failed: stop"
with guard("pca_fit"):   # as NB1: patches of 2,000 learning images (RandomState(1)), covariance in fp64, top 256 eigenvectors
    fit_rows = np.sort(np.random.RandomState(1).permutation(len(FL))[:2000 if not DRYRUN else 20]); half = np.array_split(fit_rows, 2); jobs = {}
    for g, h in enumerate(half): fl = f"{WORK}/_files_pca_{g}.json"; json.dump([FL[i] for i in h], open(fl, "w")); jobs[g] = dict(files=fl)
    js = run("pcafit", jobs, "pcafit"); parts = [np.load(j["out"]) for j in js]
    n = sum(int(p["n"]) for p in parts); s = sum(p["s"] for p in parts); xtx = sum(p["xtx"] for p in parts); mu = s / n; Cv = xtx / n - np.outer(mu, mu)
    ev, V = np.linalg.eigh(Cv); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]; PD = min(PCA_DIM, V.shape[1])
    np.savez(f"{WORK}/pca.npz", mu=mu.astype(np.float32), W=V[:, :PD].astype(np.float32), eigvals=ev, fit_rows=fit_rows, n_patches=n)
    RES["checks"]["pca"] = {"n_patches": int(n), "explained_var_ratio": float(ev[:PD].sum() / ev.sum())}; print("PCA", RES["checks"]["pca"])
with guard("disk_estimate"):
    keep = int(HOLD.sum()) + len(FE); need = keep * NPI * PD * 2 + (len(FL) + len(FE)) * 2 * ck["dim"] * 2 * 2 + len(FL) * PD * 8
    RES["checks"]["disk"] = {"need_GB": round(need / 1e9, 2), "free_GB": round(shutil.disk_usage(WORK).free / 1e9, 2)}; print(RES["checks"]["disk"]); assert need < 18e9
assert "disk_estimate" not in FAILED and "pca_fit" not in FAILED, "stop"
def part_job(g, sl, outdir):
    ml = (LEARN % 2) == g; me = (EVAL % 2) == g; fl_ = [f for f, m in zip(FL, ml) if m] + [f for f, m in zip(FE, me) if m]
    split = ["train"] * int(ml.sum()) + ["val"] * int(me.sum()); keep_ = np.concatenate([HOLD[ml], np.ones(int(me.sum()), bool)])
    bm = np.stack([HOLD[ml], ~HOLD[ml]], 1); y = YL[ml].astype(np.uint8)
    fl_ = fl_[sl]; split = split[sl]; keep_ = keep_[sl]; ntr = sum(1 for x in split if x == "train")
    f1 = f"{WORK}/_files_{g}.json"; json.dump(fl_, open(f1, "w")); np.save(f"{WORK}/_keep_{g}.npy", keep_); np.save(f"{WORK}/_bm_{g}.npy", bm[:ntr]); np.save(f"{WORK}/_y_{g}.npy", y[:ntr])
    return dict(files=f1, split_of=split, keep=f"{WORK}/_keep_{g}.npy", blocks=f"{WORK}/_bm_{g}.npy", labels=f"{WORK}/_y_{g}.npy", block_names=["one|hold", "one|nonhold"], pca=f"{WORK}/pca.npz", outdir=outdir), (LEARN[ml], EVAL[me])
with guard("pilot"):   # 300 images (150 per GPU) through the same pipeline into a scratch dir
    run("part", {g: part_job(g, slice(0, 150 if not DRYRUN else 6), f"{WORK}/_pilot/g{g}")[0] for g in [0, 1]}, "pilot")
    RES["checks"]["pilot"] = {k: {"img_s": v["images"] / max(v["seconds"], 1e-9), "nonfinite": v["nonfinite_fp16"], "abs_over_65000": v["abs_over_65000"]} for k, v in RES["workers"].items() if k.startswith("pilot")}
    print("pilot", RES["checks"]["pilot"]); shutil.rmtree(f"{WORK}/_pilot"); assert all(v["nonfinite"] == 0 for v in RES["checks"]["pilot"].values())
assert "pilot" not in FAILED, "pilot failed: stop"
with guard("extract"):
    J = {g: part_job(g, slice(None), f"{WORK}/p{g}") for g in [0, 1]}; run("part", {g: J[g][0] for g in J}, "part")
    for g, (_, (li, ei)) in J.items(): np.save(f"{WORK}/p{g}/ids_train.npy", li); np.save(f"{WORK}/p{g}/ids_val.npy", ei); np.save(f"{WORK}/p{g}/ids_patch_train.npy", li[HOLD[(LEARN % 2) == g]])
assert "extract" not in FAILED, "extraction failed: stop"
# ---------- assemble (sorted-id order) ----------
with guard("assemble"):
    def gather(sp, key, ref):
        ids = np.concatenate([np.load(f"{WORK}/p{g}/ids_{sp}.npy") for g in [0, 1]]); a = np.concatenate([np.load(f"{WORK}/p{g}/{key}_{sp}.npy") for g in [0, 1]])
        o = np.argsort(ids, kind="stable"); assert (ids[o] == ref).all(); return a[o]
    FT = np.concatenate([gather("train", "cls", LEARN), gather("train", "mp", LEARN)], 1); FV = np.concatenate([gather("val", "cls", EVAL), gather("val", "mp", EVAL)], 1)
    PS = gather("train", "ps", LEARN); BS = {}
    for g in [0, 1]:
        z = np.load(f"{WORK}/p{g}/blocks.npz")
        for b in ["one|hold", "one|nonhold"]: BS[b] = BS.get(b, 0) + z[f"{b}|spp"].astype(np.float64)
    def patches(sp, ids_ref):
        pos = {int(i): r for r, i in enumerate(ids_ref)}; out = np.zeros((len(ids_ref), NPI, PD), np.float16); have = np.zeros(len(ids_ref), bool)
        for g in [0, 1]:
            ids = np.load(f"{WORK}/p{g}/ids_patch_train.npy") if sp == "train" else np.load(f"{WORK}/p{g}/ids_val.npy")
            r = np.array([pos[int(i)] for i in ids]); out[r] = np.load(f"{WORK}/p{g}/patch_{sp}.npy"); have[r] = True
        assert have.all(); return out
    PH = patches("train", LEARN[HOLD]); PE = patches("val", EVAL)
    assert np.isfinite(FT.astype(np.float32)).all() and np.isfinite(FV.astype(np.float32)).all(); print("features", FT.shape, FV.shape, "patches", PH.shape, PE.shape)
assert "assemble" not in FAILED, "stop"
# ---------- NB4 (non-continual), k = 1 ----------
R_LAM = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]; R_EPS = R_LAM; RP_DIMS = [2048, 10000] if not DRYRUN else [64, 256]; K = 1
B_GRID = [round(x, 2) for x in np.arange(-5, 5.001, 0.25)]; A_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
def lscore(P, W):
    o = []; Wt = W.to(dv)
    for a in range(0, len(P), 256): o.append((torch.from_numpy(P[a:a + 256]).to(dv).float() @ Wt).topk(K, dim=1).values.mean(1).cpu().numpy())
    return np.concatenate(o)
with guard("fit"):
    H = np.where(HOLD)[0]; Fi = np.where(~HOLD)[0]; labs = YL.astype(np.uint8); Yt = torch.tensor(YL, dtype=torch.float32, device=dv)
    X = torch.tensor(FT[:, :FT.shape[1] // 2], dtype=torch.float32, device=dv); MP = torch.tensor(FT[:, FT.shape[1] // 2:], dtype=torch.float32, device=dv)
    Xe = torch.tensor(FV[:, :FV.shape[1] // 2], dtype=torch.float32, device=dv); MPe = torch.tensor(FV[:, FV.shape[1] // 2:], dtype=torch.float32, device=dv)
    RP = {}; HS = {}; VS = {}
    def feat(v, x, mp):
        if v == "1_cls": return x
        if v == "2_cls+meanpatch": return torch.cat([x, mp], 1)
        m = int(v[4:])
        if v not in RP: gg = torch.Generator(device=dv).manual_seed(0 * 100003 + m); RP[v] = torch.randn(x.shape[1], m, generator=gg, device=dv)
        return torch.relu(x @ RP[v])
    for v in ["1_cls"] + [f"1_rp{m}" for m in RP_DIMS] + ["2_cls+meanpatch"]:
        Ft = feat(v, X, MP); dt = torch.float64 if Ft.shape[1] <= 2048 else torch.float32
        rr = Ridge(Ft[Fi], Yt[Fi], dt); g = {r: mAP(rr.predict(Ft[H], rr.W(r)).cpu().numpy(), labs[H]) for r in R_LAM}; rb = max(g, key=g.get)
        HS[v] = rr.predict(Ft[H], rr.W(rb)).cpu().numpy(); del rr; rf = Ridge(Ft, Yt, dt); VS[v] = rf.predict(feat(v, Xe, MPe), rf.W(rb)).cpu().numpy(); del rf, Ft
        RES["selected"][v] = {"r_lam": rb, "hold_mAP": g[rb]}; print(f"{v}: r={rb} hold mAP {g[rb]:.2f}", flush=True)
        if dv.type == "cuda": torch.cuda.empty_cache()
    NPI_ = NPI
    def readout(Gm, psr, Yr, n_img, r):
        nP = n_img * NPI_; Gt = torch.tensor(Gm, device=dv); ps = torch.tensor(psr, device=dv); mu = ps.sum(0) / nP; S = Gt / nP - torch.outer(mu, mu); d = S.shape[0]
        Yd = torch.tensor(Yr, dtype=torch.float64, device=dv); nc = Yd.sum(0); muc = (Yd.T @ ps) / (NPI_ * nc.clamp(min=1))[:, None]
        return torch.linalg.solve(S + r * torch.trace(S) / d * torch.eye(d, dtype=S.dtype, device=dv), (muc - mu).T).float()
    cand = {}; hsc = {}
    for r in R_EPS:
        W = readout(BS["one|nonhold"], PS[Fi], YL[Fi], len(Fi), r); hsc[r] = lscore(PH, W); cand[r] = mAP(hsc[r], labs[H])
    re = max(cand, key=cand.get); HS["4"] = hsc[re]; VS["4"] = lscore(PE, readout(BS["one|hold"] + BS["one|nonhold"], PS, YL, len(LEARN), re))
    RES["selected"]["4"] = {"r_eps": re, "k": K, "hold_mAP": cand[re], "grid": cand}; print(f"(4): eps={re} k={K} hold mAP {cand[re]:.2f}")
    zs = {n: (HS[n].mean(0), HS[n].std(0) + 1e-8) for n in ["2_cls+meanpatch", "4"]}
    zGh = (HS["2_cls+meanpatch"] - zs["2_cls+meanpatch"][0]) / zs["2_cls+meanpatch"][1]; zLh = (HS["4"] - zs["4"][0]) / zs["4"][1]; Yh = labs[H]
    gb = {b: mAP(np.maximum(zGh, zLh + b), Yh) for b in B_GRID}; bb = max(gb, key=gb.get); ga = {a: mAP(zGh + a * zLh, Yh) for a in A_GRID}; aS = max(ga, key=ga.get)
    RES["selected"]["U4_b"] = bb; RES["selected"]["S_alpha"] = aS; print("U4 b", bb, "S alpha", aS)
    zG = (VS["2_cls+meanpatch"] - zs["2_cls+meanpatch"][0]) / zs["2_cls+meanpatch"][1]; zL = (VS["4"] - zs["4"][0]) / zs["4"][1]
    SC = {"(1) CLS ridge": VS["1_cls"], **{f"(1) {v}": VS[v] for v in VS if v.startswith("1_rp")}, "(2) G": VS["2_cls+meanpatch"], "(4) L": VS["4"], "S": zG + aS * zL, "U4": np.maximum(zG, zL + bb)}
    np.savez_compressed(f"{WORK}/run3_{BACKBONE}_eval_z.npz", z_G=zG.astype(np.float16), z_L=zL.astype(np.float16), image_id=EVAL, class_names=L["class_names"])
assert "fit" not in FAILED, "stop"
# ---------- evaluation (evaluation set; classes with >= 20 positive images) ----------
GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
with guard("evaluate"):
    COLS = np.where(YE.sum(0) >= globals().get("MINPOS", 20))[0]; RES["n_classes_evaluated"] = int(len(COLS)); print("classes with >= 20 positive evaluation images:", len(COLS), "of", C)
    Y = YE[:, COLS]; Rr = RE[:, COLS]; neg = ~Y
    M = {"area_small": neg | (Y & (Rr < 0.0033)), "area_medium": neg | (Y & (Rr >= 0.0033) & (Rr < 0.03)), "area_large": neg | (Y & (Rr >= 0.03)),
         "not_largest": neg | (Y & (BIG[:, None] != COLS[None])), "all": np.ones_like(Y)}
    def ap_gpu(s, y, v):
        o = torch.argsort(-s, dim=0, stable=True); y = torch.gather(y, 0, o); v = torch.gather(v, 0, o); yv = (y & v).float(); nv = (~y & v).float()
        prec = yv.cumsum(0) / v.float().cumsum(0).clamp(min=1); npos = yv.sum(0); nneg = nv.sum(0); ap = (prec * yv).sum(0) / npos.clamp(min=1)
        auc = (yv * (nneg[None] - nv.cumsum(0))).sum(0) / (npos * nneg).clamp(min=1); bad = (npos == 0) | (nneg == 0); ap[bad] = float("nan"); auc[bad] = float("nan"); return ap, auc
    Yt_ = torch.tensor(Y, device=dv); Mt = {g: torch.tensor(m, device=dv) for g, m in M.items()}; St = {m: torch.tensor(s[:, COLS], dtype=torch.float32, device=dv) for m, s in SC.items()}
    rows = []
    for m, s in St.items():
        for g in GR:
            ap, auc = ap_gpu(s, Yt_, Mt[g]); ok = ~torch.isnan(ap); rows.append({"method": m, "group": g, "mAP": float(ap[ok].mean() * 100), "AUROC": float(auc[ok].mean() * 100), "n_classes": int(ok.sum())})
    T = pd.DataFrame(rows); T.to_csv(f"{WORK}/run3_{BACKBONE}_eval.csv", index=False); q = lambda m, g: float(T[(T.method == m) & (T.group == g)]["mAP"].iloc[0])
    for m in SC: print(f"   {m:22s} " + " ".join(f"{g}:{q(m, g):6.2f}" for g in GR) + "  (n classes " + "/".join(str(int(T[(T.method == m) & (T.group == g)]['n_classes'].iloc[0])) for g in GR) + ")")
    pos = Y.sum(); RES["dataset_stats"] = {"mean_objects_per_eval_image": float(L["eval_nobj"].mean()), "mean_objects_per_learn_image": float(L["learn_nobj"].mean()),
        "positive_pairs": int(pos), **{f"share_pairs_{g}": float((Y & (M[g])).sum() / pos) for g in ["area_small", "area_medium", "area_large", "not_largest"]}}
    print("dataset stats", RES["dataset_stats"])
with guard("bootstrap"):
    NB = 1000 if not DRYRUN else 20; gen = torch.Generator(device=dv).manual_seed(0); need = ["(2) G", "S", "U4"]; BT = {m: {g: np.zeros(NB) for g in GR} for m in need}; n = len(Y)
    for b in range(NB):
        i = torch.randint(0, n, (n,), generator=gen, device=dv)
        for g in GR:
            yy, vv = Yt_[i], Mt[g][i]
            for m in need: ap, _ = ap_gpu(St[m][i], yy, vv); ok = ~torch.isnan(ap); BT[m][g][b] = float(ap[ok].mean() * 100)
    CI = []
    for a_, b_ in [("U4", "(2) G"), ("U4", "S")]:
        for g in GR:
            dd = BT[a_][g] - BT[b_][g]; CI.append({"diff": f"{a_} - {b_}", "group": g, "point": q(a_, g) - q(b_, g), "lo": float(np.percentile(dd, 2.5)), "hi": float(np.percentile(dd, 97.5))})
    CI = pd.DataFrame(CI); CI.to_csv(f"{WORK}/run3_{BACKBONE}_bootstrap_ci.csv", index=False); print(CI.round(3).to_string())
with guard("predictions"):
    P = {"O1": ("area_medium", 2.0), "O2": ("not_largest", 1.5), "O3": ("all", 1.0), "O4": ("area_large", -0.7)}
    for k, (g, th) in P.items():
        d_ = q("U4", g) - q("(2) G", g); RES["predictions"][k] = {"diff": d_, "thr": th, "pass": d_ >= th}; print(f"{k}: U4 - G, {g}: {d_:+.2f} (>= {th:+.1f}) -> {'ĐÚNG' if d_ >= th else 'SAI'}")
    d5 = q("U4", "all") - q("S", "all"); RES["predictions"]["O5"] = {"diff": d5, "pass": d5 >= 0}; print(f"O5: U4 - S, all: {d5:+.2f} (>= 0) -> {'ĐÚNG' if d5 >= 0 else 'SAI'}")
    print("small (report only): U4 - G", round(q("U4", "area_small") - q("(2) G", "area_small"), 2))
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["seconds_total"] = round(time.time() - T0, 1); RES["output_GB"] = round(sum(os.path.getsize(f) for f in glob.glob(f"{WORK}/**/*", recursive=True) if os.path.isfile(f)) / 1e9, 2)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"], RES["seconds_total"], "s, output GB", RES["output_GB"])
