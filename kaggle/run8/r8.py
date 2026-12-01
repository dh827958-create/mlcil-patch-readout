# RUN 8: wider patch head L (backbone re-run on a subset; G unchanged). Learning images: the 18k level of P4 (DINOv2-B parts {0, 1}, DINOv3-B part {0});
# DINOv2-B also the 9k level (part {0}). Fixed holdout inside those parts for every selection; NO refit on the holdout (every head, the baseline included).
#  pass 1 (learning images outside the holdout): raw 768-d patch statistics (one set; V0, V1, V2 derived from it) and ReLU random-projection statistics (V3).
#  solve w_c = (S_T + eps I)^-1 (mu_c+ - mu), eps relative (eps * trace / d), NB4 grid.   pass 2 (holdout + test-C): image scores, top-k mean, k in {1, 3}.
#  V0 PCA-256 with the full-run basis; V1 PCA-512 fitted from the pass-1 Gram; V2 raw 768; V3 ReLU(p R_D), D in {4096, 8192}, R_D fixed as Run 7.
#  G (ridge on [CLS, mean patch]) and LP-G of the same level from the stored features, same no-refit protocol; S, U4, S[LP], U4[LP] per variant.
import os, sys, json, glob, time, subprocess, threading, hashlib, gc, resource
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
if os.environ.get("NB2_DRYRUN") != "1": subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)   # as the full-run part notebooks
src = open(f"{W_}/f2_merge.py").read(); exec(src[:src.index("class PatchSet")] + src[src.index("# ============ 2. metadata"): src.index("# ============ 3.")])
r6 = open(f"{W_}/r6_coco.py").read(); exec(r6[r6.index("EPA = 300"): r6.index("XT = FEAT")])           # train(), lp(), ridge_sel(), boot(), tab()
T08 = time.time(); RES.update({"run": 8, "levels": {}, "pass": {}}); RES["predictions"] = {}
def save8(): json.dump(RES, open(f"{WORK}/results_run8_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save8
RPD = [4096, 8192] if not DRYRUN else [64, 128]; D1 = 512 if not DRYRUN else 16; KS = [1, 3]; EPSG = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
VARS = ["V0", "V1", "V2"] + [f"V3-{d}" for d in RPD]; VNAME = {"V0": "PCA-256 (run đầy đủ)", "V1": f"PCA-{D1}", "V2": "gốc 768", **{f"V3-{d}": f"RP-ReLU {d}" for d in RPD}}
NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
NGPU = torch.cuda.device_count() if dv.type == "cuda" else 2
PCA_F = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/pca.npz", recursive=True)); PCA_F = ([x for x in PCA_F if FEATS_HINT in x] or PCA_F)[0]
RES["checks"]["pca_file_sha256"] = hashlib.sha256(open(PCA_F, "rb").read()).hexdigest(); assert RES["checks"]["pca_file_sha256"] == RES["checks"]["pca_sha256"], "PCA basis differs from the full run"
PCA = np.load(PCA_F); HOLD = BLK["one|hold"]; PART = TR % NPARTS
LVL = {"18k": [0, 1], "9k": [0]} if NPARTS == 8 else {"18k": [0]}
P4 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run6_p4_{BACKBONE}.json", recursive=True))[0])); P4K = {"18k": str(len(LVL["18k"])), "9k": "1"}
ROWS = {}
for lv, parts in LVL.items():
    m = np.isin(PART, parts); ROWS[lv] = {"fit": np.where(m & ~HOLD)[0], "hold": np.where(m & HOLD)[0]}
    ref = P4["levels"][P4K[lv]]; assert ref["parts"] == parts and ref["n_train"] == m.sum() and ref["n_hold"] == len(ROWS[lv]["hold"]), (lv, ref["n_train"], m.sum())
    RES["levels"][lv] = {"parts": parts, "n_learn_total": int(m.sum()), "n_fit": len(ROWS[lv]["fit"]), "n_hold": len(ROWS[lv]["hold"])}
print({lv: RES["levels"][lv] for lv in LVL})
def run_workers(script, jobs, tag):
    procs, js = [], []
    for g, extra in jobs.items():
        job = dict(model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"{tag}:g{g}", out=f"{WORK}/_r8_{tag}_{g}", row0=0, **extra)
        if "files" in extra and isinstance(extra["files"], list): fl = f"{WORK}/_files_{tag}_{g}.json"; json.dump(extra["files"], open(fl, "w")); job["files"] = fl
        jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); js.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pr = subprocess.Popen([sys.executable, f"{WORK}/{script}", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    rcs = [pr.wait() for pr in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"{tag}: worker rc {rcs}"
    return js
fn_tr = lambda rows: [fname("train2014", TR[r]) for r in rows]
with guard("selfcheck"):   # same self-check as the full-run part notebooks (GPU decode + resize vs PIL, fp16 vs fp32, token count)
    j = run_workers("worker_nb1.py", {0: dict(mode="check", files=fn_tr(ROWS["18k"]["fit"][:16]))}, "check")[0]; ck = json.load(open(j["out"]))
    ck["pass"] = ck["fp16_vs_fp32_cls_cos_min"] > 0.995 and ck["gpu_vs_pil_preproc_cls_cos_min"] > 0.98; RES["checks"]["selfcheck"] = ck; print("selfcheck", ck); assert ck["pass"]
assert "selfcheck" not in FAILED, "self-check failed: stop"
# ================= pass 1: statistics of the learning images outside the holdout =================
with guard("pass1"):
    t = time.time()
    if NPARTS == 8: P1 = {0: ("p0", ROWS["9k"]["fit"]), 1: ("p1", np.setdiff1d(ROWS["18k"]["fit"], ROWS["9k"]["fit"]))}   # one part per GPU: 9k = part 0, 18k = both
    else: f_ = ROWS["18k"]["fit"]; h_ = (len(f_) + 1) // 2; P1 = {0: ("a", f_[:h_]), 1: ("b", f_[h_:])}
    for g, (nm, rr) in P1.items(): np.save(f"{WORK}/_y1_{g}.npy", Ytr[rr].astype(np.uint8))
    J1 = run_workers("r8_worker.py", {g: dict(mode="stats", files=fn_tr(rr), labels=f"{WORK}/_y1_{g}.npy", rp=RPD) for g, (nm, rr) in P1.items()}, "pass1")
    ST1 = {g: dict(np.load(j["out"] + ".npz")) for g, j in zip(P1, J1)}; RES["pass"]["1"] = {f"g{g}": json.load(open(j["out"] + ".stats.json")) for g, j in zip(P1, J1)}
    cos = []
    for g, (nm, rr) in P1.items():   # CLS of this re-run vs the stored full-run CLS (same images)
        a = ST1[g]["cls"].astype(np.float32); b = FEAT["train"][rr, :a.shape[1]].astype(np.float32)
        cos.append(float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).min()))
    RES["checks"]["pass1_cls_vs_stored_cos_min"] = min(cos); print("CLS re-run vs stored, min cosine:", min(cos)); assert DRYRUN or min(cos) > 0.99, "re-run features differ from the full run: stop"; RES["pass"]["1"]["seconds"] = round(time.time() - t, 1)
    sumst = lambda gs: {k: sum(ST1[g][k].astype(np.float64) for g in gs) for k in ST1[gs[0]] if k != "cls"}
    LST = {"18k": sumst(list(P1))} if NPARTS != 8 else {"9k": sumst([0]), "18k": sumst([0, 1])}
    for lv in LST: assert int(LST[lv]["n"]) == RES["levels"][lv]["n_fit"], lv
    NPI = int(round(float(LST["18k"]["nP"]) / float(LST["18k"]["n"])))
# ================= heads: closed form for every eps =================
with guard("solve"):
    tdev = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=dv)
    def lw(S, dif):   # S: d x d covariance, dif: C x d (mu_c+ - mu); returns d x (len(EPSG) * C), eps-major
        d = S.shape[0]; tr = torch.trace(S); I = torch.eye(d, dtype=S.dtype, device=dv)
        return torch.cat([torch.linalg.solve(S + e * tr / d * I, dif.T) for e in EPSG], 1)
    HEADS = {}; COLS = {}; MUP = {}; PRJ = {}; TSOL = {}
    for lv, st in LST.items():
        nP = float(st["nP"]); mu = tdev(st["sp"]) / nP; Sp = tdev(st["spp"]) / nP - torch.outer(mu, mu); cn = tdev(st["cn"]).clamp(min=1)
        dif = tdev(st["cps"]) / (NPI * cn)[:, None] - mu[None]
        t = time.time(); P0 = tdev(PCA["W"]); HEADS.setdefault("pca0", []).append((lv, "V0", lw(P0.T @ Sp @ P0, dif @ P0))); TSOL[(lv, "V0")] = time.time() - t
        t = time.time(); ev, V = torch.linalg.eigh(Sp); P1_ = V[:, torch.argsort(ev, descending=True)[:D1]]; MUP[f"pca1_{lv}"] = mu; PRJ[f"pca1_{lv}"] = P1_
        HEADS.setdefault(f"pca1_{lv}", []).append((lv, "V1", lw(P1_.T @ Sp @ P1_, dif @ P1_))); TSOL[(lv, "V1")] = time.time() - t
        RES["levels"][lv]["V1_explained_var"] = float(ev.sort(descending=True).values[:D1].sum() / ev.sum())
        t = time.time(); HEADS.setdefault("raw", []).append((lv, "V2", lw(Sp, dif))); TSOL[(lv, "V2")] = time.time() - t
        for d in RPD:
            t = time.time(); mh = tdev(st[f"sh{d}"]) / nP; Sh = tdev(st[f"shh{d}"]) / nP - torch.outer(mh, mh); difh = tdev(st[f"cph{d}"]) / (NPI * cn)[:, None] - mh[None]
            HEADS.setdefault(f"rp{d}", []).append((lv, f"V3-{d}", lw(Sh, difh))); TSOL[(lv, f"V3-{d}")] = time.time() - t; del Sh
            if dv.type == "cuda": torch.cuda.empty_cache()
    MUP["pca0"] = tdev(PCA["mu"]); PRJ["pca0"] = tdev(PCA["W"]); out = {}
    for k, lst in HEADS.items():
        off = 0
        for lv, v, W in lst: COLS[(lv, v)] = (k, off); off += W.shape[1]
        out[f"W_{k}"] = torch.cat([W for _, _, W in lst], 1).float().cpu().numpy()
        if k in PRJ: out[f"mu_{k}"] = MUP[k].float().cpu().numpy(); out[f"P_{k}"] = PRJ[k].float().cpu().numpy()
    np.savez(f"{WORK}/_r8_heads.npz", **out); PRE = list(HEADS); del HEADS, ST1; gc.collect()
    RES["solve_seconds"] = {f"{lv}|{v}": round(x, 2) for (lv, v), x in TSOL.items()}; print("solve", RES["solve_seconds"])
# ================= pass 2: holdout of the 18k level + test-C =================
with guard("pass2"):
    t = time.time(); H18 = ROWS["18k"]["hold"]; files = fn_tr(H18) + [fname("train2014", i) for i in TC]; nh = len(H18); cut = np.array_split(np.arange(len(files)), NGPU)
    J2 = run_workers("r8_worker.py", {g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r8_heads.npz", pre=PRE) for g, c in enumerate(cut)}, "pass2")
    SC2 = {(k, kk): np.concatenate([np.load(f"{j['out']}_{k}_k{kk}.npy") for j in J2]) for k in PRE for kk in KS}
    RES["pass"]["2"] = {f"g{g}": json.load(open(j["out"] + ".stats.json")) for g, j in enumerate(J2)}; RES["pass"]["2"]["seconds"] = round(time.time() - t, 1)
    c2 = np.concatenate([np.load(j["out"] + "_cls.npy") for j in J2]).astype(np.float32); ref = np.concatenate([FEAT["train"][H18], VF["testc"]])[:, :c2.shape[1]].astype(np.float32)
    RES["checks"]["pass2_cls_vs_stored_cos_min"] = float(((c2 * ref).sum(1) / (np.linalg.norm(c2, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min())
    print("pass 2 CLS vs stored, min cosine:", RES["checks"]["pass2_cls_vs_stored_cos_min"])
# ================= selection on the holdout, G / LP-G of the level, unions, tables =================
def zs(h): return (h.mean(0), h.std(0) + 1e-8)
def zz(a, s): return (a - s[0]) / s[1]
def union_sel(hg, hl, Yh):
    a_, b_ = zz(hg, zs(hg)), zz(hl, zs(hl)); gb = {x: mAP(np.maximum(a_, b_ + x), Yh) for x in B_GRID}; ga = {x: mAP(a_ + x * b_, Yh) for x in A_GRID}
    return max(gb, key=gb.get), max(ga, key=ga.get)
SCT = {}
for lv in LVL:
    with guard(f"level_{lv}"):
        t = time.time(); R_ = ROWS[lv]; hpos = np.searchsorted(H18, R_["hold"]); assert (H18[hpos] == R_["hold"]).all(); Yh = Ytr[R_["hold"]].astype(np.uint8); rec = RES["levels"][lv]; rec["selected"] = {}
        Xf, Yf = FEAT["train"][R_["fit"]].astype(np.float32), Ytr[R_["fit"]].astype(np.float32); Xh = FEAT["train"][R_["hold"]].astype(np.float32); XT = VF["testc"].astype(np.float32)
        fg, sg = ridge_sel(Xf, Yf, Xh, Yh, Xf, Yf, grid=R_LAM); fl, sl = lp(Xf, Yf, Xh, Yh, Xf, Yf, f"LP-G {lv}")   # no refit: the fit part only
        HG, TG, HP, TP = fg(Xh), fg(XT), fl(Xh), fl(XT); rec["selected"]["G"] = sg; rec["selected"]["LP-G"] = {k: v for k, v in sl.items() if k != "curves"}; rec["LP_curves"] = sl["curves"]
        S_ = {"G": TG, "LP-G": TP}
        for v in VARS:
            k, off = COLS[(lv, v)]; cand = {}
            for ie, e in enumerate(EPSG):
                for kk in KS: cand[(e, kk)] = mAP(SC2[(k, kk)][hpos][:, off + ie * C: off + (ie + 1) * C], Yh)
            (e, kk) = max(cand, key=cand.get); ie = EPSG.index(e); col = slice(off + ie * C, off + (ie + 1) * C); hl = SC2[(k, kk)][hpos][:, col].astype(np.float64); tl = SC2[(k, kk)][nh:, col].astype(np.float64)
            bU, aS = union_sel(HG, hl, Yh); bP, aP = union_sel(HP, hl, Yh); zl = zs(hl)
            S_[f"L[{v}]"] = tl; S_[f"S[{v}]"] = zz(TG, zs(HG)) + aS * zz(tl, zl); S_[f"U4[{v}]"] = np.maximum(zz(TG, zs(HG)), zz(tl, zl) + bU)
            S_[f"S[LP][{v}]"] = zz(TP, zs(HP)) + aP * zz(tl, zl); S_[f"U4[LP][{v}]"] = np.maximum(zz(TP, zs(HP)), zz(tl, zl) + bP)
            rec["selected"][v] = {"eps": e, "k": kk, "hold_mAP_L": cand[(e, kk)], "S_alpha": aS, "U4_b": bU, "S[LP]_alpha": aP, "U4[LP]_b": bP}
        rec["testc"] = {m: tab(s, EV["testc"]) for m, s in S_.items()}; SCT[lv] = S_
        rec["best_variant_by_holdout_L"] = max(VARS, key=lambda v: rec["selected"][v]["hold_mAP_L"])
        pairs = [(f"{f}[{v}]", f"{f}[V0]") for f in ["L", "S", "U4", "S[LP]"] for v in VARS[1:]]
        rec["ci"] = boot(S_, EV["testc"], pairs); rec["seconds"] = round(time.time() - t, 1)
        rec["V0_vs_P4_L_testc"] = {g: rec["testc"]["L[V0]"][g] - P4["levels"][P4K[lv]]["testc"]["L"][g] for g in GR}
        rec["G_vs_P4_G_testc"] = {g: rec["testc"]["G"][g] - P4["levels"][P4K[lv]]["testc"]["G"][g] for g in GR}
        rec["LP-G_vs_P4_LP-G_testc"] = {g: rec["testc"]["LP-G"][g] - P4["levels"][P4K[lv]]["testc"]["LP-G"][g] for g in GR}
        for m, v_ in rec["testc"].items(): print(f"[{lv}] {m:16s} " + " ".join(f"{g}:{v_[g]:6.2f}" for g in GR), flush=True)
        print(f"[{lv}] V0 - P4 L (test-C):", {g: round(x, 3) for g, x in rec["V0_vs_P4_L_testc"].items()}, "best variant (holdout L):", rec["best_variant_by_holdout_L"]); save8()
with guard("predictions"):
    T = RES["levels"]["18k"]["testc"]; bv = RES["levels"]["18k"]["best_variant_by_holdout_L"]; dl = lambda a, b, g="all": T[a][g] - T[b][g]
    for k, (d, th) in {"E1": (dl("L[V2]", "L[V0]"), 1.0), "E2": (dl(f"L[V3-{RPD[1]}]", "L[V2]"), 0.5), "E3": (dl("L[V2]", "L[V0]", "area_medium"), 1.0),
                       "E4": (dl(f"S[{bv}]", "S[V0]"), 0.5)}.items():
        RES["predictions"][k] = {"diff": d, "thr": th, "pass": bool(d >= th)}; print(k, round(d, 3), "->", "ĐÚNG" if d >= th else "SAI")
    RES["predictions"]["E4"]["best_variant"] = bv
    if "9k" in LVL:
        RES["gain_9k_to_18k"] = {m: {g: RES["levels"]["18k"]["testc"][m][g] - RES["levels"]["9k"]["testc"][m][g] for g in GR} for m in RES["levels"]["18k"]["testc"]}
with guard("cost"):   # time and memory per variant (pass-1 statistics, solve, pass-2 scoring), summed over GPUs
    tm = lambda ps, key: round(sum(v["timing_s"].get(key, 0) for kk, v in RES["pass"][ps].items() if kk.startswith("g")), 1)
    acc_b = {"V0": None, "V1": None, "V2": None, **{f"V3-{d}": 8 * (d * d + d + C * d) for d in RPD}}; base = 8 * (768 * 768 + 768 + C * 768) if not DRYRUN else None
    RES["cost"] = {v: {"pass1_stats_gpu_s": tm("1", "stats_768") if v in ("V0", "V1", "V2") else tm("1", f"stats_rp{v[3:]}"),
                       "pass1_shared_768_stats": v in ("V0", "V1", "V2"), "solve_s": {lv: RES["solve_seconds"][f"{lv}|{v}"] for lv in LVL},
                       "pass2_score_gpu_s": (tm("2", "score_pca0") if v == "V0" else sum(tm("2", f"score_pca1_{lv}") for lv in LVL) if v == "V1" else tm("2", "score_raw") if v == "V2" else tm("2", f"score_rp{v[3:]}")),
                       "accumulator_bytes_per_gpu": acc_b[v] or base} for v in VARS}
    RES["cost"]["backbone_gpu_s"] = {"pass1": tm("1", "backbone"), "pass2": tm("2", "backbone")}
    RES["cost"]["gpu_max_alloc_GB"] = {ps: max(v["gpu_max_alloc_GB"] for kk, v in RES["pass"][ps].items() if kk.startswith("g")) for ps in ("1", "2")}
    print("cost", RES["cost"])
np.savez_compressed(f"{WORK}/run8_{BACKBONE}_testc_L_scores.npz", ids=TC, **{f"{lv}|{m}": s.astype(np.float32) for lv, S_ in SCT.items() for m, s in S_.items() if m.startswith("L[")})
for f in glob.glob(f"{WORK}/_r8_*") + glob.glob(f"{WORK}/_job_*") + glob.glob(f"{WORK}/_files_*") + glob.glob(f"{WORK}/_y1_*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["seconds_run8"] = round(time.time() - T08, 1)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save8(); print("status", RES["status"], RES["seconds_run8"], "s")
