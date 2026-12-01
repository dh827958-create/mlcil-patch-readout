# RUN 9 A (merge): wider patch heads on full COCO (72,081 learning images, fixed holdout, test-C), protocol of the full COCO run (WITH refit).
# Pass 1 = the part notebooks (statistics per part, per B0-C10 first-appearance group, holdout and all). Here: sums over parts; L variants V0 (PCA-256 of the
# full run, derived from the raw 768-d statistics), V2 (raw 768), V3 (ReLU RP 8192); fit-only models (all - holdout) for every eps of the NB4 grid;
# pass 2 + 3 in ONE backbone pass over holdout + test-C (fit-only heads scored on the holdout, refit heads on test-C), k in {1, 3}; eps, k on the holdout.
# G (ridge on [CLS, mean patch], lambda on the holdout as the full run) and LP-G (Run 5 selection, retrained) for S, U4, S[LP], U4[LP] (z, b, alpha on the
# holdout). Incremental dedup (V3) for B0-C10 / B40-C10 = group sums added in task order, compared with the batch (all) accumulator.
import os, sys, json, glob, time, subprocess, threading, gc, resource
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
if os.environ.get("NB2_DRYRUN") != "1": subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
src = open(f"{W_}/f2_merge.py").read(); exec(src[:src.index("class PatchSet")] + src[src.index("# ============ 2. metadata"): src.index("# ============ 3.")])
r6 = open(f"{W_}/r6_coco.py").read(); exec(r6[r6.index("EPA = 300"): r6.index("XT = FEAT")])
T9 = time.time(); RES.update({"run": "9A"}); RES["predictions"] = {}
def save9(): json.dump(RES, open(f"{WORK}/results_run9_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save9; cuda = dv.type == "cuda"; DM = 768 if not DRYRUN else (384 if PATCH == 14 else 192); D3 = 8192 if not DRYRUN else 128; NPI = (IMG_SIZE // PATCH) ** 2; EPSG = R_LAM; KS = [1, 3]
NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
NGPU = torch.cuda.device_count() if cuda else 2; HOLDM = BLK["one|hold"]; H = np.where(HOLDM)[0]; Fi = np.where(~HOLDM)[0]; Yh = Ytr[H].astype(np.uint8)
PCA_F = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/pca.npz", recursive=True)); PCA = np.load(([x for x in PCA_F if FEATS_HINT in x] or PCA_F)[0])
# ================= pass-1 statistics: sums over the parts =================
with guard("load"):
    t = time.time(); SUM = {}; TIMP = {}; PJ = {}
    for f in sorted(glob.glob(f"{INPUT}/**/r9_p*.npz", recursive=True)):
        z = np.load(f); p = int(os.path.basename(f)[4:-4]); ids = np.load(f.replace(f"r9_p{p}.npz", f"r9_ids_p{p}.npy")); assert (ids == TR[(TR % NPARTS) == p]).all(), p
        for k in z.files: SUM[k] = SUM.get(k, 0) + z[k].astype(np.float64)
        del z; gc.collect()
    for f in glob.glob(f"{INPUT}/**/results_run9_part_*_{BACKBONE}.json", recursive=True): PJ.update(json.load(open(f))["workers"])
    assert SUM["all|n"] == len(TR) and SUM["hold|n"] == len(H), (SUM["all|n"], SUM["hold|n"]); assert sum(SUM[f"g{i}|n"] for i in range(8)) == len(TR)
    RES["pass1"] = {"workers": PJ, "parts_found": len(PJ)}; RES["seconds_load"] = round(time.time() - t, 1); print("loaded", {k: SUM[k] for k in ("all|n", "hold|n")}, flush=True)
def stat(kind, sel):
    """mean, covariance, class mean differences of 'raw' or 'rp' features; sel: 'all', 'fit' (all - holdout) or a list of group keys (dedup increments)."""
    s_, S_, n_ = (("s768", "S768") if kind == "raw" else ("sh", "Sh")) + ("nP",)
    if sel == "fit": a = {k: SUM[f"all|{k}"] - SUM[f"hold|{k}"] for k in (s_, S_, n_)}; cs = SUM[f"all|{'c768' if kind == 'raw' else 'ch'}"] - SUM[f"hold|{'c768' if kind == 'raw' else 'ch'}"]; cn = SUM["all|cn"] - SUM["hold|cn"]
    else:
        keys = ["all"] if sel == "all" else sel; a = {k: 0 for k in (s_, S_, n_)}
        for g in keys:
            for k in (s_, S_, n_): a[k] = a[k] + SUM[f"{g}|{k}"]
        cs = SUM[f"all|{'c768' if kind == 'raw' else 'ch'}"]; cn = SUM["all|cn"]
    nP = float(a[n_]); mu = torch.tensor(a[s_] / nP, device=dv); Sg = torch.tensor(a[S_], device=dv) / nP - torch.outer(mu, mu)
    dif = torch.tensor(cs, device=dv) / (NPI * torch.tensor(cn, device=dv).clamp(min=1))[:, None] - mu[None]; return Sg, dif
def lw(S, dif):
    d = S.shape[0]; tr = torch.trace(S); I = torch.eye(d, dtype=S.dtype, device=dv); return torch.cat([torch.linalg.solve(S + e * tr / d * I, dif.T) for e in EPSG], 1)
P0 = torch.tensor(PCA["W"], dtype=torch.float64, device=dv)
def heads(sel):
    t = time.time(); S7, d7 = stat("raw", sel); out = {"pca0": lw(P0.T @ S7 @ P0, d7 @ P0), "raw": lw(S7, d7)}; tm = {"V0+V2": time.time() - t}
    t = time.time(); Sh, dh = stat("rp", sel); out[f"rp{D3}"] = lw(Sh, dh); tm["V3"] = time.time() - t; del Sh; torch.cuda.empty_cache() if cuda else None; return out, tm
VAR = {"L[V0]": "pca0", "L[V2]": "raw", "L[V3-8192]": f"rp{D3}"}
with guard("solve"):
    HF, tf = heads("fit"); HA, ta = heads("all"); B40 = [["g0", "g1", "g2", "g3"]] + [[f"g{i}"] for i in range(4, 8)]; B0 = [[f"g{i}"] for i in range(8)]; INC = {}; tinc = {}
    for pn, tasks in (("B0-C10", B0), ("B40-C10", B40)):
        t = time.time(); acc = []
        for tk in tasks: acc = acc + tk   # incremental order: the statistics of each task's first appearances added after the previous tasks'
        Sh, dh = stat("rp", acc); INC[pn] = lw(Sh, dh); tinc[pn] = time.time() - t; del Sh
    RES["solve_seconds"] = {"fit": tf, "refit": ta, "incremental_V3": tinc}
    RES["accumulator_bytes_per_part_job"] = {k: v.get("accumulator_bytes") for k, v in PJ.items()}
    out = {}
    for k in ("pca0", "raw", f"rp{D3}"):
        cols = [HF[k], HA[k]] + ([INC["B0-C10"], INC["B40-C10"]] if k.startswith("rp") else []); out[f"W_{k}"] = torch.cat(cols, 1).float().cpu().numpy()
    out["mu_pca0"] = PCA["mu"].astype(np.float32); out["P_pca0"] = PCA["W"].astype(np.float32); np.savez(f"{WORK}/_r9_heads.npz", **out)
    Wj = HA[f"rp{D3}"]; RES["incremental_weights_vs_batch"] = {pn: {"max_rel": float((W_ - Wj).abs().max() / Wj.abs().max()), "max_abs": float((W_ - Wj).abs().max())} for pn, W_ in INC.items()}
    print("incremental vs batch weights", RES["incremental_weights_vs_batch"], flush=True); del HF, HA, INC; gc.collect(); torch.cuda.empty_cache() if cuda else None; save9()
# ================= passes 2 + 3: one backbone pass over holdout + test-C =================
with guard("score"):
    t = time.time(); files = [fname("train2014", TR[r]) for r in H] + [fname("train2014", i) for i in TC]; nh = len(H); cut = np.array_split(np.arange(len(files)), NGPU); procs, js = [], []
    for g, c in enumerate(cut):
        fl = f"{WORK}/_r9_files_{g}.json"; json.dump([files[i] for i in c], open(fl, "w"))
        job = dict(mode="score", model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"score:g{g}", out=f"{WORK}/_r9s_{g}", files=fl, heads=f"{WORK}/_r9_heads.npz", pre=list(VAR.values()))
        jf = f"{WORK}/_r9_job_{g}.json"; json.dump(job, open(jf, "w")); js.append(job)
        pr = subprocess.Popen([sys.executable, f"{WORK}/r8_worker.py", jf], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    assert all(pr.wait() == 0 for pr in procs), "score worker failed"; time.sleep(1)
    SC = {(k, kk): np.concatenate([np.load(f"{j['out']}_{k}_k{kk}.npy") for j in js]) for k in VAR.values() for kk in KS}; RES["score_pass"] = {"seconds": round(time.time() - t, 1), "workers": {j["tag"]: json.load(open(j["out"] + ".stats.json")) for j in js}}
    c2 = np.concatenate([np.load(j["out"] + "_cls.npy") for j in js]).astype(np.float32); ref = np.concatenate([FEAT["train"][H], VF["testc"]])[:, :c2.shape[1]].astype(np.float32)
    RES["checks"]["rerun_cls_vs_stored_cos_min"] = float(((c2 * ref).sum(1) / (np.linalg.norm(c2, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min()); print("CLS check", RES["checks"]["rerun_cls_vs_stored_cos_min"], flush=True)
    assert DRYRUN or RES["checks"]["rerun_cls_vs_stored_cos_min"] > 0.99, "re-run features differ from the full run: stop"
# ================= selection, G, LP-G, unions, report =================
blk = lambda M, j: M[:, j * C:(j + 1) * C].astype(np.float64); NE = len(EPSG)
def zs(h): return (h.mean(0), h.std(0) + 1e-8)
def zz(a, s): return (a - s[0]) / s[1]
with guard("select"):
    HL, TL, SEL = {}, {}, {}
    for v, k in VAR.items():
        cand = {(e, kk): mAP(blk(SC[(k, kk)][:nh], i), Yh) for i, e in enumerate(EPSG) for kk in KS}; (e, kk) = max(cand, key=cand.get); i = EPSG.index(e)
        HL[v] = blk(SC[(k, kk)][:nh], i); TL[v] = blk(SC[(k, kk)][nh:], NE + i); SEL[v] = {"eps": e, "k": kk, "hold_mAP": cand[(e, kk)], "eps_at_grid_edge": e in (EPSG[0], EPSG[-1])}
        if k.startswith("rp"):
            for j, pn in enumerate(("B0-C10", "B40-C10")): TL[f"L[V3-8192] incremental {pn}"] = blk(SC[(k, kk)][nh:], (2 + j) * NE + i)
    X = FEAT["train"].astype(np.float32); Yf = Ytr.astype(np.float32); XT = VF["testc"].astype(np.float32)
    rr = Ridge(torch.tensor(X[Fi], device=dv), torch.tensor(Yf[Fi], device=dv)); gg = {r: mAP(rr.predict(torch.tensor(X[H], device=dv), rr.W(r)).cpu().numpy(), Yh) for r in R_LAM}; rb = max(gg, key=gg.get)
    HG = rr.predict(torch.tensor(X[H], device=dv), rr.W(rb)).cpu().numpy().astype(np.float64); del rr; ra = Ridge(torch.tensor(X, device=dv), torch.tensor(Yf, device=dv)); TG = ra.predict(torch.tensor(XT, device=dv), ra.W(rb)).cpu().numpy().astype(np.float64); del ra
    J5 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run5_{BACKBONE}.json", recursive=True))[0]))["A2"]["selected"]["used"]; R5 = np.load(sorted(glob.glob(f"{INPUT}/**/run5_{BACKBONE}_lpg_scores.npz", recursive=True))[0])
    fh, _ = train(X[Fi], Yf[Fi], J5["lr"], J5["wd"], J5["schedule"], stop=J5["epoch"]); fa, _ = train(X, Yf, J5["lr"], J5["wd"], J5["schedule"], stop=J5["epoch"]); HP, TP = fh(X[H]), fa(XT)
    SEL.update({"G_lambda": rb, "LP-G_run5": J5}); RES["selected"] = SEL
    RES["checks"]["LP-G_testc_all_here_minus_run5"] = tab(TP, EV["testc"])["all"] - tab(R5["testc_LP_G"].astype(np.float64), EV["testc"])["all"]
    T = {"G": TG, "LP-G": TP}; ZG, ZP = zs(HG), zs(HP)
    for v in VAR:
        zl = zs(HL[v]); T[v] = TL[v]
        for nm, (hA, zA, tA) in {"S": (HG, ZG, TG), "S[LP]": (HP, ZP, TP)}.items():
            g_ = {x: mAP(zz(hA, zA) + x * zz(HL[v], zl), Yh) for x in A_GRID}; a_ = max(g_, key=g_.get); T[f"{nm} {v}"] = zz(tA, zA) + a_ * zz(TL[v], zl); SEL[v][f"{nm}_alpha"] = a_
        for nm, (hA, zA, tA) in {"U4": (HG, ZG, TG), "U4[LP]": (HP, ZP, TP)}.items():
            g_ = {x: mAP(np.maximum(zz(hA, zA), zz(HL[v], zl) + x), Yh) for x in B_GRID}; b_ = max(g_, key=g_.get); T[f"{nm} {v}"] = np.maximum(zz(tA, zA), zz(TL[v], zl) + b_); SEL[v][f"{nm}_b"] = b_
    for k in [k for k in TL if "incremental" in k]: T[k] = TL[k]
    save9()
with guard("report"):
    RES["testc"] = {m: tab(s, EV["testc"]) for m, s in T.items()}
    full = sorted(glob.glob(f"{INPUT}/**/full_{BACKBONE}_final.csv", recursive=True))
    if full:
        ref = pd.read_csv(full[0]); ref = ref[(ref.set == "testc")]; g_ = lambda m, gg: float(ref[(ref.method == m) & (ref.group == gg)]["mAP"].iloc[0])
        RES["checks"]["V0_minus_full_run_L_testc"] = {gg: RES["testc"]["L[V0]"][gg] - g_("nonCL|(4)", gg) for gg in GR}; RES["checks"]["G_minus_full_run_G_testc"] = {gg: RES["testc"]["G"][gg] - g_("nonCL|(2)", gg) for gg in GR}
    RES["incremental_mAP_minus_batch"] = {pn: {gg: RES["testc"][f"L[V3-8192] incremental {pn}"][gg] - RES["testc"]["L[V3-8192]"][gg] for gg in GR} for pn in ("B0-C10", "B40-C10")}
    Yt_ = EV["testc"]["Y"]; nt = Yt_.sum(1); GRPS = {"1": nt == 1, "2": nt == 2, "3-4": (nt >= 3) & (nt <= 4), "5+": nt >= 5}
    def by_count(s):
        o = {}
        for g_k, m in GRPS.items():
            a_, _ = ap_gpu(torch.tensor(np.asarray(s, np.float32), device=dv), torch.tensor(Yt_, device=dv), torch.tensor((~Yt_) | (Yt_ & m[:, None]), device=dv)); o[g_k] = float(a_[~torch.isnan(a_)].mean() * 100)
        return o
    RES["by_count"] = {m: by_count(T[m]) for m in ("LP-G", "L[V3-8192]", "S[LP] L[V3-8192]")}
    for m, v in RES["testc"].items(): print(f"{m:34s} " + " ".join(f"{gg}:{v[gg]:6.2f}" for gg in GR), flush=True)
    save9(); RES["ci"] = boot(T, EV["testc"], [("L[V3-8192]", "LP-G"), ("L[V3-8192]", "L[V0]"), ("S[LP] L[V3-8192]", "S[LP] L[V0]"), ("U4 L[V3-8192]", "S L[V3-8192]")])
    TT = RES["testc"]; d = lambda a, b: TT[a]["all"] - TT[b]["all"]
    RES["predictions"]["N1"] = {"diff": d("L[V3-8192]", "LP-G"), "pass": d("L[V3-8192]", "LP-G") >= 0}
    RES["predictions"]["N2"] = {"diff": d("L[V3-8192]", "L[V0]"), "pass": d("L[V3-8192]", "L[V0]") >= 4.0}
    RES["predictions"]["N3"] = {"diff": d("S[LP] L[V3-8192]", "S[LP] L[V0]"), "pass": d("S[LP] L[V3-8192]", "S[LP] L[V0]") >= 0.5}
    im = {pn: abs(RES["incremental_mAP_minus_batch"][pn]["all"]) for pn in ("B0-C10", "B40-C10")}; iw = {pn: RES["incremental_weights_vs_batch"][pn]["max_rel"] for pn in ("B0-C10", "B40-C10")}
    RES["predictions"]["N4"] = {"mAP_abs_diff": im, "weight_max_rel": iw, "pass": all(x < 0.05 for x in im.values()) and all(x < 1e-3 for x in iw.values())}
    for k in ("N1", "N2", "N3", "N4"): print(k, RES["predictions"][k], "->", "ĐÚNG" if RES["predictions"][k]["pass"] else "SAI", flush=True)
    np.savez_compressed(f"{WORK}/run9_{BACKBONE}_testc_scores.npz", ids=TC, **{m: s.astype(np.float32) for m, s in T.items()})
for f in glob.glob(f"{WORK}/_r9*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["seconds_run9"] = round(time.time() - T9, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save9(); print("status", RES["status"])
