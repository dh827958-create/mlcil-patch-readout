# RUN 9 B: Objects365 (the split of Run 3: 20,000 learning images with the fixed holdout, 10,000 evaluation images), same three-pass protocol WITH refit:
# pass 1 = statistics of every learning image (holdout kept apart), pass 2 + 3 = one backbone pass over holdout + evaluation images (fit-only heads on
# the holdout, refit heads on the evaluation set), eps and k on the holdout. L variants V0 (PCA-256 of Run 3), V2 (raw 768), V3 (ReLU RP 8192).
# G and its holdout scores: Run 3 (recomputed from the stored Run 3 parts, as P3). LP-G: P3 (Run 6) selection, retrained (fit-only for the holdout).
import os, glob, threading, subprocess, gc, resource
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
_s = open(f"{W_}/r6_o365.py").read(); exec(_s[:_s.index('with guard("P3_LP"):')])
RES["run"] = "9B"; RES["predictions"] = {}
def save9(): json.dump(RES, open(f"{WORK}/results_run9_o365_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save9; T9s = time.time(); cuda = dv.type == "cuda"; DM = 768 if not DRYRUN else (384 if PATCH == 14 else 192); D3 = 8192 if not DRYRUN else 128; KS = [1, 3]; EPSG = R_EPS
NGPU = torch.cuda.device_count() if cuda else 2; NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
idx = {}
for p_ in glob.glob(f"{INPUT}/**/*.jpg", recursive=True): idx.setdefault(os.path.basename(p_), p_)
FL = [idx[f] for f in L["file_learn"]]; FE = [idx[f] for f in L["file_eval"]]
PCA = np.load(sorted(glob.glob(f"{_PD}/pca.npz") + glob.glob(f"{INPUT}/**/pca.npz", recursive=True))[0]); H = np.where(HOLD)[0]; Ff = np.where(~HOLD)[0]; Yh = YL[H].astype(np.uint8)
def workers(script, jobs, tag):
    procs, js = [], []
    for g, extra in jobs.items():
        job = dict(model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"{tag}:g{g}", out=f"{WORK}/_r9{tag}_{g}", **extra)
        fl = f"{WORK}/_r9f_{tag}_{g}.json"; json.dump(extra["files"], open(fl, "w")); job["files"] = fl; jf = f"{WORK}/_r9j_{tag}_{g}.json"; json.dump(job, open(jf, "w")); js.append(job)
        pr = subprocess.Popen([sys.executable, f"{WORK}/{script}", jf], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    assert all(pr.wait() == 0 for pr in procs), f"{tag} worker failed"; time.sleep(1); return js, {j["tag"]: json.load(open(j["out"] + ".stats.json")) for j in js}
with guard("pass1"):
    t = time.time(); cut = np.array_split(np.arange(len(LEARN)), NGPU); jobs = {}
    for g, c in enumerate(cut):
        for k, a in (("labels", YL[c].astype(np.uint8)), ("groups", np.zeros(len(c), np.int8)), ("hold", HOLD[c])): np.save(f"{WORK}/_r9{k}_{g}.npy", a)
        jobs[g] = dict(mode="stats", files=[FL[i] for i in c], labels=f"{WORK}/_r9labels_{g}.npy", groups=f"{WORK}/_r9groups_{g}.npy", hold=f"{WORK}/_r9hold_{g}.npy", n_groups=1, D=D3)
    js, st = workers("r9_worker.py", jobs, "p1"); SUM = {}
    for j in js:
        z = np.load(j["out"] + ".npz")
        for k in z.files: SUM[k] = SUM.get(k, 0) + z[k].astype(np.float64)
    assert SUM["all|n"] == len(LEARN) and SUM["hold|n"] == len(H); RES["pass1"] = {"seconds": round(time.time() - t, 1), "workers": st}; save9()
NPI9 = float(SUM["all|nP"]) / float(SUM["all|n"])
def stat(kind, sel):
    s_, S_, c_ = ("s768", "S768", "c768") if kind == "raw" else ("sh", "Sh", "ch")
    if sel == "fit": a = {k: SUM[f"all|{k}"] - SUM[f"hold|{k}"] for k in (s_, S_, "nP")}; cs = SUM[f"all|{c_}"] - SUM[f"hold|{c_}"]; cn = SUM["all|cn"] - SUM["hold|cn"]
    else: a = {k: SUM[f"all|{k}"] for k in (s_, S_, "nP")}; cs = SUM[f"all|{c_}"]; cn = SUM["all|cn"]
    nP = float(a["nP"]); mu = torch.tensor(a[s_] / nP, device=dv); Sg = torch.tensor(a[S_], device=dv) / nP - torch.outer(mu, mu)
    return Sg, torch.tensor(cs, device=dv) / (NPI9 * torch.tensor(cn, device=dv).clamp(min=1))[:, None] - mu[None]
def lw(S, dif):
    d = S.shape[0]; tr = torch.trace(S); I = torch.eye(d, dtype=S.dtype, device=dv); return torch.cat([torch.linalg.solve(S + e * tr / d * I, dif.T) for e in EPSG], 1)
P0 = torch.tensor(PCA["W"], dtype=torch.float64, device=dv); VAR = {"L[V0]": "pca0", "L[V2]": "raw", "L[V3-8192]": f"rp{D3}"}; TS = {}
with guard("solve"):
    out = {}; HD = {}
    for sel in ("fit", "all"):
        t = time.time(); S7, d7 = stat("raw", sel); HD[(sel, "pca0")] = lw(P0.T @ S7 @ P0, d7 @ P0); HD[(sel, "raw")] = lw(S7, d7); TS[f"{sel}|V0+V2"] = round(time.time() - t, 2)
        t = time.time(); Sh, dh = stat("rp", sel); HD[(sel, f"rp{D3}")] = lw(Sh, dh); del Sh; TS[f"{sel}|V3"] = round(time.time() - t, 2)
    for k in VAR.values(): out[f"W_{k}"] = torch.cat([HD[("fit", k)], HD[("all", k)]], 1).float().cpu().numpy()
    out["mu_pca0"] = PCA["mu"].astype(np.float32); out["P_pca0"] = PCA["W"].astype(np.float32); np.savez(f"{WORK}/_r9heads.npz", **out); RES["solve_seconds"] = TS; del HD; gc.collect()
with guard("score"):
    t = time.time(); files = [FL[i] for i in H] + FE; nh = len(H); cut = np.array_split(np.arange(len(files)), NGPU)
    js, st = workers("r8_worker.py", {g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r9heads.npz", pre=list(VAR.values())) for g, c in enumerate(cut)}, "sc")
    SC2 = {(k, kk): np.concatenate([np.load(f"{j['out']}_{k}_k{kk}.npy") for j in js]) for k in VAR.values() for kk in KS}; RES["score_pass"] = {"seconds": round(time.time() - t, 1), "workers": st}
    c2 = np.concatenate([np.load(j["out"] + "_cls.npy") for j in js]).astype(np.float32); ref = np.concatenate([FT[H], FV])[:, :c2.shape[1]].astype(np.float32)
    RES["checks"]["rerun_cls_vs_run3_cos_min"] = float(((c2 * ref).sum(1) / (np.linalg.norm(c2, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min()); print("CLS check", RES["checks"]["rerun_cls_vs_run3_cos_min"], flush=True)
    assert DRYRUN or RES["checks"]["rerun_cls_vs_run3_cos_min"] > 0.99, "re-run features differ from Run 3: stop"
blk = lambda M, j: M[:, j * C:(j + 1) * C].astype(np.float64); NE = len(EPSG)
def zs_(h): return (h.mean(0), h.std(0) + 1e-8)
def zz(a, s): return (a - s[0]) / s[1]
with guard("select"):
    HL, TL, SEL = {}, {}, {}
    for v, k in VAR.items():
        cand = {(e, kk): mAP(blk(SC2[(k, kk)][:nh], i), Yh) for i, e in enumerate(EPSG) for kk in KS}; (e, kk) = max(cand, key=cand.get); i = EPSG.index(e)
        HL[v] = blk(SC2[(k, kk)][:nh], i); TL[v] = blk(SC2[(k, kk)][nh:], NE + i); SEL[v] = {"eps": e, "k": kk, "hold_mAP": cand[(e, kk)], "eps_at_grid_edge": e in (EPSG[0], EPSG[-1])}
        if v == "L[V0]":   # check of the reproduction: k = 1 as Run 3 fixed it, eps chosen among k = 1
            c1 = {e_: m for (e_, kk_), m in cand.items() if kk_ == 1}; e1 = max(c1, key=c1.get); TL["L[V0] k=1 (check)"] = blk(SC2[(k, 1)][nh:], NE + EPSG.index(e1)); SEL["L[V0] k=1 (check)"] = {"eps": e1}
    HG, TG = HS["2_cls+meanpatch"].astype(np.float64), VS["2_cls+meanpatch"].astype(np.float64)
    J6 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run6_o365_{BACKBONE}.json", recursive=True))[0]))["P3"]; s6 = J6["selected"]
    XL = FT.astype(np.float32); Yl = YL.astype(np.float32); fh, _ = train(XL[Ff], Yl[Ff], s6["lr"], EPA, stop=s6["epoch"]); fa, _ = train(XL, Yl, s6["lr"], EPA, stop=s6["epoch"]); HP, TP = fh(XL[H]), fa(FV.astype(np.float32))
    SEL["G"] = RES["selected"].get("2_cls+meanpatch"); SEL["LP-G_P3"] = {"lr": s6["lr"], "epoch": s6["epoch"]}; RES["selected9"] = SEL
    T9 = {"G": TG, "LP-G": TP}; ZG, ZP = zs_(HG), zs_(HP)
    for v in VAR:
        zl = zs_(HL[v]); T9[v] = TL[v]
        for nm, (hA, zA, tA) in {"S": (HG, ZG, TG), "S[LP]": (HP, ZP, TP)}.items():
            g_ = {x: mAP(zz(hA, zA) + x * zz(HL[v], zl), Yh) for x in A_GRID}; a_ = max(g_, key=g_.get); T9[f"{nm} {v}"] = zz(tA, zA) + a_ * zz(TL[v], zl); SEL[v][f"{nm}_alpha"] = a_
        for nm, (hA, zA, tA) in {"U4": (HG, ZG, TG), "U4[LP]": (HP, ZP, TP)}.items():
            g_ = {x: mAP(np.maximum(zz(hA, zA), zz(HL[v], zl) + x), Yh) for x in B_GRID}; b_ = max(g_, key=g_.get); T9[f"{nm} {v}"] = np.maximum(zz(tA, zA), zz(TL[v], zl) + b_); SEL[v][f"{nm}_b"] = b_
    T9["L[V0] k=1 (check)"] = TL["L[V0] k=1 (check)"]; save9()
def tabO(s):
    st = torch.tensor(s[:, COLS], dtype=torch.float32, device=dv); return {g: (lambda a: float(a[~torch.isnan(a)].mean() * 100))(ap_gpu(st, Yt_, Mt[g])[0]) for g in GR}
with guard("report"):
    RES["eval"] = {m: tabO(s) for m, s in T9.items()}
    RES["checks"]["V0_k1_minus_run3_L"] = {g: RES["eval"]["L[V0] k=1 (check)"][g] - q("(4) L", g) for g in GR}; RES["checks"]["G_minus_run3_G"] = {g: RES["eval"]["G"][g] - q("(2) G", g) for g in GR}
    RES["checks"]["LP-G_minus_P3"] = {g: RES["eval"]["LP-G"][g] - J6["table"]["LP-G"][g] for g in GR}
    nobj = YE.sum(1); GC = {"1": nobj == 1, "2": nobj == 2, "3-4": (nobj >= 3) & (nobj <= 4), "5+": nobj >= 5}; YC = YE[:, COLS]
    def by_count(s):
        st = torch.tensor(s[:, COLS], dtype=torch.float32, device=dv); o = {}
        for g, m in GC.items(): a_, _ = ap_gpu(st, Yt_, torch.tensor((~YC) | (YC & m[:, None]), device=dv)); o[g] = float(a_[~torch.isnan(a_)].mean() * 100)
        return o
    RES["by_count"] = {m: by_count(T9[m]) for m in ("LP-G", "L[V3-8192]", "S[LP] L[V3-8192]")}; RES["by_count_n_images"] = {g: int(m.sum()) for g, m in GC.items()}
    for m, v in RES["eval"].items(): print(f"{m:26s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    save9()
    NBB = 1000 if not DRYRUN else 20; pairs = [("L[V3-8192]", "LP-G"), ("L[V3-8192]", "L[V0]"), ("S[LP] L[V3-8192]", "S[LP] L[V0]"), ("U4 L[V3-8192]", "S L[V3-8192]")]; need = sorted({m for p in pairs for m in p})
    St9 = {m: torch.tensor(T9[m][:, COLS], dtype=torch.float32, device=dv) for m in need}; ORD = {m: torch.argsort(-St9[m], dim=0, stable=True) for m in need}; YO = {m: torch.gather(Yt_, 0, o).double() for m, o in ORD.items()}
    VO = {(m, g): torch.gather(Mt[g], 0, o).double() for m, o in ORD.items() for g in GR}; Nn = len(Yt_)
    def apw(w, m, g):
        ww = w[ORD[m]] * VO[(m, g)]; wy = ww * YO[m]; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
        for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
        npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return a
    one = torch.ones(Nn, dtype=torch.float64, device=dv); assert max(abs(float(torch.nanmean(apw(one, need[0], g))) * 100 - RES["eval"][need[0]][g]) for g in GR) < 1e-3
    bo = {p: {g: np.zeros(NBB) for g in GR} for p in pairs}; gen = np.random.RandomState(0)
    for b in range(NBB):
        w = torch.tensor(np.bincount(gen.randint(0, Nn, Nn), minlength=Nn), dtype=torch.float64, device=dv)
        for g in GR:
            cc = {m: float(torch.nanmean(apw(w, m, g))) * 100 for m in need}
            for a_, b_ in pairs: bo[(a_, b_)][g][b] = cc[a_] - cc[b_]
    RES["ci"] = {f"{a} - {b}": {g: [float(np.percentile(bo[(a, b)][g], 2.5)), float(np.percentile(bo[(a, b)][g], 97.5))] for g in GR} for a, b in pairs}
    E = RES["eval"]; d5 = E["L[V3-8192]"]["all"] - E["L[V0]"]["all"]; d6 = E["S[LP] L[V3-8192]"]["all"] - E["S[LP] L[V0]"]["all"]
    RES["predictions"]["N5"] = {"diff": d5, "pass": d5 >= 2.0}; RES["predictions"]["N6"] = {"diff": d6, "pass": d6 >= 0.5}
    RES["numbers_only"] = {"L[V3-8192] - LP-G": E["L[V3-8192]"]["all"] - E["LP-G"]["all"], "U4 - S (L[V3-8192])": E["U4 L[V3-8192]"]["all"] - E["S L[V3-8192]"]["all"]}
    for k in ("N5", "N6"): print(k, RES["predictions"][k], "->", "ĐÚNG" if RES["predictions"][k]["pass"] else "SAI", flush=True)
    np.savez_compressed(f"{WORK}/run9_o365_{BACKBONE}_eval_scores.npz", image_id=EVAL, **{m: s.astype(np.float32) for m, s in T9.items()})
for f in glob.glob(f"{WORK}/_r9*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["seconds_run9"] = round(time.time() - T9s, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save9(); print("status", RES["status"])
