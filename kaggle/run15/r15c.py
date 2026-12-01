# RUN 15 C: attentive probe (AP, RUN 10 configuration) on Objects365 (split of Run 3 / Run 9: 20,000 learning images = 16,000 fitting + 4,000 holdout,
# 10,000 evaluation images, 305 evaluated classes), no-refit protocol for every method.
#  KIND "csave0" / "csave1": raw patch tokens (fp16), CLS, mean patch of one half of the learning images (by learning-list order), as RUN 10 "save".
#  KIND "ctrain": from the two saved halves: L[RP 8192] (seed 0) fitted on the 16,000 fitting images, eps / k on the holdout; AP trained on the fitting images,
#   lr / epoch on the holdout; LP-G (P3 configuration of Run 6) fitted on the fitting images; z(AP) + alpha z(L) with alpha on the holdout;
#   evaluation set scored by one backbone pass (L, AP, CLS); mAP on the 305 evaluated classes, groups of Run 3, number-of-classes groups, weighted bootstrap.
import os, glob, threading, subprocess, gc, resource, math, queue
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
_s = open(f"{W_}/r6_o365.py").read(); exec(_s[:_s.index('with guard("P3_LP"):')])
RES["run"] = "15C"; RES["kind"] = KIND; RES["predictions"] = {}
def save15(): json.dump(RES, open(f"{WORK}/results_run15c_{KIND}_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save15; T15 = time.time(); cuda = dv.type == "cuda"; DM = 768 if not DRYRUN else (384 if PATCH == 14 else 192); D3 = 8192 if not DRYRUN else 128; KS = [1, 3]; EPSG = R_EPS
DEVS = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] if cuda else [dv]; NGPU = len(DEVS) if cuda else 2; NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
idx = {}
for p_ in glob.glob(f"{INPUT}/**/*.jpg", recursive=True): idx.setdefault(os.path.basename(p_), p_)
FL = [idx[f] for f in L["file_learn"]]; FE = [idx[f] for f in L["file_eval"]]; HALF = np.array_split(np.arange(len(LEARN)), 2)
def workers(script, jobs, tag):
    procs, js = [], []
    for g, extra in jobs.items():
        job = dict(model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"{tag}:g{g}", out=f"{WORK}/_r15{tag}_{g}", **{"row0": 0, **extra})
        fl = f"{WORK}/_r15f_{tag}_{g}.json"; json.dump(extra["files"], open(fl, "w")); job["files"] = fl; jf = f"{WORK}/_r15j_{tag}_{g}.json"; json.dump(job, open(jf, "w")); js.append(job)
        pr = subprocess.Popen([sys.executable, f"{WORK}/{script}", jf], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    assert all(pr.wait() == 0 for pr in procs), f"{tag} worker failed"; time.sleep(1); return js, {j["tag"]: json.load(open(j["out"] + ".stats.json")) for j in js}
def cosmin(a, b): a = a.astype(np.float32); b = b.astype(np.float32); return float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).min())
if KIND.startswith("csave"):
    with guard("save"):
        h_ = int(KIND[-1]); tag = "ab"[h_]; rws = HALF[h_]; n = len(rws); t = time.time(); f = {k: f"{WORK}/{k}_{tag}.npy" for k in ("patch", "cls", "mp")}
        np.lib.format.open_memmap(f["patch"], mode="w+", dtype=np.float16, shape=(n, NPI, DM)).flush()
        for k in ("cls", "mp"): np.lib.format.open_memmap(f[k], mode="w+", dtype=np.float16, shape=(n, DM)).flush()
        np.save(f"{WORK}/ids_{tag}.npy", LEARN[rws]); cut = np.array_split(np.arange(n), NGPU)
        _, st = workers("r15_worker.py", {g: dict(mode="save", files=[FL[rws[i]] for i in c], row0=int(c[0]), mm_patch=f["patch"], mm_cls=f["cls"], mm_mp=f["mp"]) for g, c in enumerate(cut)}, f"save{tag}")
        cs = cosmin(np.load(f["cls"]), FT[rws, :DM]); RES["save"] = {"tag": tag, "n": n, "seconds": round(time.time() - t, 1), "workers": st, "cls_vs_run3_cos_min": cs, "GB": round(os.path.getsize(f["patch"]) / 1e9, 2)}
        print("saved", RES["save"], flush=True); assert DRYRUN or cs > 0.99, "re-run features differ from Run 3: stop"
else:
    exec(open(f"{WORK}/r15_lib.py").read()); exec(open(f"{WORK}/r10_ap.py").read())
    _r10 = open(f"{WORK}/r10.py").read(); exec(_r10[_r10.index("def lw(S, dif):"): _r10.index("def rp(d, dev):")]); _ta = _r10[_r10.index("def train_ap(st, F, Hh, Y):"): _r10.index("def zs(h):")].replace("AP(DM)", "AP(DM, C=C)")
    _o1, _o2 = "hp = st.patches(Hh); hc = st.cls[Hh];", "if hp.nbytes < 6e9 else None"; assert _ta.count(_o1) == 1 and _ta.count(_o2) == 1
    exec(_ta.replace(_o1, "hc = st.cls[Hh]; hp = st.patches(Hh) if len(Hh) * NPI * DM * 2 < 6e9 else None;").replace(_o2, "if hp is not None else None"))   # no RAM copy of a large holdout
    def zs(h): return (h.mean(0), h.std(0) + 1e-8)
    def zz(a, s): return (a - s[0]) / s[1]
    class Store2:
        """learning images: CLS / mean patch in RAM, patch tokens memmapped (fp16); position j = j-th learning image (LEARN order)."""
        def __init__(s, segs):
            s.P, C_, M_ = [], [], []
            for d, tag in segs:
                ids = np.load(f"{d}/ids_{tag}.npy"); assert (ids == LEARN[HALF["ab".index(tag)]]).all(), tag
                s.P.append(np.load(f"{d}/patch_{tag}.npy", mmap_mode="r")); C_.append(np.load(f"{d}/cls_{tag}.npy")); M_.append(np.load(f"{d}/mp_{tag}.npy"))
            s.cls, s.mp = np.concatenate(C_), np.concatenate(M_); s.off = np.cumsum([0] + [len(p) for p in s.P])
        def patches(s, js):
            js = np.asarray(js); out = np.empty((len(js), NPI, DM), np.float16)
            for k, P in enumerate(s.P):
                m = (js >= s.off[k]) & (js < s.off[k + 1]); w = np.where(m)[0]
                if len(w): o = np.argsort(js[w]); out[w[o]] = P[js[w][o] - s.off[k]]
            return out
    SEGS = ("a",) if KIND == "ctrain10" else ("a", "b"); USE = np.concatenate([HALF["ab".index(t)] for t in SEGS])   # ctrain10: fallback, first half of the learning list only
    loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in SEGS}; ST = Store2([(loc[t], t) for t in SEGS])
    YL, FT, HOLD = YL[USE], FT[USE], HOLD[USE]
    F, Hh = np.where(~HOLD)[0], np.where(HOLD)[0]; Yh = YL[Hh].astype(np.uint8); RES["n"] = {"learn_used": int(len(USE)), "fit": int(len(F)), "hold": int(len(Hh)), "eval": int(len(EVAL)), "classes": int(C), "classes_evaluated": int(len(COLS))}
    RES["checks"]["stored_cls_vs_run3_cos_min"] = cosmin(ST.cls, FT[:, :DM]); RES["timings"] = {}; print(RES["n"], RES["checks"], flush=True)
    J9 = sorted(glob.glob(f"{INPUT}/**/results_run9_o365_{BACKBONE}.json", recursive=True))
    with guard("L"):
        t = time.time(); S_ = stats_rp(ST, F, YL, [0]); RES["timings"]["L_stats"] = round(time.time() - t, 1); t = time.time(); WA = heads_rp(S_, [0]); del S_; gc.collect(); RES["timings"]["L_solve"] = round(time.time() - t, 1)
        t = time.time(); sc = score_rp(ST, Hh, WA); ie, kk, hmap, cand = select_ek(sc, 0, Yh); RES["timings"]["L_holdout_scoring"] = round(time.time() - t, 1); e = EPSG[ie]
        HL = sc[(0, kk)][:, ie * C:(ie + 1) * C].astype(np.float64); WS = WA[0][:, ie * C:(ie + 1) * C].float().cpu().numpy(); del WA, sc; gc.collect(); torch.cuda.empty_cache() if cuda else None
        RES["selected"] = {"L[V3-8192]": {"eps": e, "k": kk, "hold_mAP": hmap, "eps_at_grid_edge": e in (EPSG[0], EPSG[-1])}}
        if J9 and KIND == "ctrain":   # Run 9 scored the holdout with the same fit-only L (re-run backbone): same eps / k -> same holdout mAP up to fp16 token rounding
            s9 = json.load(open(J9[0]))["selected9"]["L[V3-8192]"]; RES["checks"]["L_hold_mAP_at_run9_eps_k_minus_run9"] = cand[(s9["eps"], s9["k"])] - s9["hold_mAP"]; RES["checks"]["run9_L_selection"] = {"eps": s9["eps"], "k": s9["k"]}
        print("L", RES["selected"], RES["checks"], flush=True); save15()
    with guard("AP"):
        t = time.time(); HA = train_ap(ST, F, Hh, YL); RES["AP"] = RES.pop("AP"); RES["AP"]["params"] = RES.pop("AP_params"); RES["timings"]["AP"] = round(time.time() - t, 1); save15()
    with guard("LP-G"):
        t = time.time(); J6 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run6_o365_{BACKBONE}.json", recursive=True))[0]))["P3"]; s6 = J6["selected"]
        XL = FT.astype(np.float32); Yl = YL.astype(np.float32); fh, _ = train(XL[F], Yl[F], s6["lr"], EPA, stop=s6["epoch"]); HP, TP = fh(XL[Hh]), fh(FV.astype(np.float32))
        RES["selected"]["LP-G_P3"] = {"lr": s6["lr"], "epoch": s6["epoch"], "hold_mAP_fit_only": mAP(HP, Yh)}; RES["timings"]["LP-G"] = round(time.time() - t, 1); save15()
    assert not FAILED, f"failed: {FAILED}"
    with guard("eval_pass"):
        t = time.time(); np.savez(f"{WORK}/_r15_heads.npz", **{f"W_rp{D3}s0": WS}); cut = np.array_split(np.arange(len(FE)), NGPU)
        js, st = workers("r15_worker.py", {g: dict(mode="score", files=[FE[i] for i in c], heads=f"{WORK}/_r15_heads.npz", pre=[f"rp{D3}s0"], ap=f"{WORK}/_ap_best.pt", n_classes=int(C)) for g, c in enumerate(cut)}, "ev")
        cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); RES["eval_pass"] = {"seconds": round(time.time() - t, 1), "workers": st}
        RES["checks"]["eval_cls_vs_run3_cos_min"] = cosmin(cat("cls"), FV[:, :DM]); TL = cat(f"rp{D3}s0_k{kk}").astype(np.float64); TA = cat("ap").astype(np.float64); save15()
    with guard("report"):
        t = time.time(); zL, zA = zs(HL), zs(HA); g_ = {x: mAP(zz(HA, zA) + x * zz(HL, zL), Yh) for x in A_GRID}; aA = max(g_, key=g_.get); RES["selected"]["zAP+zL_alpha"] = aA
        T15d = {"LP-G": TP, "L[V3-8192]": TL, "AP": TA, "z(AP)+z(L)": zz(TA, zA) + aA * zz(TL, zL)}
        def tabO(s):
            st_ = torch.tensor(s[:, COLS], dtype=torch.float32, device=dv); return {g: (lambda a: float(a[~torch.isnan(a)].mean() * 100))(ap_gpu(st_, Yt_, Mt[g])[0]) for g in GR}
        RES["eval"] = {m: tabO(s) for m, s in T15d.items()}
        nobj = YE.sum(1); GC = {"1": nobj == 1, "2": nobj == 2, "3-4": (nobj >= 3) & (nobj <= 4), "5+": nobj >= 5}; YC = YE[:, COLS]
        def by_count(s):
            st_ = torch.tensor(s[:, COLS], dtype=torch.float32, device=dv); o = {}
            for g, m in GC.items(): a_, _ = ap_gpu(st_, Yt_, torch.tensor((~YC) | (YC & m[:, None]), device=dv)); o[g] = float(a_[~torch.isnan(a_)].mean() * 100)
            return o
        RES["by_count"] = {m: by_count(s) for m, s in T15d.items()}; RES["by_count_n_images"] = {g: int(m.sum()) for g, m in GC.items()}
        for m, v in RES["eval"].items(): print(f"{m:14s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
        save15()
        NBB = 1000 if not DRYRUN else 20; pairs = [("z(AP)+z(L)", "AP"), ("L[V3-8192]", "AP"), ("AP", "LP-G")]; need = sorted({m for p in pairs for m in p})
        St9 = {m: torch.tensor(T15d[m][:, COLS], dtype=torch.float32, device=dv) for m in need}; ORD = {m: torch.argsort(-St9[m], dim=0, stable=True) for m in need}; YO = {m: torch.gather(Yt_, 0, o).double() for m, o in ORD.items()}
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
        E_ = RES["eval"]; d1 = E_["z(AP)+z(L)"]["all"] - E_["AP"]["all"]; d2 = E_["L[V3-8192]"]["all"] - E_["AP"]["all"]; d3 = E_["AP"]["all"] - E_["LP-G"]["all"]; lo1 = RES["ci"]["z(AP)+z(L) - AP"]["all"][0]
        RES["predictions"] = {"C1": {"diff": d1, "ci_low": lo1, "pass": bool(d1 >= 1.0 and lo1 > 0)}, "C2": {"diff": d2, "pass": bool(d2 >= -1.0)}, "C3": {"diff": d3, "pass": bool(d3 >= 3.0)}}
        for k, v in RES["predictions"].items(): print(k, v, "->", "ĐÚNG" if v["pass"] else "SAI", flush=True)
        np.savez_compressed(f"{WORK}/run15c_o365_{BACKBONE}_eval_scores.npz", image_id=EVAL, **{m: s.astype(np.float32) for m, s in T15d.items()}); RES["timings"]["report"] = round(time.time() - t, 1)
    RES["gpu_max_alloc_GB_main"] = max(torch.cuda.max_memory_allocated(d) for d in DEVS) / 1e9 if cuda else 0
for f in glob.glob(f"{WORK}/_r15*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["seconds_run15c"] = round(time.time() - T15, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save15(); print("status", RES["status"])
