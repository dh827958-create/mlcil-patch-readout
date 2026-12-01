# RUN 10 A: attentive probe (AP) on frozen patch tokens vs closed-form heads, same no-refit protocol for every method (as Run 8).
# KIND "a9": re-run the backbone on the 9k level (DINOv2-B part 0; DINOv3-B first half of part 0 by image id), SAVE raw 768-d patch tokens (fp16),
#            then G, LP-G (P4 config), L[V0 PCA-256], L[V2 raw 768], L[V3 RP 8192] and AP from the saved tokens; test-C by a separate backbone pass.
# KIND "p2": save the patch tokens of the other half of the 18k level only.   KIND "l18": the 18k level from the memmaps of the a9 and p2 outputs.
import os, sys, json, glob, time, subprocess, threading, queue, hashlib, gc, resource, math
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
if os.environ.get("NB2_DRYRUN") != "1": subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
src = open(f"{W_}/f2_merge.py").read(); exec(src[:src.index("class PatchSet")] + src[src.index("# ============ 2. metadata"): src.index("# ============ 3.")])
r6 = open(f"{W_}/r6_coco.py").read(); exec(r6[r6.index("EPA = 300"): r6.index("XT = FEAT")]); exec(open(f"{W_}/r10_ap.py").read())
T10 = time.time(); RES.update({"run": 10, "kind": KIND}); RES["predictions"] = {}
def save10(): json.dump(RES, open(f"{WORK}/results_run10_{KIND}_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save10
NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
DM = 768 if not DRYRUN else (384 if PATCH == 14 else 192); NPI = (IMG_SIZE // PATCH) ** 2; D3 = 8192 if not DRYRUN else 128; EPSG = R_LAM; KS = [1, 3]
DEVS = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] if dv.type == "cuda" else [dv]; NGPU = len(DEVS) if dv.type == "cuda" else 2
HOLD = BLK["one|hold"]; PART = TR % NPARTS; P0 = np.where(PART == 0)[0]
if NPARTS == 8: SEG = {"a": P0, "b": np.where(PART == 1)[0]}
else: h_ = (len(P0) + 1) // 2; SEG = {"a": P0[:h_], "b": P0[h_:]}                       # DINOv3-B: part 0 split by image id (TR is sorted)
RES["segments"] = {k: {"n": int(len(v)), "n_hold": int(HOLD[v].sum()), "first_id": int(TR[v[0]]), "last_id": int(TR[v[-1]]),
                       "ids_sha256": hashlib.sha256(np.ascontiguousarray(TR[v]).tobytes()).hexdigest()} for k, v in SEG.items()}
print("segments", RES["segments"]); save10()
def run_workers(jobs, tag):
    procs, js = [], []
    for g, extra in jobs.items():
        job = dict(model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"{tag}:g{g}", out=f"{WORK}/_r10_{tag}_{g}", **{"row0": 0, **extra})
        fl = f"{WORK}/_files_{tag}_{g}.json"; json.dump(extra["files"], open(fl, "w")); job["files"] = fl; jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); js.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pr = subprocess.Popen([sys.executable, f"{WORK}/r10_worker.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    rcs = [pr.wait() for pr in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"{tag}: worker rc {rcs}"
    return js, {f"g{g}": json.load(open(j["out"] + ".stats.json")) for g, j in zip(jobs, js)}
fn_tr = lambda rows: [fname("train2014", TR[r]) for r in rows]
def save_patches(tag):
    rows = SEG[tag]; n = len(rows); t = time.time(); f = {k: f"{WORK}/{k}_{tag}.npy" for k in ("patch", "cls", "mp")}
    np.lib.format.open_memmap(f["patch"], mode="w+", dtype=np.float16, shape=(n, NPI, DM)).flush()
    for k in ("cls", "mp"): np.lib.format.open_memmap(f[k], mode="w+", dtype=np.float16, shape=(n, DM)).flush()
    np.save(f"{WORK}/ids_{tag}.npy", TR[rows]); cut = np.array_split(np.arange(n), NGPU)
    _, st = run_workers({g: dict(mode="save", files=fn_tr(rows[c]), row0=int(c[0]), mm_patch=f["patch"], mm_cls=f["cls"], mm_mp=f["mp"]) for g, c in enumerate(cut)}, f"save_{tag}")
    a = np.load(f["cls"]).astype(np.float32); b = FEAT["train"][rows, :DM].astype(np.float32)
    cos = float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).min())
    RES[f"save_{tag}"] = {"seconds": round(time.time() - t, 1), "workers": st, "cls_vs_stored_cos_min": cos, "GB": round(os.path.getsize(f["patch"]) / 1e9, 2)}
    print(f"saved {tag}: {n} images, {RES[f'save_{tag}']['GB']} GB, CLS vs stored min cos {cos:.7f}", flush=True); save10()
    assert DRYRUN or cos > 0.99, "re-run features differ from the full run: stop"
class Store:
    """learning images of a level: CLS / mean patch in RAM, patch tokens memmapped (fp16); position j = j-th image of ROWS."""
    def __init__(s, segs):
        s.P, s.idx = [], []; C_, M_, R_ = [], [], []
        for d, tag in segs:
            ids = np.load(f"{d}/ids_{tag}.npy"); assert (ids == TR[SEG[tag]]).all(), tag
            s.P.append(np.load(f"{d}/patch_{tag}.npy", mmap_mode="r")); C_.append(np.load(f"{d}/cls_{tag}.npy")); M_.append(np.load(f"{d}/mp_{tag}.npy")); R_.append(SEG[tag])
        s.cls, s.mp, s.rows = np.concatenate(C_), np.concatenate(M_), np.concatenate(R_); s.off = np.cumsum([0] + [len(r) for r in R_])
    def patches(s, js):
        js = np.asarray(js); out = np.empty((len(js), NPI, DM), np.float16)
        for k, P in enumerate(s.P):
            m = (js >= s.off[k]) & (js < s.off[k + 1]); w = np.where(m)[0]
            if len(w): o = np.argsort(js[w]); out[w[o]] = P[js[w][o] - s.off[k]]
        return out
def tdev(a, d=None): return torch.as_tensor(np.asarray(a, np.float64), device=d or dv)
def lw(S, dif):
    d = S.shape[0]; tr = torch.trace(S); I = torch.eye(d, dtype=S.dtype, device=S.device); return torch.cat([torch.linalg.solve(S + e * tr / d * I, dif.T) for e in EPSG], 1)
def rp(d, dev): g = torch.Generator(device=dev).manual_seed(0 * 100003 + d); return torch.randn(DM, d, generator=g, device=dev)
def l_stats(st, pos, Y):
    """fp64 sums of the raw patches and of ReLU(p R) over the given positions, split over the GPUs (one thread each)."""
    parts = np.array_split(np.asarray(pos), len(DEVS)); res = [None] * len(DEVS)
    def work(i):
        d = DEVS[i]; R = rp(D3, d); z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=d)
        a = {"nP": 0.0, "sp": z(DM), "spp": z(DM, DM), "cps": z(C, DM), "cn": z(C), "sh": z(D3), "shh": z(D3, D3), "cph": z(C, D3)}
        for b0 in range(0, len(parts[i]), 32):
            js = parts[i][b0:b0 + 32]; p = torch.from_numpy(st.patches(js)).to(d).float(); y = torch.tensor(Y[js], dtype=torch.float64, device=d); b = len(js)
            X = p.reshape(-1, DM); ps = p.sum(1).double(); a["nP"] += X.shape[0]; a["sp"] += ps.sum(0); a["spp"] += (X.T @ X).double(); a["cps"] += y.T @ ps; a["cn"] += y.sum(0)
            h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1).double(); a["sh"] += hs.sum(0); a["shh"] += (h.T @ h).double(); a["cph"] += y.T @ hs; del h, X, p
        res[i] = a
    th = [threading.Thread(target=work, args=(i,)) for i in range(len(DEVS))]; [x.start() for x in th]; [x.join() for x in th]
    return {k: sum((r[k].to(dv) if torch.is_tensor(r[k]) else r[k]) for r in res) for k in res[0]}
def heads(S_):
    nP = float(S_["nP"]); cn = S_["cn"].clamp(min=1); out = {}
    mu = S_["sp"] / nP; Sp = S_["spp"] / nP - torch.outer(mu, mu); dif = S_["cps"] / (NPI * cn)[:, None] - mu[None]
    P0 = tdev(PCA["W"]); out["pca0"] = (lw(P0.T @ Sp @ P0, dif @ P0), tdev(PCA["mu"]), P0); out["raw"] = (lw(Sp, dif), None, None)
    mh = S_["sh"] / nP; Sh = S_["shh"] / nP - torch.outer(mh, mh); out[f"rp{D3}"] = (lw(Sh, S_["cph"] / (NPI * cn)[:, None] - mh[None]), None, None); return out
VMAP = {"L[V0]": "pca0", "L[V2]": "raw", "L[V3-8192]": f"rp{D3}"}
def score_heads(st, pos, HD):
    """top-k mean scores (k = 1, 3) for every eps of every head, on GPU 0."""
    out = {(k, kk): [] for k in HD for kk in KS}; Rm = rp(D3, dv)
    for b0 in range(0, len(pos), 32):
        p = torch.from_numpy(st.patches(pos[b0:b0 + 32])).to(dv).float()
        for k, (W, mu, P) in HD.items():
            f = (p - mu.float()) @ P.float() if P is not None else torch.relu(p @ Rm) if k.startswith("rp") else p; top = (f @ W.float()).topk(3, dim=1).values
            out[(k, 1)].append(top[:, 0].cpu().numpy()); out[(k, 3)].append(top.mean(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
def train_ap(st, F, Hh, Y):
    LRS_AP = [1e-4, 3e-4, 1e-3]; EP = 30 if not DRYRUN else 4; WU = 2 if not DRYRUN else 1; BSZ = 128 if not DRYRUN else 4; cuda = dv.type == "cuda"
    M = {}
    for i, lr in enumerate(LRS_AP):
        torch.manual_seed(0); d = DEVS[i % len(DEVS)]; m = AP(DM).to(d); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
        nb = math.ceil(len(F) / BSZ); T, Wu = EP * nb, WU * nb
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, T=T, Wu=Wu: (s + 1) / Wu if s < Wu else 0.5 * (1 + math.cos(math.pi * (s - Wu) / max(1, T - Wu))))
        M[lr] = {"m": m, "d": d, "opt": opt, "sch": sch, "sc": torch.amp.GradScaler("cuda", enabled=cuda), "curve": {}, "best": (-1, None, None, None)}
    RES["AP_params"] = sum(p.numel() for p in M[LRS_AP[0]]["m"].parameters()); print("AP parameters", RES["AP_params"], flush=True)
    hp = st.patches(Hh); hc = st.cls[Hh]; Yh = Y[Hh].astype(np.uint8); HG = {}
    for d in set(x["d"] for x in M.values()): HG[d] = (torch.from_numpy(hp).to(d), torch.from_numpy(hc).to(d)) if hp.nbytes < 6e9 else None
    del hp
    q = queue.Queue(maxsize=4); gen = np.random.RandomState(0); lossf = torch.nn.BCEWithLogitsLoss()
    def producer():
        for ep in range(1, EP + 1):
            perm = gen.permutation(F)
            for b0 in range(0, len(perm), BSZ): js = perm[b0:b0 + BSZ]; q.put((ep, torch.from_numpy(st.patches(js)).pin_memory() if cuda else torch.from_numpy(st.patches(js)), torch.from_numpy(st.cls[js]), torch.from_numpy(Y[js].astype(np.float32))))
            q.put((ep, None, None, None))
    threading.Thread(target=producer, daemon=True).start(); t0 = time.time(); TT = {"train": 0.0, "eval": 0.0}
    def logits(m, d, P, Cc):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda): return m(Cc.float(), P.float()).float()
    for ep in range(1, EP + 1):
        t = time.time(); m_ = [v["m"].train() for v in M.values()]
        while True:
            e_, p, c, y = q.get()
            if p is None: break
            dd = {d: (p.to(d, non_blocking=True), c.to(d), y.to(d)) for d in set(x["d"] for x in M.values())}
            for v in M.values():
                P_, C_, Y_ = dd[v["d"]]; v["opt"].zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda): out = v["m"](C_.float(), P_.float())
                v["sc"].scale(lossf(out.float(), Y_)).backward(); v["sc"].step(v["opt"]); v["sc"].update(); v["sch"].step()
        if cuda: [torch.cuda.synchronize(d) for d in DEVS]
        TT["train"] += time.time() - t
        if ep % 2 == 0 or DRYRUN:
            t = time.time()
            for lr, v in M.items():
                v["m"].eval(); outs = []
                for b0 in range(0, len(Hh), 256):
                    if HG[v["d"]] is not None: P_, C_ = HG[v["d"]][0][b0:b0 + 256], HG[v["d"]][1][b0:b0 + 256]
                    else: P_, C_ = torch.from_numpy(st.patches(Hh[b0:b0 + 256])).to(v["d"]), torch.from_numpy(hc[b0:b0 + 256]).to(v["d"])
                    outs.append(logits(v["m"], v["d"], P_, C_).cpu().numpy())
                hz = np.concatenate(outs).astype(np.float64); ma = mAP(hz, Yh); v["curve"][ep] = ma
                if ma > v["best"][0]: v["best"] = (ma, ep, {k: x.detach().cpu().clone() for k, x in v["m"].state_dict().items()}, hz)
            TT["eval"] += time.time() - t; print(f"[AP] epoch {ep}: " + " ".join(f"lr {lr:g} hold {v['curve'][ep]:.2f}" for lr, v in M.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    bl = max(M, key=lambda lr: M[lr]["best"][0]); b = M[bl]["best"]
    RES["AP"] = {"curves": {str(lr): v["curve"] for lr, v in M.items()}, "selected": {"lr": bl, "epoch": b[1], "hold_mAP": b[0], "lr_at_grid_edge": bl in (LRS_AP[0], LRS_AP[-1]),
                 "epoch_at_edge": b[1] in (2, EP)}, "per_lr_best": {str(lr): {"epoch": v["best"][1], "hold_mAP": v["best"][0]} for lr, v in M.items()},
                 "seconds_train": round(TT["train"], 1), "seconds_holdout_eval": round(TT["eval"], 1), "epochs": EP, "batch": BSZ, "warmup_epochs": WU}
    torch.save(b[2], f"{WORK}/_ap_best.pt"); hz = b[3]; del M, HG; gc.collect(); torch.cuda.empty_cache() if cuda else None
    return hz
def zs(h): return (h.mean(0), h.std(0) + 1e-8)
def zz(a, s): return (a - s[0]) / s[1]
def run_level(lv, st, pred):
    t00 = time.time(); R = {"n": int(len(st.rows))}; Y = Ytr[st.rows]; hm = HOLD[st.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; R.update(n_fit=int(len(F)), n_hold=int(len(Hh)))
    RES["levels"] = RES.get("levels", {}); RES["levels"][lv] = R; Yh = Y[Hh].astype(np.uint8); print(lv, R, flush=True)
    with guard(f"{lv}_G_LP"):
        t = time.time(); X = np.concatenate([st.cls, st.mp], 1).astype(np.float32); Yf = Y.astype(np.float32)
        fg, sg = ridge_sel(X[F], Yf[F], X[Hh], Yh, X[F], Yf[F], grid=R_LAM); fl, sl = lp(X[F], Yf[F], X[Hh], Yh, X[F], Yf[F], f"LP-G {lv}")
        R["selected"] = {"G": sg, "LP-G": {k: v for k, v in sl.items() if k != "curves"}}; R["LP_curves"] = sl["curves"]; HS_ = {"G": fg(X[Hh]), "LP-G": fl(X[Hh])}; R["seconds_G_LP"] = round(time.time() - t, 1)
    with guard(f"{lv}_L"):
        t = time.time(); S_ = l_stats(st, F, Y); R["seconds_L_stats"] = round(time.time() - t, 1); HD = heads(S_); del S_; gc.collect()
        sc = score_heads(st, Hh, HD); R["seconds_L_total"] = round(time.time() - t, 1); LSEL = {}
        for v, k in VMAP.items():
            cand = {(e, kk): mAP(sc[(k, kk)][:, i * C:(i + 1) * C], Yh) for i, e in enumerate(EPSG) for kk in KS}; (e, kk) = max(cand, key=cand.get)
            LSEL[v] = (k, EPSG.index(e), kk); HS_[v] = sc[(k, kk)][:, EPSG.index(e) * C:(EPSG.index(e) + 1) * C].astype(np.float64)
            R["selected"][v] = {"eps": e, "k": kk, "hold_mAP": cand[(e, kk)], "eps_at_grid_edge": e in (EPSG[0], EPSG[-1])}
        out = {}
        for k, (W, mu, P) in HD.items():
            out[f"W_{k}"] = W.float().cpu().numpy()
            if P is not None: out[f"mu_{k}"] = mu.float().cpu().numpy(); out[f"P_{k}"] = P.float().cpu().numpy()
        np.savez(f"{WORK}/_r10_heads.npz", **out); del HD; torch.cuda.empty_cache() if dv.type == "cuda" else None
    with guard(f"{lv}_AP"):
        t = time.time(); HS_["AP"] = train_ap(st, F, Hh, Y); R["AP"] = RES.pop("AP"); R["AP"]["params"] = RES.pop("AP_params"); R["seconds_AP"] = round(time.time() - t, 1); save10()
    assert not FAILED, f"failed: {FAILED}"
    with guard(f"{lv}_testc"):
        t = time.time(); files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
        js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r10_heads.npz", pre=list(set(VMAP.values())), ap=f"{WORK}/_ap_best.pt") for g, c in enumerate(cut)}, f"testc_{lv}")
        cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); R["pass_testc"] = {"seconds": round(time.time() - t, 1), "workers": stt}
        XT = np.concatenate([cat("cls"), cat("mp")], 1).astype(np.float32); ref = VF["testc"][:, :DM].astype(np.float32); a = XT[:, :DM]
        R["testc_cls_vs_stored_cos_min"] = float(((a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min())
        T_ = {"AP": cat("ap").astype(np.float64), "G": fg(XT), "LP-G": fl(XT)}
        for v, (k, ie, kk) in LSEL.items(): T_[v] = cat(f"{k}_k{kk}")[:, ie * C:(ie + 1) * C].astype(np.float64)
    with guard(f"{lv}_report"):
        g_ = {x: mAP(zz(HS_["LP-G"], zs(HS_["LP-G"])) + x * zz(HS_["L[V3-8192]"], zs(HS_["L[V3-8192]"])), Yh) for x in A_GRID}; aP = max(g_, key=g_.get); R["selected"]["S[LP][V3-8192]_alpha"] = aP
        T_["S[LP][V3-8192]"] = zz(T_["LP-G"], zs(HS_["LP-G"])) + aP * zz(T_["L[V3-8192]"], zs(HS_["L[V3-8192]"]))
        T_["z(AP)+z(L[V3-8192])"] = zz(T_["AP"], zs(HS_["AP"])) + zz(T_["L[V3-8192]"], zs(HS_["L[V3-8192]"]))
        R["testc"] = {m: tab(s, EV["testc"]) for m, s in T_.items()}
        R["ci"] = boot(T_, EV["testc"], [("L[V3-8192]", "AP"), ("AP", "LP-G"), ("AP", "L[V0]"), ("z(AP)+z(L[V3-8192])", "AP")])
        for m, v in R["testc"].items(): print(f"[{lv}] {m:22s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
        TA = R["testc"]
        for k, (a_, b_, th) in pred.items():
            dd = TA[a_]["all"] - TA[b_]["all"]; RES["predictions"][k] = {"diff": dd, "thr": th, "pass": bool(dd >= th)}; print(k, round(dd, 3), "->", "ĐÚNG" if dd >= th else "SAI")
        np.savez_compressed(f"{WORK}/run10_{lv}_{BACKBONE}_testc_scores.npz", ids=TC, **{m: s.astype(np.float32) for m, s in T_.items()})
    R["seconds"] = round(time.time() - t00, 1); R["gpu_max_alloc_GB"] = max(torch.cuda.max_memory_allocated(d) for d in DEVS) / 1e9 if dv.type == "cuda" else 0; save10()
if KIND in ("a9", "p2"):
    with guard("save"): save_patches("a" if KIND == "a9" else "b")
    assert "save" not in FAILED, "save failed: stop"
if KIND in ("a9", "l18"):
    PCA_F = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/pca.npz", recursive=True)); PCA_F = ([x for x in PCA_F if FEATS_HINT in x] or PCA_F)[0]; PCA = np.load(PCA_F)
    assert hashlib.sha256(open(PCA_F, "rb").read()).hexdigest() == RES["checks"]["pca_sha256"], "PCA basis differs from the full run"
    if KIND == "a9": ST = Store([(WORK, "a")]); run_level("9k", ST, {"A1": ("L[V3-8192]", "AP", 0.0), "A3": ("AP", "LP-G", 1.0)})
    else:
        loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; ST = Store([(loc["a"], "a"), (loc["b"], "b")])
        run_level("18k", ST, {"A2": ("L[V3-8192]", "AP", -1.0)})
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f) and not f.endswith("_ap_best.pt"): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["seconds_run10"] = round(time.time() - T10, 1)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run10"], "s")
