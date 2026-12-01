# RUN 11: comparison at matched capacity, 18k level, both backbones, same no-refit protocol as RUN 10, learning from the patches saved by RUN 10 (a9 + p2).
#  AP-S (~0.7 M) and AP-M (~1.5 M) trained here (grid lr {1e-4, 3e-4, 1e-3}, wd 0.01, 30 epochs, cosine, 2 warm-up epochs, batch 128, seed 0, same data
#  order as RUN 10); AP-L (RUN 10 model, 7.15 M) retrained only to time it (its scores are RUN 10's). L[V0], L[V2], L[V3 RP 8192]: test-C scores of RUN 10
#  (l18 notebook), statistics and solve re-timed here on one GPU. Test-C scores of AP-S / AP-M by a backbone pass (as RUN 10).
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("r10_worker.py", "r11_worker.py").replace("results_run10_{KIND}_", "results_run11_"))
exec(open(f"{W_}/r11_ap.py").read()); cuda = dv.type == "cuda"; RES["run"] = 11; RES["timing"] = {}; TM = RES["timing"]
loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; ST = Store([(loc["a"], "a"), (loc["b"], "b")])
Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8); RES["level"] = {"n": int(len(ST.rows)), "n_fit": int(len(F)), "n_hold": int(len(Hh))}
R10 = np.load(sorted(glob.glob(f"{INPUT}/**/run10_18k_{BACKBONE}_testc_scores.npz", recursive=True))[0]); assert (R10["ids"] == TC).all()
PCA_F = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/pca.npz", recursive=True)); PCA = np.load(([x for x in PCA_F if FEATS_HINT in x] or PCA_F)[0])
RES["params"] = {k: sum(p.numel() for p in APx(DM, **c).parameters()) for k, c in CFG11.items()}; RES["config"] = CFG11
RES["params"].update({"L[V3-8192] (D x 80)": D3 * C, "L[V2] (768 x 80)": DM * C, "L[V0] (256 x 80)": PCA["W"].shape[1] * C,
                      "fixed random projection 768 x 8192 (not learned)": DM * D3, "fixed PCA basis 768 x 256 (not learned)": int(PCA["W"].size)}); print("params", RES["params"], flush=True); save10()
def sync():
    if cuda: torch.cuda.synchronize(dv)
with guard("time_L"):   # one GPU; each batch read once (read time apart), then each variant's GPU work timed with CUDA synchronisation
    R = rp(D3, dv); z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dv)
    A = {k: {"nP": 0.0, "s": z(d), "S": z(d, d), "c": z(C, d), "cn": z(C)} for k, d in (("raw", DM), ("rp", D3))}; tt = {"read": 0.0, "raw": 0.0, "rp": 0.0}
    for b0 in range(0, len(F), 32):
        js = F[b0:b0 + 32]; t = time.time(); pnp = ST.patches(js); tt["read"] += time.time() - t
        for k in ("raw", "rp"):
            sync(); t = time.time(); p = torch.from_numpy(pnp).to(dv).float(); y = torch.tensor(Y[js], dtype=torch.float64, device=dv); X = p.reshape(-1, DM); b = len(js)
            h = X if k == "raw" else torch.relu(X @ R); d_ = h.shape[1]; hs = h.view(b, NPI, d_).sum(1).double(); a = A[k]
            a["nP"] += X.shape[0]; a["s"] += hs.sum(0); a["S"] += (h.T @ h).double(); a["c"] += y.T @ hs; a["cn"] += y.sum(0); del h, X, p; sync(); tt[k] += time.time() - t
    def prepS(a): mu = a["s"] / a["nP"]; return a["S"] / a["nP"] - torch.outer(mu, mu), a["c"] / (NPI * a["cn"].clamp(min=1))[:, None] - mu[None]
    sv = {}
    for nm, k, P in (("L[V0]", "raw", tdev(PCA["W"])), ("L[V2]", "raw", None), ("L[V3-8192]", "rp", None)):
        sync(); t = time.time(); S_, dif = prepS(A[k]); W = lw(P.T @ S_ @ P, dif @ P) if P is not None else lw(S_, dif); sync(); sv[nm] = round(time.time() - t, 2); del W
    TM["L"] = {"n_gpu": 1, "disk_read_s": round(tt["read"], 1), "stats_768_gpu_s (shared by V0 and V2)": round(tt["raw"], 1), "stats_rp8192_gpu_s": round(tt["rp"], 1), "solve_8eps_gpu_s": sv,
               "note": "statistics over the fit images of the 18k level; holdout and test-C scoring times: RUN 10 / RUN 8"}
    print("L timing", TM["L"], flush=True); del A, R; torch.cuda.empty_cache() if cuda else None; save10()
def train_multi(specs):
    EP = 30 if not DRYRUN else 4; WU = 2 if not DRYRUN else 1; BSZ = 128 if not DRYRUN else 4; M = {}
    for nm, lr, d in specs:
        torch.manual_seed(0); m = APx(DM, **CFG11[nm]).to(d); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); nb = math.ceil(len(F) / BSZ); T, Wu = EP * nb, WU * nb
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, T=T, Wu=Wu: (s + 1) / Wu if s < Wu else 0.5 * (1 + math.cos(math.pi * (s - Wu) / max(1, T - Wu))))
        M[(nm, lr)] = {"m": m, "d": d, "opt": opt, "sch": sch, "sc": torch.amp.GradScaler("cuda", enabled=cuda), "curve": {}, "best": (-1, None, None), "ev": [], "t_train": 0.0, "t_eval": 0.0}
    devs = sorted(set(v["d"] for v in M.values()), key=str); hp = ST.patches(Hh); hc = ST.cls[Hh]; HG = {d: (torch.from_numpy(hp).to(d), torch.from_numpy(hc).to(d)) for d in devs}; del hp
    q = queue.Queue(maxsize=4); gen = np.random.RandomState(0); lossf = torch.nn.BCEWithLogitsLoss(); TT = {"wall": 0.0, "transfer": 0.0}
    def producer():
        for ep in range(1, EP + 1):
            perm = gen.permutation(F)
            for b0 in range(0, len(perm), BSZ): js = perm[b0:b0 + BSZ]; q.put((torch.from_numpy(ST.patches(js)).pin_memory() if cuda else torch.from_numpy(ST.patches(js)), torch.from_numpy(ST.cls[js]), torch.from_numpy(Y[js].astype(np.float32))))
            q.put((None, None, None))
    threading.Thread(target=producer, daemon=True).start(); t0 = time.time()
    for ep in range(1, EP + 1):
        for v in M.values(): v["m"].train()
        while True:
            p, c, y = q.get()
            if p is None: break
            dd = {d: (p.to(d, non_blocking=True), c.to(d), y.to(d)) for d in devs}
            for v in M.values():
                P_, C_, Y_ = dd[v["d"]]
                if cuda:
                    with torch.cuda.device(v["d"]): e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
                else: tc = time.time()
                v["opt"].zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda): out = v["m"](C_.float(), P_.float())
                v["sc"].scale(lossf(out.float(), Y_)).backward(); v["sc"].step(v["opt"]); v["sc"].update(); v["sch"].step()
                if cuda:
                    with torch.cuda.device(v["d"]): e1.record()
                    v["ev"].append((e0, e1))
                else: v["t_train"] += time.time() - tc
        if cuda:
            for d in devs: torch.cuda.synchronize(d)
            for v in M.values(): v["t_train"] += sum(a.elapsed_time(b) for a, b in v["ev"]) / 1000; v["ev"] = []
        if ep % 2 == 0 or DRYRUN:
            for (nm, lr), v in M.items():
                if cuda: torch.cuda.synchronize(v["d"])
                t = time.time(); v["m"].eval(); outs = []
                for b0 in range(0, len(Hh), 256):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda): outs.append(v["m"](HG[v["d"]][1][b0:b0 + 256].float(), HG[v["d"]][0][b0:b0 + 256].float()).float().cpu().numpy())
                ma = mAP(np.concatenate(outs).astype(np.float64), Yh); v["curve"][ep] = ma; v["t_eval"] += time.time() - t
                if ma > v["best"][0]: v["best"] = (ma, ep, {k: x.detach().cpu().clone() for k, x in v["m"].state_dict().items()})
            print(f"[AP] epoch {ep}: " + " ".join(f"{nm} {lr:g} {v['curve'][ep]:.2f}" for (nm, lr), v in M.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    TT["wall"] = round(time.time() - t0, 1); return M, TT, EP
with guard("train"):
    G2 = DEVS if cuda else [dv, dv]
    specs = [("AP-L", 1e-4, G2[0]), ("AP-L", 3e-4, G2[0]), ("AP-L", 1e-3, G2[-1])] + [("AP-S", lr, G2[0]) for lr in (1e-4, 3e-4, 1e-3)] + [("AP-M", lr, G2[-1]) for lr in (1e-4, 3e-4, 1e-3)]
    M, TT, EP = train_multi(specs); RES["AP"] = {"wall_s_all_models_together": TT["wall"], "epochs": EP, "per_model": {}}
    for (nm, lr), v in M.items(): RES["AP"]["per_model"][f"{nm}|{lr:g}"] = {"curve": v["curve"], "best_epoch": v["best"][1], "best_hold_mAP": v["best"][0], "train_gpu_s_30ep": round(v["t_train"], 1),
                                                                            "holdout_eval_gpu_s": round(v["t_eval"], 1), "device": str(v["d"])}
    SEL = {}
    for nm in CFG11:
        lr = max([l for (n, l) in M if n == nm], key=lambda l: M[(nm, l)]["best"][0]); b = M[(nm, lr)]["best"]; grid = [M[(nm, l)] for (n, l) in M if n == nm]
        SEL[nm] = {"lr": lr, "epoch": b[1], "hold_mAP": b[0], "lr_at_grid_edge": lr in (1e-4, 1e-3), "epoch_at_edge": b[1] in (2, EP), "train_gpu_s_selected_30ep": round(M[(nm, lr)]["t_train"], 1),
                   "train_gpu_s_selected_to_chosen_epoch": round(M[(nm, lr)]["t_train"] * b[1] / EP, 1), "train_gpu_s_grid": round(sum(v["t_train"] for v in grid), 1),
                   "holdout_eval_gpu_s_grid": round(sum(v["t_eval"] for v in grid), 1)}
        if nm != "AP-L": torch.save(b[2], f"{WORK}/_ap11_{nm}.pt")
    RES["AP"]["selected"] = SEL; print("selected", SEL, flush=True); del M; gc.collect(); torch.cuda.empty_cache() if cuda else None; save10()
assert not FAILED, f"failed: {FAILED}: stop"
with guard("testc"):
    t = time.time(); files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], models={nm: (CFG11[nm], f"{WORK}/_ap11_{nm}.pt") for nm in ("AP-S", "AP-M")}) for g, c in enumerate(cut)}, "testc11")
    cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); RES["testc_pass"] = {"seconds": round(time.time() - t, 1), "workers": stt}
    a = cat("cls").astype(np.float32); ref = VF["testc"][:, :DM].astype(np.float32); RES["checks"]["testc_cls_vs_stored_cos_min"] = float(((a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min())
    T_ = {"L[V0]": R10["L[V0]"], "L[V2]": R10["L[V2]"], "L[V3-8192]": R10["L[V3-8192]"], "AP-S": cat("AP-S"), "AP-M": cat("AP-M"), "AP-L": R10["AP"]}; T_ = {k: v.astype(np.float64) for k, v in T_.items()}
with guard("report"):
    RES["testc"] = {m: tab(s, EV["testc"]) for m, s in T_.items()}
    RES["ci"] = boot(T_, EV["testc"], [("L[V3-8192]", "AP-S"), ("L[V3-8192]", "AP-M"), ("L[V3-8192]", "AP-L"), ("AP-S", "AP-L")])
    for m, v in RES["testc"].items(): print(f"{m:12s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    d = RES["testc"]["L[V3-8192]"]["all"] - RES["testc"]["AP-S"]["all"]; RES["predictions"]["C1"] = {"diff": d, "thr": 0.0, "pass": bool(d >= 0)}; print("C1", round(d, 3), "->", "ĐÚNG" if d >= 0 else "SAI")
    RES["checks"]["AP-L_retrain_vs_run10_hold"] = "see AP.selected['AP-L'] vs RUN 10 l18 AP.selected"
    np.savez_compressed(f"{WORK}/run11_18k_{BACKBONE}_testc_scores.npz", ids=TC, **{k: T_[k].astype(np.float32) for k in ("AP-S", "AP-M")})
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["seconds_run11"] = round(time.time() - T10, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run11"], "s")
