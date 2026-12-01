# RUN 16 (setup of part A, also used by RUN 17): holdout and test-C scores of every branch, rebuilt exactly as the runs that produced them
# (Runs 9 / 10 stored test-C scores only).  9k and 18k levels (RUN 10, no refit): L[RP 8192] (seed 0, RUN 10 eps / k) from the stored patch tokens,
# LP-G retrained with the RUN 10 configuration, AP = the stored best checkpoint of RUN 10.  72k (RUN 9, refit protocol): L[RP 8192] fit-only (holdout)
# and refit (test-C) from the RUN 9 part statistics, LP-G of Run 5 retrained fit-only (holdout) and on all rows (test-C), as RUN 9.
# One backbone pass over the 72k holdout + test-C scores every L head (9k, 18k, 72k fit-only, 72k refit) and both AP checkpoints; CLS / mean patch for LP-G.
# Checks: holdout mAP and test-C scores against Runs 9 / 10 (max |diff|). Output: run16_{level}_{backbone}_scores.npz (holdout rows + test-C) for every level.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("results_run10_{KIND}_", "results_run16h_").replace("r10_worker.py", "r15_worker.py"))
exec(open(f"{WORK}/r15_lib.py").read())
RES["run"] = "16-setup"; T16 = time.time(); cuda = dv.type == "cuda"; RES["checks"] = RES.get("checks", {}); RES["timings"] = {}; OUTS = {}
gj = lambda pat: sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True))
loc = {t: os.path.dirname(gj(f"patch_{t}.npy")[0]) for t in ("a", "b")}
J10 = {"9k": json.load(open(gj(f"results_run10_a9_{BACKBONE}.json")[0]))["levels"]["9k"], "18k": json.load(open(gj(f"results_run10_l18_{BACKBONE}.json")[0]))["levels"]["18k"]}
Z10 = {"9k": np.load(gj(f"run10_9k_{BACKBONE}_testc_scores.npz")[0]), "18k": np.load(gj(f"run10_18k_{BACKBONE}_testc_scores.npz")[0])}
APK = {lv: [x for x in gj("_ap_best.pt") if tag in x][0] for lv, tag in (("9k", "a9"), ("18k", "l18"))}; print("AP checkpoints", APK, flush=True)
WH, LV = {}, {}
for lv, segs in (("9k", ["a"]), ("18k", ["a", "b"])):
    with guard(f"{lv}_holdout"):
        t = time.time(); ST = Store([(loc[s_], s_) for s_ in segs]); Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8); sel = J10[lv]["selected"]
        S_ = stats_rp(ST, F, Y, [0]); W = heads_rp(S_, [0])[0]; del S_; ie = EPSG.index(sel["L[V3-8192]"]["eps"]); kk = int(sel["L[V3-8192]"]["k"]); WH[lv] = (W[:, ie * C:(ie + 1) * C].float(), kk); del W; gc.collect()
        HL = score_rp(ST, Hh, {0: WH[lv][0]})[(0, kk)].astype(np.float64)
        X = np.concatenate([ST.cls, ST.mp], 1).astype(np.float32); Yf = Y.astype(np.float32); sl = sel["LP-G"]; fp, _ = train(X[F], Yf[F], sl["lr"], sl.get("wd", 0.0), EPA, stop=sl["epoch"]); HP = fp(X[Hh])
        apm = AP(DM).to(dv).eval(); apm.load_state_dict(torch.load(APK[lv], map_location=dv)); outs = []
        for b0 in range(0, len(Hh), 128):
            P_ = torch.from_numpy(ST.patches(Hh[b0:b0 + 128])).to(dv); C_ = torch.from_numpy(ST.cls[Hh[b0:b0 + 128]]).to(dv)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda): outs.append(apm(C_.float(), P_.float()).float().cpu().numpy())
        HA = np.concatenate(outs).astype(np.float64); del apm
        RES["checks"][f"{lv}_hold_mAP_minus_run10"] = {"L": mAP(HL, Yh) - sel["L[V3-8192]"]["hold_mAP"], "LP-G": mAP(HP, Yh) - sl["hold_mAP"], "AP": mAP(HA, Yh) - J10[lv]["AP"]["selected"]["hold_mAP"]}
        LV[lv] = {"hold_rows": TR[ST.rows[Hh]], "fp": fp, "H": {"L": HL, "LP-G": HP, "AP": HA}}; RES["timings"][f"{lv}_holdout"] = round(time.time() - t, 1); print(lv, RES["checks"][f"{lv}_hold_mAP_minus_run10"], flush=True)
        del ST, X; gc.collect(); torch.cuda.empty_cache() if cuda else None; save10()
with guard("72k_heads"):
    t = time.time(); SUM = {}
    for f in gj("r9_p*.npz"):
        z = np.load(f); p = int(os.path.basename(f)[4:-4]); ids = np.load(f.replace(f"r9_p{p}.npz", f"r9_ids_p{p}.npy")); assert (ids == TR[(TR % NPARTS) == p]).all(), p
        for k in ("all|sh", "all|Sh", "all|nP", "hold|sh", "hold|Sh", "hold|nP", "all|ch", "hold|ch", "all|cn", "hold|cn", "all|n", "hold|n"): SUM[k] = SUM.get(k, 0) + z[k].astype(np.float64)
        del z; gc.collect()
    H72 = np.where(HOLD)[0]; Fi = np.where(~HOLD)[0]; assert SUM["all|n"] == len(TR) and SUM["hold|n"] == len(H72)
    J9 = json.load(open(gj(f"results_run9_{BACKBONE}.json")[0])); s9 = J9["selected"]["L[V3-8192]"]; ie9 = EPSG.index(s9["eps"]); k9 = int(s9["k"])
    def w72(sel_):
        a = {k: SUM[f"all|{k}"] - (SUM[f"hold|{k}"] if sel_ == "fit" else 0) for k in ("sh", "Sh", "nP", "ch", "cn")}; nP = float(a["nP"]); mu = torch.tensor(a["sh"] / nP, device=dv)
        Sg = torch.tensor(a["Sh"], device=dv) / nP - torch.outer(mu, mu); dif = torch.tensor(a["ch"], device=dv) / (NPI * torch.tensor(a["cn"], device=dv).clamp(min=1))[:, None] - mu[None]
        d = Sg.shape[0]; e = EPSG[ie9]; return torch.linalg.solve(Sg + e * torch.trace(Sg) / d * torch.eye(d, dtype=Sg.dtype, device=dv), dif.T).float()
    W72F, W72A = w72("fit"), w72("all"); del SUM; gc.collect(); RES["timings"]["72k_heads"] = round(time.time() - t, 1); RES["selected_run9_L"] = s9
with guard("pass"):   # all L heads share the seed-0 projection: one weight matrix [W_9k | W_18k | W_72k fit-only | W_72k refit], columns scored independently
    t = time.time(); WCAT = [WH["9k"][0], WH["18k"][0], W72F, W72A]; np.savez(f"{WORK}/_r16_heads.npz", **{f"W_rp{D3}s0": torch.cat(WCAT, 1).cpu().numpy()})
    files = [fname("train2014", TR[r]) for r in H72] + [fname("train2014", i) for i in TC]; nh = len(H72); cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r16_heads.npz", pre=[f"rp{D3}s0"], ap=None, aps={"ap9": APK["9k"], "ap18": APK["18k"]}) for g, c in enumerate(cut)}, "pass")
    cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); RES["pass"] = {"seconds": round(time.time() - t, 1), "workers": stt}
    LK = {k_: cat(f"rp{D3}s0_k{k_}") for k_ in KS}; X2 = np.concatenate([cat("cls"), cat("mp")], 1).astype(np.float32); AP2 = {"9k": cat("ap9"), "18k": cat("ap18")}
    ref = np.concatenate([FEAT["train"][H72], VF["testc"]])[:, :DM].astype(np.float32); a_ = X2[:, :DM]
    RES["checks"]["pass_cls_vs_stored_cos_min"] = float(((a_ * ref).sum(1) / (np.linalg.norm(a_, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min()); save10()
    colL = lambda j, k_: LK[k_][:, j * C:(j + 1) * C].astype(np.float64)
with guard("assemble"):
    t = time.time(); XT = X2[nh:]
    for j, lv in enumerate(("9k", "18k")):
        kk = WH[lv][1]; T = {"L": colL(j, kk)[nh:], "LP-G": LV[lv]["fp"](XT), "AP": AP2[lv][nh:].astype(np.float64)}
        RES["checks"][f"{lv}_testc_maxabs_minus_run10"] = {"L": float(np.abs(T["L"] - Z10[lv]["L[V3-8192]"]).max()), "LP-G": float(np.abs(T["LP-G"] - Z10[lv]["LP-G"]).max()), "AP": float(np.abs(T["AP"] - Z10[lv]["AP"]).max())}
        RES["checks"][f"{lv}_testc_all_mAP_minus_run10"] = {m: tab(T[m], EV["testc"])["all"] - tab(Z10[lv][r_].astype(np.float64), EV["testc"])["all"] for m, r_ in (("L", "L[V3-8192]"), ("LP-G", "LP-G"), ("AP", "AP"))}
        OUTS[lv] = {"hold_ids": LV[lv]["hold_rows"], **{f"hold_{m}": v for m, v in LV[lv]["H"].items()}, **{f"testc_{m}": v for m, v in T.items()}}
    Yh72 = Ytr[H72].astype(np.uint8); HL72 = colL(2, k9)[:nh]; TLF = colL(2, k9)[nh:]; TLA = colL(3, k9)[nh:]
    X = FEAT["train"].astype(np.float32); Yf = Ytr.astype(np.float32); XTs = VF["testc"].astype(np.float32)
    J5 = json.load(open(gj(f"results_run5_{BACKBONE}.json")[0]))["A2"]["selected"]["used"]
    fh, _ = train(X[Fi], Yf[Fi], J5["lr"], J5["wd"], J5["schedule"], stop=J5["epoch"]); fa, _ = train(X, Yf, J5["lr"], J5["wd"], J5["schedule"], stop=J5["epoch"])
    HP72, TP72 = fh(X[H72]), fa(XTs); TPF = fh(XTs)
    Z9 = np.load(gj(f"run9_{BACKBONE}_testc_scores.npz")[0])
    RES["checks"]["72k"] = {"L_fit_hold_mAP_minus_run9": mAP(HL72, Yh72) - s9["hold_mAP"], "L_refit_testc_maxabs_minus_run9": float(np.abs(TLA - Z9["L[V3-8192]"]).max()),
                            "L_refit_testc_all_minus_run9": tab(TLA, EV["testc"])["all"] - tab(Z9["L[V3-8192]"].astype(np.float64), EV["testc"])["all"],
                            "LP-G_testc_maxabs_minus_run9": float(np.abs(TP72 - Z9["LP-G"]).max()), "LP-G_testc_all_minus_run9": tab(TP72, EV["testc"])["all"] - tab(Z9["LP-G"].astype(np.float64), EV["testc"])["all"]}
    OUTS["72k"] = {"hold_ids": TR[H72], "hold_L": HL72, "hold_LP-G": HP72, "testc_L": TLA, "testc_L_fitonly": TLF, "testc_LP-G": TP72, "testc_LP-G_fitonly": TPF}
    for lv, d in OUTS.items(): np.savez_compressed(f"{WORK}/run16_{lv}_{BACKBONE}_scores.npz", testc_ids=TC, **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in d.items()})
    RES["timings"]["assemble"] = round(time.time() - t, 1); print("checks", {k: v for k, v in RES["checks"].items() if k != "parts_cover"}, flush=True)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f) and not f.endswith(".pt"): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["seconds_run16h"] = round(time.time() - T16, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"])
