# RUN 15 A: three seeds of the random projection W of L[RP 8192] (seed 0 = RUN 10), 18k level of RUN 10, no-refit protocol (same rows, holdout, test-C).
#  From the stored RUN 10 patch tokens: fit statistics of every seed, eps and k chosen again on the holdout for every seed; test-C by one backbone pass.
#  Per seed: L[RP 8192]; S[LP] = z(LP-G) + alpha z(L) (LP-G of RUN 10: stored test-C scores, holdout scores of the same model retrained as in RUN 10);
#  z(AP) + alpha z(L) with the stored RUN 10 AP (test-C scores of RUN 10, holdout scores of the stored best AP checkpoint); alpha on the holdout (A_GRID).
# RUN 15 D (DINOv2-B only): qualitative export for seed 0 (rule-based image choice, score maps w_c . phi(p_i), z scores, boxes, png + npz + json + preview).
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("results_run10_{KIND}_", "results_run15a_").replace("r10_worker.py", "r15_worker.py"))
exec(open(f"{WORK}/r15_lib.py").read())
RES["run"] = "15A"; SEEDS = [0, 1, 2]; T15 = time.time(); cuda = dv.type == "cuda"
loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; ST = Store([(loc["a"], "a"), (loc["b"], "b")])
J10 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run10_l18_{BACKBONE}.json", recursive=True))[0]))["levels"]["18k"]; SEL10 = J10["selected"]
Z = np.load(sorted(glob.glob(f"{INPUT}/**/run10_18k_{BACKBONE}_testc_scores.npz", recursive=True))[0]); assert (Z["ids"] == TC).all()
APCK = sorted(glob.glob(f"{INPUT}/**/_ap_best.pt", recursive=True)); APCK = ([x for x in APCK if "l18" in x] or APCK)[0]; print("AP checkpoint", APCK, flush=True)
Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8); RES["n"] = {"images": int(len(Y)), "fit": int(len(F)), "hold": int(len(Hh))}
RES["checks"] = RES.get("checks", {}); RES["selected"] = {}; RES["timings"] = RES.get("timings", {})
with guard("L_stats"):
    t = time.time(); S_ = stats_rp(ST, F, Y, SEEDS); RES["timings"]["L_stats_3seeds"] = round(time.time() - t, 1)
    t = time.time(); WALL = heads_rp(S_, SEEDS); del S_; gc.collect(); torch.cuda.empty_cache() if cuda else None; RES["timings"]["L_solve_3seeds"] = round(time.time() - t, 1)
with guard("L_holdout"):
    t = time.time(); sc = score_rp(ST, Hh, WALL); RES["timings"]["L_holdout_scoring_3seeds"] = round(time.time() - t, 1); WSEL, HL, SELK = {}, {}, {}
    for s in SEEDS:
        ie, kk, hm_, cand = select_ek(sc, s, Yh); e = EPSG[ie]; SELK[s] = (ie, kk); WSEL[s] = WALL[s][:, ie * C:(ie + 1) * C].float()
        HL[s] = sc[(s, kk)][:, ie * C:(ie + 1) * C].astype(np.float64); RES["selected"][f"seed{s}"] = {"eps": e, "k": kk, "hold_mAP": hm_, "eps_at_grid_edge": e in (EPSG[0], EPSG[-1])}
    s10 = SEL10["L[V3-8192]"]; RES["checks"]["seed0_selection_equals_run10"] = bool(RES["selected"]["seed0"]["eps"] == s10["eps"] and RES["selected"]["seed0"]["k"] == s10["k"])
    RES["checks"]["seed0_hold_mAP_minus_run10"] = RES["selected"]["seed0"]["hold_mAP"] - s10["hold_mAP"]; print("selected", RES["selected"], RES["checks"], flush=True); del WALL, sc; gc.collect(); save10()
with guard("AP_LP_holdout"):
    t = time.time(); apm = AP(DM).to(dv).eval(); apm.load_state_dict(torch.load(APCK, map_location=dv)); outs = []
    for b0 in range(0, len(Hh), 128):
        P_ = torch.from_numpy(ST.patches(Hh[b0:b0 + 128])).to(dv); C_ = torch.from_numpy(ST.cls[Hh[b0:b0 + 128]]).to(dv)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda): outs.append(apm(C_.float(), P_.float()).float().cpu().numpy())
    HA = np.concatenate(outs).astype(np.float64); del apm; RES["checks"]["AP_hold_mAP_minus_run10"] = mAP(HA, Yh) - J10["AP"]["selected"]["hold_mAP"]
    X = np.concatenate([ST.cls, ST.mp], 1).astype(np.float32); Yf = Y.astype(np.float32); sl = SEL10["LP-G"]
    fp, _ = train(X[F], Yf[F], sl["lr"], sl.get("wd", 0.0), EPA, stop=sl["epoch"]); HP = fp(X[Hh]); RES["checks"]["LP-G_hold_mAP_minus_run10"] = mAP(HP, Yh) - sl["hold_mAP"]
    RES["timings"]["AP_LP_holdout"] = round(time.time() - t, 1); print("checks", RES["checks"], flush=True); save10()
with guard("testc"):
    t = time.time(); np.savez(f"{WORK}/_r15_heads.npz", **{f"W_rp{D3}s{s}": WSEL[s].cpu().numpy() for s in SEEDS}); files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r15_heads.npz", pre=[f"rp{D3}s{s}" for s in SEEDS], ap=None) for g, c in enumerate(cut)}, "testc")
    cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); RES["pass_testc"] = {"seconds": round(time.time() - t, 1), "workers": stt}
    a = cat("cls").astype(np.float32); ref = VF["testc"][:, :DM].astype(np.float32)
    RES["checks"]["testc_cls_vs_stored_cos_min"] = float(((a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min())
    TL = {s: cat(f"rp{D3}s{s}_k{SELK[s][1]}").astype(np.float64) for s in SEEDS}; TA, TP = Z["AP"].astype(np.float64), Z["LP-G"].astype(np.float64)
    RES["checks"]["seed0_testc_L_maxabs_minus_run10"] = float(np.abs(TL[0] - Z["L[V3-8192]"].astype(np.float64)).max()); print("checks", RES["checks"], flush=True); save10()
with guard("report"):
    t = time.time(); T_ = {"AP": TA, "LP-G": TP}; zA, zP = zs(HA), zs(HP); RES["alpha"] = {}
    for s in SEEDS:
        zL = zs(HL[s]); T_[f"L s{s}"] = TL[s]
        g_ = {x: mAP(zz(HP, zP) + x * zz(HL[s], zL), Yh) for x in A_GRID}; aP = max(g_, key=g_.get); T_[f"S[LP] s{s}"] = zz(TP, zP) + aP * zz(TL[s], zL)
        g_ = {x: mAP(zz(HA, zA) + x * zz(HL[s], zL), Yh) for x in A_GRID}; aA = max(g_, key=g_.get); T_[f"zAP+zL s{s}"] = zz(TA, zA) + aA * zz(TL[s], zL)
        RES["alpha"][f"seed{s}"] = {"S[LP]": aP, "zAP+zL": aA}
        if s == 0: RES["checks"]["seed0_zAP+zL_alpha1_all_minus_run10"] = tab(zz(TA, zA) + zz(TL[0], zL), EV["testc"])["all"] - tab(Z["z(AP)+z(L[V3-8192])"].astype(np.float64), EV["testc"])["all"]
    RES["testc"] = {m: tab(v, EV["testc"]) for m, v in T_.items()}
    RES["ci"] = boot(T_, EV["testc"], [(f"zAP+zL s{s}", "AP") for s in SEEDS])
    for m, v in RES["testc"].items(): print(f"{m:16s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    al = {m: [RES["testc"][f"{m} s{s}"]["all"] for s in SEEDS] for m in ("L", "S[LP]", "zAP+zL")}
    RES["seed_summary_all"] = {m: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "max_minus_min": float(max(v) - min(v)), "values": v} for m, v in al.items()}
    a1 = RES["seed_summary_all"]["L"]["sd"]; a2 = RES["seed_summary_all"]["zAP+zL"]["max_minus_min"]
    a3 = {f"seed{s}": {"diff": RES["testc"][f"zAP+zL s{s}"]["all"] - RES["testc"]["AP"]["all"], "ci_low": RES["ci"][f"zAP+zL s{s} - AP"]["all"][0]} for s in SEEDS}
    RES["predictions"] = {"A1": {"sd": a1, "pass": bool(a1 <= 0.15)}, "A2": {"max_minus_min": a2, "pass": bool(a2 <= 0.20)}, "A3": {"per_seed": a3, "pass": bool(all(v["diff"] > 0 and v["ci_low"] > 0 for v in a3.values()))}}
    for k, v in RES["predictions"].items(): print(k, v, "->", "ĐÚNG" if v["pass"] else "SAI", flush=True)
    np.savez_compressed(f"{WORK}/run15a_18k_{BACKBONE}_testc_scores.npz", ids=TC, **{m: v.astype(np.float32) for m, v in T_.items()}); RES["timings"]["report"] = round(time.time() - t, 1); save10()
if BACKBONE == "dino":
    with guard("D_qualitative"):
        from PIL import Image
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t = time.time(); OD = f"{WORK}/run15d"; os.makedirs(OD, exist_ok=True); E_ = EV["testc"]; ncls = E_["Y"].sum(1); sm = ((E_["A"] < 96 ** 2) & E_["Y"]).any(1)
        PICK = []
        for gname, lo, hi in (("3-4", 3, 4), ("5+", 5, 10 ** 6)):
            PICK += [(int(i), gname) for i in [i for i in range(len(TC)) if lo <= ncls[i] <= hi and sm[i]][:4]]   # TC is sorted by image id
        ids = [int(TC[i]) for i, _ in PICK]; Jc = json.load(open(sorted(glob.glob(f"{INPUT}/**/instances_train2014.json", recursive=True))[0]))
        cats = sorted(Jc["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: k for k, c_ in enumerate(cats)}; IM = {im["id"]: im for im in Jc["images"] if im["id"] in ids}; BX = {}
        for a_ in Jc["annotations"]:
            if a_["image_id"] in IM and not a_["iscrowd"]: BX.setdefault((a_["image_id"], cid[a_["category_id"]]), []).append(a_["bbox"])
        del Jc; files = [fname("train2014", i) for i in ids]; n8 = len(files); fq = {k: f"{WORK}/_q_{k}.npy" for k in ("patch", "cls", "mp")}
        np.lib.format.open_memmap(fq["patch"], mode="w+", dtype=np.float16, shape=(n8, NPI, DM)).flush()
        for k in ("cls", "mp"): np.lib.format.open_memmap(fq[k], mode="w+", dtype=np.float16, shape=(n8, DM)).flush()
        cq = np.array_split(np.arange(n8), NGPU); run_workers({g: dict(mode="save", files=[files[i] for i in c], row0=int(c[0]), mm_patch=fq["patch"], mm_cls=fq["cls"], mm_mp=fq["mp"]) for g, c in enumerate(cq) if len(c)}, "qual")
        PQ = np.load(fq["patch"]); R0 = rps(D3, dv, 0); W0 = WSEL[0]; k0 = SELK[0][1]; side = IMG_SIZE // PATCH; a0 = RES["alpha"]["seed0"]["S[LP]"]
        zL0 = zs(HL[0]); hS = zz(HP, zP) + a0 * zz(HL[0], zL0); zS = zs(hS); TS0 = T_["S[LP] s0"]; LIST = []; chk = 0.0
        for j, ((i, gname), iid) in enumerate(zip(PICK, ids)):
            im = IM[iid]; W_, H_ = im["width"], im["height"]; pres = np.where(E_["Y"][i])[0]; pres = sorted(pres, key=lambda c_: E_["A"][i, c_])[:3]
            with torch.no_grad(): s_all = (torch.relu(torch.from_numpy(PQ[j]).to(dv).float() @ R0) @ W0).cpu().numpy()   # (patches, classes): w_c . phi(p_i)
            maps, rec = [], []
            for c_ in pres:
                v = s_all[:, c_]; mx = int(v.argmax()); top = float(np.sort(v)[::-1][:k0].mean()); chk = max(chk, abs(top - TL[0][i, c_])); maps.append(v.reshape(side, side))
                bx = [[b[0] * 448 / W_, b[1] * 448 / H_, b[2] * 448 / W_, b[3] * 448 / H_] for b in BX.get((iid, int(c_)), [])]
                rec.append({"class": int(c_), "name": cats[int(c_)]["name"], "area_max_instance": float(E_["A"][i, c_]), "size": "small" if E_["A"][i, c_] < 32 ** 2 else "medium" if E_["A"][i, c_] < 96 ** 2 else "large",
                            "max_patch_rowcol": [mx // side, mx % side], "L_score": top, "z_LP-G": float(zz(TP[i:i + 1], zP)[0, c_]), "z_L": float(zz(TL[0][i:i + 1], zL0)[0, c_]),
                            "S[LP]": float(TS0[i, c_]), "z_S[LP]": float((TS0[i, c_] - zS[0][c_]) / zS[1][c_]), "boxes_xywh_448": bx})
            img = Image.open(files[j]).convert("RGB").resize((448, 448), Image.BICUBIC); img.save(f"{OD}/{iid}.png")
            np.savez_compressed(f"{OD}/{iid}.npz", maps=np.stack(maps).astype(np.float32), classes=np.array([r["class"] for r in rec]), max_rowcol=np.array([r["max_patch_rowcol"] for r in rec]),
                                z_lpg=np.array([r["z_LP-G"] for r in rec]), z_l=np.array([r["z_L"] for r in rec]), s_lp=np.array([r["S[LP]"] for r in rec]), z_s_lp=np.array([r["z_S[LP]"] for r in rec]))
            LIST.append({"image_id": iid, "group": gname, "n_classes": int(ncls[i]), "classes": rec, "file": f"{iid}.png"})
        RULE = ("test-C sorted by image id; first 4 images with 3-4 present classes and first 4 with >= 5, among images with >= 1 present class whose largest non-crowd "
                "instance is small or medium (< 96^2 px area); per image up to 3 present classes, smallest (largest-instance area) first. L[RP 8192] seed 0, eps/k of the holdout.")
        json.dump({"rule": RULE, "patch_grid": side, "image_size": 448, "alpha_S[LP]": a0, "k": k0, "images": LIST}, open(f"{OD}/run15d_index.json", "w"), indent=1)
        RES["D"] = {"n_images": len(LIST), "check_L_score_maxabs_vs_testc": chk, "seconds": round(time.time() - t, 1)}
        fig, ax = plt.subplots(len(LIST), 4, figsize=(16, 4 * len(LIST)))
        for r_, it in enumerate(LIST):
            img = np.asarray(Image.open(f"{OD}/{it['image_id']}.png")); mz = np.load(f"{OD}/{it['image_id']}.npz")["maps"]; ax[r_, 0].imshow(img); ax[r_, 0].set_title(f"{it['image_id']} ({it['group']} lớp)", fontsize=9)
            for q_ in range(3):
                a_ = ax[r_, q_ + 1]; a_.axis("off")
                if q_ >= len(it["classes"]): continue
                cr = it["classes"][q_]; a_.imshow(img); a_.imshow(mz[q_], cmap="jet", alpha=0.45, extent=(0, 448, 448, 0), interpolation="bilinear")
                for b in cr["boxes_xywh_448"]: a_.add_patch(plt.Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec="white", lw=1.5))
                rr, cc = cr["max_patch_rowcol"]; st_ = 448 / side; a_.plot((cc + 0.5) * st_, (rr + 0.5) * st_, "w+", ms=12, mew=2)
                a_.set_title(f"{cr['name']} ({cr['size']}) zLP {cr['z_LP-G']:.1f} zL {cr['z_L']:.1f} S[LP] {cr['S[LP]']:.1f}", fontsize=8)
            ax[r_, 0].axis("off")
        plt.tight_layout(); plt.savefig(f"{OD}/run15d_preview.png", dpi=60); plt.close(); print("D done", RES["D"], flush=True); save10()
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["gpu_max_alloc_GB"] = max(torch.cuda.max_memory_allocated(d) for d in DEVS) / 1e9 if cuda else 0
RES["seconds_run15a"] = round(time.time() - T15, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run15a"], "s")
