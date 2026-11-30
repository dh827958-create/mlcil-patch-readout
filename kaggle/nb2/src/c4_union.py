# NB4: "each head decides" union test (Part A). Two heads, scored independently on every image:
#   G (global) = (2) ridge on [CLS, mean patch];  L (local) = (4) positive-only patch readout, top-k.
# Every normalisation / parameter is fitted on the 20% HOLDOUT, using holdout scores from models that never saw it.
# Then G and L (and the (1) variants) are refitted on the WHOLE train set; val is scored with those + the holdout params.
from lib_nb2 import mAP, make_groups, evaluate, prec_at_recall, platt_fit, platt_apply
CFG = dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC, RP_DIMS=RP_DIMS, R_LAM=R_LAM, R_EPS=R_EPS, TOPK=TOPK, PATCH_DIMS=PATCH_DIMS,
           RUN_M3=False, RUN_M5=False, SAVE_MODELS=True)
with guard("workers"):
    procs = []
    for g, fam in enumerate(["cls", "patch"]):
        job = dict(family=fam, feats=FEATS, dryrun=DRYRUN, cfg=CFG, out=f"{WORK}/_sc_{fam}")
        jf = f"{WORK}/_job_{fam}.json"; json.dump(job, open(jf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker_nb2.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
    for fam in ["cls", "patch"]:
        o = json.load(open(f"{WORK}/_sc_{fam}.json")); RES["selected"].update(o["selected"]); RES["timings"][f"worker_{fam}"] = o["seconds"]
assert "workers" not in FAILED, "workers failed: stop"

Ltr, Lv = META["train_labels"], META["val_labels"]; D = PATCH_DIMS[0]
GH, LH, C1S = "2_cls+meanpatch", f"4_pos_topk|d{D}", ["1_cls"] + [f"1_rp{m}" for m in RP_DIMS]
UVAR = ["U1_max_z", "U2_max_platt", "U3_noisy_or", "U4_max_z_bias"]
B_GRID = [round(x, 2) for x in np.arange(-5, 5.001, 0.25)]; A_GRID = ALPHAS + [10.0, 20.0]
SC, FROZEN, HOLDM = {}, {}, {}      # SC[method][seed] = (hold, val) final scores; HOLDM[method][seed] = holdout mAP
def put(name, seed, h, v):
    SC.setdefault(name, {})[seed] = {"hold": h, "val": v}; HOLDM.setdefault(name, {})[seed] = mAP(h, Ltr[HIDX[seed]])
HIDX = {}
with guard("union"):
    for seed in SEEDS:
        z = {}; [z.update(np.load(f"{WORK}/_sc_{f}_seed{seed}.npz")) for f in ["cls", "patch"]]
        hold = z["hold_idx"]; HIDX[seed] = hold; Yh = Ltr[hold]; fz = {}
        raw = {n: (z[f"{n}|hold"], z[f"{n}|val"]) for n in C1S + [GH, LH]}
        st = {n: (h.mean(0), h.std(0) + 1e-8) for n, (h, v) in raw.items()}     # z-score stats from the HOLDOUT only
        Z = {n: ((h - st[n][0]) / st[n][1], (v - st[n][0]) / st[n][1]) for n, (h, v) in raw.items()}
        for n in C1S: put(n, seed, *raw[n])
        put("(2)", seed, *Z[GH]); put("(4)", seed, *Z[LH])
        zG, zL = Z[GH], Z[LH]
        aG, bG = platt_fit(zG[0], Yh); aL, bL = platt_fit(zL[0], Yh)        # Platt on the holdout
        pG = (platt_apply(zG[0], aG, bG), platt_apply(zG[1], aG, bG)); pL = (platt_apply(zL[0], aL, bL), platt_apply(zL[1], aL, bL))
        put("U1_max_z", seed, np.maximum(zG[0], zL[0]), np.maximum(zG[1], zL[1]))
        put("U2_max_platt", seed, np.maximum(pG[0], pL[0]), np.maximum(pG[1], pL[1]))
        put("U3_noisy_or", seed, 1 - (1 - pG[0]) * (1 - pL[0]), 1 - (1 - pG[1]) * (1 - pL[1]))
        gb = {b: mAP(np.maximum(zG[0], zL[0] + b), Yh) for b in B_GRID}; bb = max(gb, key=gb.get)   # one shared offset b
        put("U4_max_z_bias", seed, np.maximum(zG[0], zL[0] + bb), np.maximum(zG[1], zL[1] + bb))
        ga = {a: mAP(zG[0] + a * zL[0], Yh) for a in A_GRID}; aS = max(ga, key=ga.get)              # S = (2) + alpha z(L)
        put("S_(2)+a*z(L)", seed, zG[0] + aS * zL[0], zG[1] + aS * zL[1])
        c1 = max(C1S, key=lambda n: HOLDM[n][seed])                                                 # (6) = z((1) best) + alpha z(L)
        g6 = {a: mAP(Z[c1][0] + a * zL[0], Yh) for a in A_GRID}; a6 = max(g6, key=g6.get)
        put("(6)", seed, Z[c1][0] + a6 * zL[0], Z[c1][1] + a6 * zL[1])
        RES["selected"][f"union|{seed}"] = {"U4_b": bb, "S_alpha": aS, "6_alpha": a6, "6_cls": c1, "L_k": int(z[f"{LH}|model_k"]),
                                            "L_eps": RES["selected"][f"{LH}|{seed}"]["r"], "G_lam": RES["selected"][f"{GH}|{seed}"]["r_lam"],
                                            "hold_mAP": {n: HOLDM[n][seed] for n in HOLDM}}
        print(f"seed {seed}: b={bb} alphaS={aS} alpha6={a6} cls(6)={c1} k={int(z[f'{LH}|model_k'])}; holdout mAP",
              {n: round(HOLDM[n][seed], 2) for n in HOLDM})
        # frozen parameters for NB5 (scored once on unseen val; nothing refitted there)
        for n in C1S + [GH, LH]:
            for k in ["W", "mx", "my", "R", "b", "k", "d"]:
                if f"{n}|model_{k}" in z: fz[f"{n}|{k}"] = z[f"{n}|model_{k}"]
            fz[f"{n}|zmu"], fz[f"{n}|zsd"] = st[n]
        fz.update({"platt_G_a": aG, "platt_G_b": bG, "platt_L_a": aL, "platt_L_b": bL, "U4_b": np.array(bb), "S_alpha": np.array(aS),
                   "6_alpha": np.array(a6), "6_cls": np.array(c1)})
        fz["check_G_val500"] = raw[GH][1][:500]; fz["check_L_val500"] = raw[LH][1][:500]   # NB5 re-derives these from the frozen models
        FROZEN[seed] = fz
    SEL = max(UVAR, key=lambda n: np.mean([HOLDM[n][s] for s in SEEDS]))      # chosen ON THE HOLDOUT (mean over seeds)
    RES["selected_variant"] = SEL; RES["holdout_mAP_mean"] = {n: float(np.mean([HOLDM[n][s] for s in SEEDS])) for n in HOLDM}
    print("selected variant (holdout):", SEL, {n: round(v, 2) for n, v in RES["holdout_mAP_mean"].items()})
    FD = f"{WORK}/frozen_{BACKBONE}"; os.makedirs(FD, exist_ok=True)
    for seed in SEEDS: np.savez(f"{FD}/frozen_seed{seed}.npz", **FROZEN[seed])
    json.dump({"backbone": BACKBONE, "seeds": SEEDS, "G": GH, "L": LH, "C1": C1S, "selected_variant": SEL, "patch_dim": D,
               "params": {s: RES["selected"][f"union|{s}"] for s in SEEDS}}, open(f"{FD}/frozen.json", "w"), indent=1, default=float)
assert "union" not in FAILED

# ---------- evaluation on val (old 10k) ----------
GROUPS = make_groups(Lv, META["val_nobj"], META["val_maxarea"], META["val_largest_cls"])
REPORT_G = ["area_small", "area_medium", "area_large", "not_largest", "all"]
METHODS = C1S + ["(2)", "(4)", "(6)", "S_(2)+a*z(L)"] + UVAR
with guard("evaluate"):
    EV = {n: {s: evaluate(SC[n][s]["val"].astype(np.float32), Lv, GROUPS) for s in SEEDS} for n in METHODS}
    RES["n_classes"] = {g: EV["(2)"][SEEDS[0]][g]["n_classes"] for g in GROUPS}
def agg(n, g, met="mAP"):
    v = np.array([EV[n][s][g][met] for s in SEEDS]); return v.mean(), v.std(ddof=1), v
rows = []
for n in METHODS:
    for g in GROUPS:
        m, sd, v = agg(n, g); a, asd, _ = agg(n, g, "AUROC")
        rows.append({"method": n + (" [chọn]" if n == SEL else ""), "group": g, "mAP": round(m, 2), "mAP_sd": round(sd, 2), "AUROC": round(a, 2),
                     "AUROC_sd": round(asd, 2), "n_classes": RES["n_classes"][g], "per_seed_mAP": ";".join(f"{x:.3f}" for x in v),
                     "holdout_mAP": round(RES["holdout_mAP_mean"][n], 2)})
with open(f"{WORK}/nb4_{BACKBONE}_groups.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for met in ["mAP", "AUROC"]:
    print(f"\n{met} on val (10k), {BACKBONE} {IMG_RES}px, mean ± SD over {len(SEEDS)} seeds; classes per group {RES['n_classes']}")
    print(f"{'method':22s} " + " ".join(f"{g:>16s}" for g in REPORT_G) + "   holdout mAP")
    for n in METHODS:
        print(f"{n + ('*' if n == SEL else ''):22s} " + " ".join(f"{agg(n, g, met)[0]:9.2f}±{agg(n, g, met)[1]:<5.2f}" for g in REPORT_G) + f"   {RES['holdout_mAP_mean'][n]:.2f}")

# ---------- which head decides (selected variant), false alarms, expectations ----------
with guard("analysis"):
    A = {}; pos = Lv.astype(bool); area = META["val_maxarea"]
    bins = {"area_small": area < 32 ** 2, "area_medium": (area >= 32 ** 2) & (area < 96 ** 2), "area_large": area >= 96 ** 2}
    share = {g: [] for g in bins}
    for s in SEEDS:
        fz = FROZEN[s]
        zG = SC["(2)"][s]["val"]; zL = SC["(4)"][s]["val"]
        if SEL in ("U2_max_platt", "U3_noisy_or"):
            gG, gL = platt_apply(zG, fz["platt_G_a"], fz["platt_G_b"]), platt_apply(zL, fz["platt_L_a"], fz["platt_L_b"])
        else:
            gG, gL = zG, zL + (float(fz["U4_b"]) if SEL == "U4_max_z_bias" else 0.0)
        Ld = gL > gG
        for g, inb in bins.items(): share[g].append(float(Ld[pos & inb].mean() * 100))
    A["L_decides_pct"] = {g: (float(np.mean(v)), float(np.std(v, ddof=1))) for g, v in share.items()}
    A["L_decides_expectation"] = bool(A["L_decides_pct"]["area_small"][0] > 50 and A["L_decides_pct"]["area_large"][0] < 50)
    A["prec_at_recall"] = {}
    for n, lab in [("(2)", "G"), ("(4)", "L"), (SEL, "selected")]:
        for r in [0.5, 0.8]:
            v = [prec_at_recall(SC[n][s]["val"], Lv, r) for s in SEEDS]; A["prec_at_recall"][f"{lab}@R{int(r * 100)}"] = (float(np.mean(v)), float(np.std(v, ddof=1)))
    gain = lambda g: agg(SEL, g)[2] - agg("(2)", g)[2]
    EXP = [("area_large", ">= -0.5", lambda x: x >= -0.5), ("area_small", ">= +3", lambda x: x >= 3), ("area_medium", ">= +2", lambda x: x >= 2), ("all", ">= +2", lambda x: x >= 2)]
    A["expectations"] = {g: {"gain": float(gain(g).mean()), "sd": float(gain(g).std(ddof=1)), "rule": rule, "pass": bool(f(gain(g).mean()))} for g, rule, f in EXP}
    A["gain_vs_2"] = {n: {g: float((agg(n, g)[2] - agg("(2)", g)[2]).mean()) for g in REPORT_G} for n in ["(6)", SEL, "S_(2)+a*z(L)"] + UVAR}
    RES["analysis"] = A
    print(f"\nSelected variant (chosen on holdout): {SEL}")
    print("Share of positive (image,class) pairs where L decides (%):", {g: f"{m:.1f}±{s:.1f}" for g, (m, s) in A["L_decides_pct"].items()},
          "->", "ĐÚNG" if A["L_decides_expectation"] else "SAI", "(expect L>50% on small, <50% on large)")
    print("Precision at recall 50% / 80% (mean over classes):", {k: f"{m:.2f}±{s:.2f}" for k, (m, s) in A["prec_at_recall"].items()})
    print("Pre-registered expectations for the selected variant vs (2):")
    for g, e in A["expectations"].items(): print(f"  {g:12s} gain {e['gain']:+.2f}±{e['sd']:.2f}  need {e['rule']:6s} -> {'ĐẠT' if e['pass'] else 'KHÔNG ĐẠT'}")
json.dump(RES["analysis"], open(f"{WORK}/nb4_{BACKBONE}_analysis.json", "w"), indent=1)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
