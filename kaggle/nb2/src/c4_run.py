from lib_nb2 import ap_per_class, auroc_per_class, mAP, zscore
CFG = dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC, RP_DIMS=RP_DIMS, R_LAM=R_LAM, R_EPS=R_EPS, TOPK=TOPK, PATCH_DIMS=PATCH_DIMS,
           RUN_M3=RUN_M3, RUN_M5=RUN_M5)
RES["config"].update(RUN_M3=RUN_M3, RUN_M5=RUN_M5, RUN_M7=RUN_M7, RUN_M8A=RUN_M8A)

with guard("workers"):
    procs = []
    for g, fam in enumerate(["cls", "patch"]):            # GPU0: CLS family, GPU1: patch family (in parallel)
        job = dict(family=fam, feats=FEATS, dryrun=DRYRUN, cfg=CFG, out=f"{WORK}/_sc_{fam}")
        jf = f"{WORK}/_job_{fam}.json"; json.dump(job, open(jf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker_nb2.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
    for fam in ["cls", "patch"]:
        o = json.load(open(f"{WORK}/_sc_{fam}.json")); RES["selected"].update(o["selected"]); RES["checks"].update(o["checks"])
        RES["timings"][f"worker_{fam}"] = o["seconds"]
assert "workers" not in FAILED, "workers failed: stop"

Ltr, Lv = META["train_labels"], META["val_labels"]
SC = {}   # SC[name][seed] = {"hold":..., "val":...}
with guard("fusion"):
    for seed in SEEDS:
        z = {}; [z.update(np.load(f"{WORK}/_sc_{f}_seed{seed}.npz")) for f in ["cls", "patch"]]
        hold = z["hold_idx"]
        for k in z:
            if "|" in k:
                name, part = k.rsplit("|", 1); SC.setdefault(name, {}).setdefault(seed, {})[part] = z[k]
        # (6) CLS source = the (1) variant with the best HOLDOUT mAP for this seed; alpha chosen on holdout
        c1 = max([n for n in SC if n.startswith("1_")], key=lambda n: RES["selected"][f"{n}|{seed}"]["hold_mAP"])
        RES["selected"][f"6_cls_source|{seed}"] = c1
        for d in PATCH_DIMS:
            for src, tag in [("4_pos_topk", "6_fuse4")] + ([("5_ridge_topk", "6_fuse5")] if RUN_M5 else []):
                pn = f"{src}|d{d}"
                hz = lambda a: zscore(SC[c1][seed]["hold"]) + a * zscore(SC[pn][seed]["hold"])
                g = {a: mAP(hz(a), Ltr[hold]) for a in ALPHAS}; ab = max(g, key=g.get)
                SC.setdefault(f"{tag}|d{d}", {})[seed] = {"hold": hz(ab), "val": zscore(SC[c1][seed]["val"]) + ab * zscore(SC[pn][seed]["val"])}
                RES["selected"][f"{tag}|d{d}|{seed}"] = {"alpha": ab, "cls": c1, "hold_mAP": g[ab], "grid": g}
                print(f"seed {seed} {tag} d{d}: cls={c1} alpha={ab} hold mAP {g[ab]:.2f}")
            if RUN_M8A:
                # (8a) z(CLS ridge) + w1 z(mean-patch ridge) + w2 z(patch top-k); two weights shared by all classes, on holdout
                H = [zscore(SC[n][seed]["hold"]) for n in ["1_cls", "2b_meanpatch", f"4_pos_topk|d{d}"]]
                V = [zscore(SC[n][seed]["val"]) for n in ["1_cls", "2b_meanpatch", f"4_pos_topk|d{d}"]]
                g = {(w1, w2): mAP(H[0] + w1 * H[1] + w2 * H[2], Ltr[hold]) for w1 in ALPHAS + [10.0, 20.0] for w2 in ALPHAS + [10.0, 20.0]}   # large w ~ CLS head dropped
                w1, w2 = max(g, key=g.get)
                SC.setdefault(f"8a_three_heads|d{d}", {})[seed] = {"hold": H[0] + w1 * H[1] + w2 * H[2], "val": V[0] + w1 * V[1] + w2 * V[2]}
                RES["selected"][f"8a_three_heads|d{d}|{seed}"] = {"w_meanpatch": w1, "w_patch_topk": w2, "hold_mAP": g[(w1, w2)]}
                print(f"seed {seed} 8a d{d}: w_meanpatch={w1} w_topk={w2} hold mAP {g[(w1, w2)]:.2f}")
assert "fusion" not in FAILED

# (7) second-stage ridge on the 80-dim evidence vector of (6): does context from the OTHER classes help?
# Trained on the HOLDOUT scores of (6) (out-of-sample: base models were fitted on the other 90%); in-sample train scores
# would be over-fitted (esp. RP-10000) and teach the stage-2 the wrong thing. lambda2 by 5-fold CV inside the holdout.
# A per-class affine map of a class's own score leaves its AP unchanged, so (7)-(6) isolates the cross-class context.
R_LAM2 = R_LAM + [10.0, 100.0, 1000.0]   # large lambda -> (7) collapses to (6), so CV can choose "no context"
class Stack:
    """(7) = per-class affine of the class's own (6) score (AP-neutral: reproduces (6)) + ridge on the full 80-dim
    vector fitted to the RESIDUAL. Shrinkage pulls (7) towards (6), not towards zero."""
    def __init__(self, S, Y, r):
        S = S.astype(np.float64); Y = Y.astype(np.float64)
        self.ms, self.my = S.mean(0), Y.mean(0); Sc, Yc = S - self.ms, Y - self.my
        self.a = (Sc * Yc).sum(0) / ((Sc ** 2).sum(0) + 1e-12)          # per-class slope on own score
        R = Yc - Sc * self.a; G = Sc.T @ Sc; lam = r * np.trace(G) / G.shape[0]
        self.D = np.linalg.solve(G + lam * np.eye(G.shape[0]), Sc.T @ R)  # cross-class (and own) residual weights
    def __call__(self, S):
        Sc = S.astype(np.float64) - self.ms; return self.my + Sc * self.a + Sc @ self.D
def stack_fit(Xh, Yh, seed):
    folds = np.array_split(np.random.RandomState(2000 + seed).permutation(len(Xh)), 5); cv = {}
    for r in R_LAM2:
        pr = np.zeros(Yh.shape)
        for f in folds:
            tr = np.setdiff1d(np.arange(len(Xh)), f); pr[f] = Stack(Xh[tr], Yh[tr], r)(Xh[f])
        cv[r] = mAP(pr, Yh)
    rb = max(cv, key=cv.get); return Stack(Xh, Yh, rb), rb, cv
with guard("stack7"):
  if RUN_M7:
      for seed in SEEDS:
          hold = np.load(f"{WORK}/_sc_cls_seed{seed}.npz")["hold_idx"]
          for d in PATCH_DIMS:
              six = SC[f"6_fuse4|d{d}"][seed]
              st7, rb, cv = stack_fit(six["hold"], Ltr[hold], seed)
              SC.setdefault(f"7_stack|d{d}", {})[seed] = {"hold": six["hold"], "val": st7(six["val"])}
              Wn = st7.D + np.diag(st7.a); offd = np.abs(Wn - np.diag(np.diag(Wn))).sum() / np.abs(Wn).sum()
              RES["selected"][f"7_stack|d{d}|{seed}"] = {"r_lam": rb, "cv_mAP_no_context": cv[max(R_LAM2)], "cv_mAP": cv[rb], "cv_grid": cv, "offdiag_weight_share": float(offd)}
              print(f"seed {seed} 7_stack d{d}: r={rb} cv mAP {cv[rb]:.2f} (fusion (6) holdout mAP {mAP(six['hold'], Ltr[hold]):.2f}); off-diagonal weight share {offd:.2f}")
assert "stack7" not in FAILED

# ---------- evaluation groups on val ----------
C = Lv.shape[1]; nobj = META["val_nobj"]; area = META["val_maxarea"]; largest = META["val_largest_cls"]
pos = Lv.astype(bool); neg = ~pos
GROUPS = {"all": (None, None)}
for gname, m in [("nobj_1", nobj == 1), ("nobj_2-3", (nobj >= 2) & (nobj <= 3)), ("nobj_4+", nobj >= 4)]:
    GROUPS[gname] = (m, None)                    # image attribute: restrict positives AND negatives to the group
bins = {"area_small": area < 32 ** 2, "area_medium": (area >= 32 ** 2) & (area < 96 ** 2), "area_large": area >= 96 ** 2}
for gname, inb in bins.items():
    GROUPS[gname] = (None, neg | (pos & inb))    # pair attribute: positives outside the bin are DROPPED; all negatives kept
GROUPS["not_largest"] = (None, neg | (pos & (largest[:, None] != np.arange(C)[None])))
def evaluate(s):
    out = {}
    for g, (rows, valid) in GROUPS.items():
        ss, ll, vv = (s, Lv, valid) if rows is None else (s[rows], Lv[rows], None)
        ap = ap_per_class(ss, ll, vv); au = auroc_per_class(ss, ll, vv); keep = ~np.isnan(ap)
        out[g] = {"mAP": float(np.nanmean(ap) * 100), "AUROC": float(np.nanmean(au) * 100), "n_classes": int(keep.sum()), "classes": keep}
    return out
EV = {}
with guard("evaluate"):
    for name in SC:
        EV[name] = {seed: evaluate(SC[name][seed]["val"].astype(np.float32)) for seed in SEEDS}
    for g in GROUPS:   # same class set for every method in a group (classes depend only on labels/masks)
        sets = {tuple(EV[n][s][g]["classes"]) for n in EV for s in SEEDS}; assert len(sets) == 1, g
        RES.setdefault("n_classes", {})[g] = int(EV[name][SEEDS[0]][g]["n_classes"])
    RES["group_sizes"] = {"images": {g: int(m.sum()) for g, (m, _) in GROUPS.items() if m is not None},
                          "positive_pairs": {g: int((pos & v).sum()) for g, (_, v) in GROUPS.items() if v is not None}}
    print("classes per group:", RES["n_classes"]); print("group sizes:", RES["group_sizes"])

def agg(name, g, met="mAP"):
    v = np.array([EV[name][s][g][met] for s in SEEDS]); return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, v
BASE = [n for n in EV if n.startswith(("1_", "2_cls", "3_"))]   # (1),(2),(3); the 2b head alone is not a baseline
best_base = max(BASE, key=lambda n: agg(n, "all")[0])   # best of (1),(2),(3) chosen ON VAL: conservative (favours the baseline)
RES["best_baseline"] = best_base
rows = []
for n in sorted(EV):
    for g in GROUPS:
        m, sd, v = agg(n, g); a, asd, _ = agg(n, g, "AUROC"); bm = agg(best_base, g)[2]
        gain = v - bm
        rows.append({"method": n, "group": g, "mAP": round(m, 2), "mAP_sd": round(sd, 2), "AUROC": round(a, 2), "AUROC_sd": round(asd, 2),
                     "gain_vs_best_base": round(gain.mean(), 2), "gain_sd": round(gain.std(ddof=1) if len(gain) > 1 else 0, 2),
                     "n_classes": RES["n_classes"][g], "per_seed_mAP": ";".join(f"{x:.2f}" for x in v)})
with open(f"{WORK}/nb2_{BACKBONE}_groups.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(f"{WORK}/nb2_{BACKBONE}_main.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows([r for r in rows if r["group"] == "all"])
np.savez_compressed(f"{WORK}/nb2_{BACKBONE}_val_scores.npz", **{f"{n}|{s}": SC[n][s]["val"].astype(np.float16) for n in SC for s in SEEDS})
print(f"\n{'method':28s} {'mAP':>13s} {'AUROC':>13s} {'gain vs '+best_base:>22s}")
for r in rows:
    if r["group"] == "all": print(f"{r['method']:28s} {r['mAP']:6.2f}±{r['mAP_sd']:<5.2f} {r['AUROC']:6.2f}±{r['AUROC_sd']:<5.2f} {r['gain_vs_best_base']:+8.2f}±{r['gain_sd']:.2f}")
print("\nGain of (6) over best baseline per group (mAP / AUROC points):")
for d in PATCH_DIMS:
    for g in GROUPS:
        gm = agg(f"6_fuse4|d{d}", g)[2] - agg(best_base, g)[2]; ga = agg(f"6_fuse4|d{d}", g, "AUROC")[2] - agg(best_base, g, "AUROC")[2]
        print(f"  d{d} {g:12s} mAP {gm.mean():+6.2f}±{gm.std(ddof=1):.2f}  AUROC {ga.mean():+6.2f}  classes {RES['n_classes'][g]}")

STACK = {}
if RUN_M7:
    print("\n(7) stacked context vs (6), per group (mAP / AUROC points; >0 = context from other classes helps):")
    for d in PATCH_DIMS:
        for g in GROUPS:
            gm = agg(f"7_stack|d{d}", g)[2] - agg(f"6_fuse4|d{d}", g)[2]; ga = agg(f"7_stack|d{d}", g, "AUROC")[2] - agg(f"6_fuse4|d{d}", g, "AUROC")[2]
            STACK[f"d{d}|{g}"] = {"mAP_gain": float(gm.mean()), "mAP_gain_sd": float(gm.std(ddof=1)), "AUROC_gain": float(ga.mean()), "per_seed": gm.tolist()}
            print(f"  d{d} {g:12s} mAP {gm.mean():+6.2f}±{gm.std(ddof=1):.2f}  AUROC {ga.mean():+6.2f}")
    RES["stack7_vs_6"] = STACK
    with open(f"{WORK}/nb2_{BACKBONE}_stack7_vs_6.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dim|group", "mAP_gain", "mAP_gain_sd", "AUROC_gain", "per_seed"])
        for k, v in STACK.items(): w.writerow([k, round(v["mAP_gain"], 3), round(v["mAP_gain_sd"], 3), round(v["AUROC_gain"], 3), ";".join(f"{x:.3f}" for x in v["per_seed"])])

# ---------- decision (main patch dim = PCA dim; (6) = fusion with the positive-only readout (4)) ----------
def decide(d):
    six = f"6_fuse4|d{d}"; m6, s6, v6 = agg(six, "all"); mb, sb, vb = agg(best_base, "all")
    gain = v6 - vb; G = gain.mean(); sd = max(gain.std(ddof=1), s6, sb)            # conservative: largest of the three SDs
    near = {n: round(float(m6 - agg(n, "all")[0]), 2) for n in BASE if n[0] in "23"}
    gg = lambda g: float((agg(six, g)[2] - agg(best_base, g)[2]).mean())
    trend_obj = gg("nobj_4+") > gg("nobj_1"); trend_area = gg("area_small") > gg("area_large")
    mono_obj = gg("nobj_1") < gg("nobj_2-3") < gg("nobj_4+"); mono_area = gg("area_small") > gg("area_medium") > gg("area_large")
    why = []
    if min(near.values()) < 1: verdict = "DỪNG"; why.append(f"(2)/(3) within 1 point of (6): {near} -> locality not needed")
    elif G < 1: verdict = "DỪNG"; why.append(f"gain {G:.2f} < 1")
    elif G < 2: verdict = "CHƯA RÕ"; why.append(f"gain {G:.2f} in [1,2)")
    elif G <= 2 * sd: verdict = "CHƯA RÕ"; why.append(f"gain {G:.2f} <= 2*SD ({2 * sd:.2f})")
    elif not (trend_obj and trend_area): verdict = "CHƯA RÕ"; why.append(f"gain >= 2 but trend fails (objects {trend_obj}, area {trend_area})")
    else: verdict = "ĐI TIẾP"; why.append("all conditions met")
    return {"verdict": verdict, "why": why, "six": six, "best_baseline": best_base, "mAP_6": m6, "mAP_base": mb, "gain": G,
            "gain_per_seed": gain.tolist(), "sd_used": sd, "gap_to_2_3": near,
            "gain_nobj": {g: gg(g) for g in ["nobj_1", "nobj_2-3", "nobj_4+"]},
            "gain_area": {g: gg(g) for g in ["area_small", "area_medium", "area_large"]},
            "gain_not_largest": gg("not_largest"), "trend_objects_4+>1": trend_obj, "trend_area_small>large": trend_area,
            "monotone_objects": mono_obj, "monotone_area": mono_area}
with guard("decision"):
    RES["decision"] = {f"d{d}": decide(d) for d in PATCH_DIMS}
    RES["decision_main"] = RES["decision"][f"d{PATCH_DIMS[0]}"]
    if BACKBONE == "mae": RES["notes"].append("MAE is the control backbone: its verdict is reported but does not decide.")
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res()
print("\n" + "=" * 70)
for d, D_ in RES["decision"].items():
    print(f"KẾT LUẬN [{BACKBONE}, patch {d}{' (chính)' if d == f'd{PATCH_DIMS[0]}' else ' (độ nhạy)'}]: {D_['verdict']}")
    print(f"  (6)={D_['mAP_6']:.2f}  best of (1)(2)(3)={D_['best_baseline']} {D_['mAP_base']:.2f}  gain {D_['gain']:+.2f} (per seed {['%.2f' % x for x in D_['gain_per_seed']]}, SD used {D_['sd_used']:.2f})")
    print(f"  gap (6)-(2)/(3): {D_['gap_to_2_3']}")
    print(f"  gain by #objects: { {k: round(v, 2) for k, v in D_['gain_nobj'].items()} }  4+>1: {D_['trend_objects_4+>1']}  monotone: {D_['monotone_objects']}")
    print(f"  gain by area:     { {k: round(v, 2) for k, v in D_['gain_area'].items()} }  small>large: {D_['trend_area_small>large']}  monotone: {D_['monotone_area']}")
    print(f"  gain not-largest: {D_['gain_not_largest']:+.2f}   reason: {D_['why']}")
if RUN_M7:
    d0 = f"d{PATCH_DIMS[0]}"; st = lambda g: STACK[f"{d0}|{g}"]["mAP_gain"]
    print(f"PHÉP THỬ (7) [{BACKBONE}, {d0}]: (7)-(6) all {st('all'):+.2f}±{STACK[d0 + '|all']['mAP_gain_sd']:.2f}; "
          f"nobj 1/2-3/4+ {st('nobj_1'):+.2f}/{st('nobj_2-3'):+.2f}/{st('nobj_4+'):+.2f}; area small/medium/large "
          f"{st('area_small'):+.2f}/{st('area_medium'):+.2f}/{st('area_large'):+.2f}; not-largest {st('not_largest'):+.2f}")
    RES["stack7_summary"] = {"helps_overall_>2sd": bool(st("all") > 2 * STACK[d0 + "|all"]["mAP_gain_sd"]),
                             "more_on_4+_than_1": bool(st("nobj_4+") > st("nobj_1")), "more_on_small_than_large": bool(st("area_small") > st("area_large"))}
    print("  ", RES["stack7_summary"]); save_res()
print("status", RES["status"])
