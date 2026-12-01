# RUN 6 P4: data curve for the patch head and the union rules on COCO, by PARTS of the full run (the patch statistics exist per part only).
# Nested levels: DINOv2-B 1, 2, 4, 8 of 8 parts; DINOv3-B 1, 2, 3, 4 of 4 parts. Holdout of a level = the fixed holdout inside its parts.
# Each level: (1), G, L, S, U4 refitted from the stored sums with the full-run procedure (old grids, k on the holdout); LP-G (lr {3e-4, 1e-3},
# wd 0, cosine 300 epochs, eval every 10) with S[LP], U4[LP] as Run 5. PCA basis of L: the one fitted for the full run (unchanged).
import os, sys, json, glob, time
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
src = open(f"{W_}/f2_merge.py").read(); exec(src[:src.index("# ============ 5. run")])
r6 = open(f"{W_}/r6_coco.py").read(); exec(r6[r6.index("EPA = 300"): r6.index("XT = FEAT")])           # train(), lp(), boot(), tab() of Run 6
T0P4 = time.time(); RES.update({"run": "6-P4", "levels": {}}); RES["predictions"] = {}
def saveP4(): json.dump(RES, open(f"{WORK}/results_run6_p4_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = saveP4
LEVELS = {8: [[0], [0, 1], [0, 1, 2, 3], list(range(8))], 4: [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]}[NPARTS]
ALL = dict(TR=TR, FEATT=FEAT["train"], PS=PS, Y=Ytr, HOLD=BLK["one|hold"].copy()); RP_DIMS = []; R_LAM = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]; R_EPS = R_LAM
del PSET["train"]; import gc; gc.collect()
SCL = {}
for parts in LEVELS:
    tag = "parts " + ",".join(map(str, parts))
    with guard(f"level_{len(parts)}"):
        t = time.time(); m = np.isin(ALL["TR"] % NPARTS, parts)
        TR = ALL["TR"][m]; FEAT["train"] = ALL["FEATT"][m]; PS = ALL["PS"][m]; Ytr = ALL["Y"][m]; BLK = {"one|hold": ALL["HOLD"][m], "one|nonhold": ~ALL["HOLD"][m]}
        BS = {}
        for p in parts:   # the level's statistics = sum of its parts' stored sums
            z = np.load(f"{INV[p][0]}/blocks.npz")
            for b in ["one|hold", "one|nonhold"]: BS.setdefault(b, {}); BS[b]["spp"] = BS[b].get("spp", 0) + z[f"{b}|spp"].astype(np.float64)
        PSET["train"] = PatchSet("train", TR, None, True)
        MOD, SEL, ZS = run_noncl("one|hold", "one|nonhold", tag); HS = dict(LAST_HS); Hh = LAST_H
        sc = noncl_scores(MOD, SEL, ZS, "testc")
        X = FEAT["train"].astype(np.float32); Y = Ytr.astype(np.float32); Fi = np.where(BLK["one|nonhold"])[0]
        grid, curves = {}, {}
        for lr in LRS:
            _, cv = train(X[Fi], Y[Fi], lr, 0.0, EPA, X[Hh], Y[Hh].astype(np.uint8)); curves[str(lr)] = cv
            for ep, v in cv.items(): grid[(lr, ep)] = v
        b = max(grid, key=grid.get); fh, _ = train(X[Fi], Y[Fi], b[0], 0.0, EPA, stop=b[1]); fa, _ = train(X, Y, b[0], 0.0, EPA, stop=b[1])
        hz = fh(X[Hh]); zP = (hz.mean(0), hz.std(0) + 1e-8); zPh = (hz - zP[0]) / zP[1]; zLh = (HS["4"] - ZS["4"][0]) / ZS["4"][1]; Yh = Ytr[Hh].astype(np.uint8)
        gb = {x: mAP(np.maximum(zPh, zLh + x), Yh) for x in B_GRID}; bLP = max(gb, key=gb.get); ga = {x: mAP(zPh + x * zLh, Yh) for x in A_GRID}; aLP = max(ga, key=ga.get)
        lpv = fa(VF["testc"].astype(np.float32)); zl = (lpv - zP[0]) / zP[1]; zL = (sc["(4)"] - ZS["4"][0]) / ZS["4"][1]
        S_ = {"(1)": sc["(1)"], "G": sc["(2)"], "L": sc["(4)"], "S": sc["S"], "U4": sc["U4"], "LP-G": lpv, "S[LP]": zl + aLP * zL, "U4[LP]": np.maximum(zl, zL + bLP)}
        rec = {"parts": parts, "n_train": int(m.sum()), "n_hold": int(BLK["one|hold"].sum()),
               "selected": {"(1)_lambda": SEL["1_cls"]["r_lam"], "G_lambda": SEL["2_cls+meanpatch"]["r_lam"], "L_eps": SEL["4"]["r_eps"], "L_k": SEL["4"]["k"], "U4_b": SEL["U4_b"], "S_alpha": SEL["S_alpha"],
                            "LP_lr": b[0], "LP_epoch": b[1], "LP_hold_mAP": grid[b], "U4[LP]_b": bLP, "S[LP]_alpha": aLP}, "LP_curves": curves,
               "testc": {k: tab(v, EV["testc"]) for k, v in S_.items()},
               "ci": boot(S_, EV["testc"], [("LP-G", "G"), ("U4", "LP-G"), ("S", "LP-G"), ("S[LP]", "LP-G"), ("U4[LP]", "LP-G")])}
        rec["seconds"] = round(time.time() - t, 1); RES["levels"][str(len(parts))] = rec; del PSET["train"]; gc.collect()
        print(f"[{tag}] n={rec['n_train']} hold={rec['n_hold']} " + " ".join(f"{k}:{v['all']:.2f}" for k, v in rec["testc"].items()) + f" ({rec['seconds']}s)", flush=True)
with guard("checks"):
    full = RES["levels"][str(len(LEVELS[-1]))]["testc"]
    F6 = sorted(glob.glob(f"{INPUT}/**/full_{BACKBONE}_final.csv", recursive=True))
    if F6:
        ref = pd.read_csv(F6[0]); ref = ref[ref.set == "testc"]; mp = {"(1)": "nonCL|(1)", "G": "nonCL|(2)", "L": "nonCL|(4)", "S": "nonCL|S", "U4": "nonCL|U4"}
        RES["checks"]["level_full_vs_full_run_closed_form_max_abs"] = float(max(abs(full[k][g] - float(ref[(ref.method == v) & (ref.group == g)]["mAP"].iloc[0])) for k, v in mp.items() for g in GR))
        print("72k level vs full run (closed-form methods, test-C, max |diff|):", RES["checks"]["level_full_vs_full_run_closed_form_max_abs"])
    R5 = sorted(glob.glob(f"{INPUT}/**/results_run5_{BACKBONE}.json", recursive=True))
    if R5:
        t5 = json.load(open(R5[0]))["A2"]["tables"]["testc"]; RES["checks"]["level_full_vs_run5"] = {k: {g: full[k][g] - t5[k][g] for g in GR} for k in ["G", "L", "S", "U4", "LP-G", "S[LP]", "U4[LP]"] if k in t5}
        print("72k level - Run 5 (test-C):", {k: round(v["all"], 3) for k, v in RES["checks"]["level_full_vs_run5"].items()})
with guard("predictions"):
    lv = [str(len(p)) for p in LEVELS]; T = lambda l, mth: RES["levels"][l]["testc"][mth]["all"]
    d0, d1 = T(lv[0], "U4") - T(lv[0], "LP-G"), T(lv[-1], "U4") - T(lv[-1], "LP-G"); RES["predictions"]["Q6"] = {"smallest": d0, "full": d1, "pass": d0 > 0 and d1 < 0}
    gL, gP = T(lv[-1], "L") - T(lv[0], "L"), T(lv[-1], "LP-G") - T(lv[0], "LP-G"); RES["predictions"]["Q7"] = {"L_gain": gL, "LP-G_gain": gP, "pass": gP - gL >= 1.0}
    s8 = {l: T(l, "S[LP]") - T(l, "LP-G") for l in lv}; RES["predictions"]["Q8"] = {"by_level": s8, "pass": all(v >= 1.5 for v in s8.values())}
    for k in ["Q6", "Q7", "Q8"]: print(k, RES["predictions"][k], "->", "ĐÚNG" if RES["predictions"][k]["pass"] else "SAI")
RES["seconds_p4"] = round(time.time() - T0P4, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); saveP4(); print("status", RES["status"], RES["seconds_p4"], "s")
