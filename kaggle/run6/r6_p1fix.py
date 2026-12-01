# RUN 6 P1, corrected: nested learning sets from the seed-1 permutation of the 72,081 train images (independent of the fixed holdout, which was drawn
# with the seed-0 permutation of the same 72,081 images: the first run's seed-0 subsets with n <= 14,416 were entirely holdout). Holdout of each level =
# intersection with the fixed holdout; stop if its share is outside [17 %, 23 %]. The 72k level must reproduce G and LP-G of the first run. Rest unchanged.
import os, glob
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r6_coco.py").read(); exec(_s[:_s.index("# ================= P1 =================")])
RES["P1"] = {"seed": 1}; RES["P2"] = None
def save6(): json.dump(RES, open(f"{WORK}/results_run6_p1fix_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save6
NS = [5000, 10000, 20000, 40000, len(TR)] if not DRYRUN else [40, 80, len(TR)]
PERM = np.random.RandomState(1).permutation(len(TR)); SC1 = {s: {} for s in SETS}
SUB = {n: np.sort(PERM[:n]) for n in NS}; RES["P1"]["counts"] = {}
for n in NS:
    nh = int(HOLDM[SUB[n]].sum()); RES["P1"]["counts"][str(n)] = {"n": n, "n_hold": nh, "n_fit": n - nh, "hold_share": nh / n}
    print(f"P1 n={n}: holdout {nh}, fit {n - nh}, holdout share {nh / n:.4f}", flush=True)
save6(); bad = [n for n in NS if not 0.17 <= RES["P1"]["counts"][str(n)]["hold_share"] <= 0.23]
assert DRYRUN or not bad, f"holdout share outside [17 %, 23 %] at n = {bad}: stop"
with guard("P1"):
    for n in NS:
        t = time.time(); sub = SUB[n]; h = sub[HOLDM[sub]]; f = sub[~HOLDM[sub]]
        gfn, gsel = ridge_sel(XT[f], YT_[f], XT[h], YT_[h], XT[sub], YT_[sub]); lfn, lsel = lp(XT[f], YT_[f], XT[h], YT_[h], XT[sub], YT_[sub], f"P1 n={n}")
        rec = {"n": n, "n_hold": int(len(h)), "n_fit": int(len(f)), "G": gsel, "LP-G": {k: v for k, v in lsel.items() if k != "curves"}, "LP-G_curves": lsel["curves"]}
        for s in SETS:
            gs, ls = gfn(XE[s]), lfn(XE[s]); SC1[s][f"G@{n}"] = gs; SC1[s][f"LP-G@{n}"] = ls; rec[s] = {"G": tab(gs, EV[s]), "LP-G": tab(ls, EV[s])}
        rec["seconds"] = round(time.time() - t, 1); RES["P1"][str(n)] = rec; save6()
        print(f"P1 n={n}: test-C all G {rec['testc']['G']['all']:.2f} LP-G {rec['testc']['LP-G']['all']:.2f} ({rec['seconds']}s)", flush=True)
assert "P1" not in FAILED, "P1 failed: stop"
with guard("check_72k"):   # mandatory: the 72k level equals the first run (same rows, same fixed holdout)
    J0 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run6_coco_{BACKBONE}.json", recursive=True))[0])); NF = str(len(TR))
    ck = {f"{m}_{s}_vs_{src}": max(abs(RES["P1"][NF][s][m][g] - (J0["P1"][NF][s][m][g] if src == "first_P1" else J0["P2"][s][m][g])) for g in GR)
          for m in ["G", "LP-G"] for s in SETS for src in ["first_P1", "P2"]}
    RES["checks"]["p1_72k_reproduces_first_run_max_abs"] = ck; print("72k vs first run (max |diff| mAP):", ck)
    assert max(ck.values()) < 1e-3, "72k level does not reproduce the first run: stop"
assert "check_72k" not in FAILED, "72k check failed: stop"
with guard("P1_boot"):
    for s in SETS: RES["P1"][f"ci_{s}"] = boot(SC1[s], EV[s], [(f"LP-G@{n}", f"G@{n}") for n in NS])
    d = [RES["P1"][str(n)]["testc"]["LP-G"]["all"] - RES["P1"][str(n)]["testc"]["G"]["all"] for n in NS]
    ok = all(d[i + 1] >= d[i] for i in range(len(d) - 1)) and all(x <= 1.0 for n, x in zip(NS, d) if n <= 20000) and d[-1] >= 1.5
    RES["predictions"]["Q1"] = {"diff_by_n": dict(zip(map(str, NS), d)), "pass": ok}; print("Q1", RES["predictions"]["Q1"], "->", "ĐÚNG" if ok else "SAI")
RES["seconds_p1fix"] = round(time.time() - T06, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save6(); print("status", RES["status"], RES["seconds_p1fix"], "s")
