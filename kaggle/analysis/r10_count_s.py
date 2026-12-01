"""RUN 10 count-analysis add-on 2 (CPU): S (G + L[RP 8192]), U4 (G + L[RP 8192]) and U4[LP] (LP-G + L[RP 8192]) from the S notebooks
(run10s_{level}_{backbone}_testc_S.npz), by number of classes present in the image, with the conventions and the bootstrap resamples (seed 0, 1000)
of r10_count.py. Pairs: U4[LP] - S[LP], U4[LP] - LP-G, U4[LP] - L[V3-8192]. M1: group 1, U4[LP] - S[LP] >= +1.0; M2: group 5+, U4[LP] - S[LP] >= -1.0;
M3: group 1, U4[LP] - LP-G >= -2.0. Also checks that S[LP] of the S notebook equals S[LP][V3-8192] of Run 10.
usage: python r10_count_s.py <repo root> <out json> [ONLY key]"""
import sys, json, glob, os, numpy as np, torch
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r10_count.py")).read().split("OLD = ")[0])
OLD = json.load(open(out)) if os.path.exists(out) else {"levels": {}}; RES = {"levels": dict(OLD["levels"])}
NEW = ["S", "U4", "U4[LP]"]; PAIRS2 = [("U4[LP]", "S[LP]"), ("U4[LP]", "LP-G"), ("U4[LP]", "L[V3-8192]")]
for f in sorted(glob.glob(f"{root}/kaggle/run10/out/mlcil-run10s-*/run10s_*_testc_S.npz")):
    lv, bk = os.path.basename(f).split("_")[1:3]; key = f"{bk}|{lv}"
    if (ONLY and key != ONLY) or key in OLD["levels"]: continue
    zs = np.load(f); assert (zs["ids"] == TC).all()
    z = np.load(sorted(glob.glob(f"{root}/kaggle/run10/out/mlcil-run10-*/run10_{lv}_{bk}_testc_scores.npz"))[0]); assert (z["ids"] == TC).all()
    SCO = {"S": zs["S"], "U4": zs["U4"], "U4[LP]": zs["U4[LP]"], "S[LP]": z["S[LP][V3-8192]"], "LP-G": z["LP-G"], "L[V3-8192]": z["L[V3-8192]"]}
    chk = float(np.abs(zs["S[LP]"].astype(np.float64) - z["S[LP][V3-8192]"]).max())
    P = {m: prep(s) for m, s in SCO.items()}; one = torch.ones(N, dtype=torch.float64)
    tab = {m: {g: float(torch.nanmean(ap(one, P[m], g))) * 100 for g in GRP} for m in NEW}
    full = {m: {g: float(torch.nanmean(ap(one, P[m], g))) * 100 for g in GRP} for m in SCO}
    diffs = {f"{a} - {b}": {g: full[a][g] - full[b][g] for g in GRP} for a, b in PAIRS2}
    bs = {p: {g: np.zeros(NB) for g in GRP} for p in diffs}; gen = np.random.RandomState(0); need = sorted({m for p in PAIRS2 for m in p})
    for b in range(NB):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64)
        for g in GRP:
            c = {m: float(torch.nanmean(ap(w, P[m], g))) * 100 for m in need}
            for a_, b_ in PAIRS2: bs[f"{a_} - {b_}"][g][b] = c[a_] - c[b_]
        if b % 100 == 0: print(key, "boot", b, flush=True)
    ci = {p: {g: [float(np.percentile(v[g], 2.5)), float(np.percentile(v[g], 97.5))] for g in GRP} for p, v in bs.items()}
    m1 = diffs["U4[LP] - S[LP]"]["1"]; m2 = diffs["U4[LP] - S[LP]"]["5+"]; m3 = diffs["U4[LP] - LP-G"]["1"]
    RES["levels"][key] = {"mAP": tab, "mAP_check_reference": {m: full[m] for m in ("S[LP]", "LP-G", "L[V3-8192]")}, "diff": diffs, "ci": ci,
                          "check_S[LP]_maxabs_score_diff_vs_run10": chk,
                          "M1": {"diff": m1, "pass": bool(m1 >= 1.0)}, "M2": {"diff": m2, "pass": bool(m2 >= -1.0)}, "M3": {"diff": m3, "pass": bool(m3 >= -2.0)}}
    print(key, json.dumps({m: {g: round(v, 2) for g, v in t.items()} for m, t in tab.items()}), {q: RES["levels"][key][q] for q in ("M1", "M2", "M3")}, "chk", chk, flush=True)
    json.dump(RES, open(out, "w"), indent=1)
json.dump(RES, open(out, "w"), indent=1); print("written", out)
