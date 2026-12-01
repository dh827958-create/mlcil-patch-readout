"""RUN 15 B: DINOv2-L, mAP by number of classes (r10_count conventions) + weighted-bootstrap CIs, B4 / B5, comparison with DINOv2-B (RUN 10, 18k)."""
import sys, json, os, numpy as np, torch
root, out = sys.argv[1:3]
exec(open(os.path.join(root, "kaggle/analysis/r10_count.py")).read().split("OLD = ")[0].replace("root, out = sys.argv[1:3]; ONLY = sys.argv[3] if len(sys.argv) > 3 else None", "ONLY = None"))
z = np.load(f"{root}/kaggle/run15/out/mlcil-run15b-dinov2l/run15b_18k_dinov2l_testc_scores.npz"); assert (z["ids"] == TC).all()
M = ["LP-G", "L[V0]", "L[V3-8192]", "S[LP]"]; P = {m: prep(z[m]) for m in M}; one = torch.ones(N, dtype=torch.float64)
tab = {m: {g: float(torch.nanmean(ap(one, P[m], g))) * 100 for g in GRP} for m in M}; pairs = [("L[V3-8192]", "LP-G"), ("L[V3-8192]", "L[V0]"), ("S[LP]", "LP-G")]
bs = {p: {g: np.zeros(NB) for g in GRP} for p in pairs}; gen = np.random.RandomState(0)
for b in range(NB):
    w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64)
    for g in GRP:
        c = {m: float(torch.nanmean(ap(w, P[m], g))) * 100 for m in M}
        for a_, b_ in pairs: bs[(a_, b_)][g][b] = c[a_] - c[b_]
d = {f"{a} - {b}": {g: tab[a][g] - tab[b][g] for g in GRP} for a, b in pairs}; gs = list(GRP); dd = d["L[V3-8192] - LP-G"]
mono = all(dd[gs[i + 1]] > dd[gs[i]] for i in range(len(gs) - 1)); gap = dd["5+"] - dd["1"]; b5 = tab["LP-G"]["1"] - tab["LP-G"]["5+"]
J10 = json.load(open(f"{root}/kaggle/run10/out/mlcil-run10-l18-dino/results_run10_l18_dino.json"))["levels"]["18k"]["testc"]; JL = json.load(open(f"{root}/kaggle/run15/out/mlcil-run15b-dinov2l/results_run15b_dino.json"))["testc"]
C10 = json.load(open(f"{root}/results/run10_count.json"))["levels"]["dino|18k"]["mAP"]
R = {"mAP": {"LP-G": tab["LP-G"], "L[V3-8192]": tab["L[V3-8192]"], "S[LP]": tab["S[LP]"], "L[V0]": tab["L[V0]"]}, "diff": d,
     "ci": {p: {g: [float(np.percentile(bs[tuple(p.split(" - "))][g], 2.5)), float(np.percentile(bs[tuple(p.split(" - "))][g], 97.5))] for g in GRP} for p in d},
     "B4": {"monotone": bool(mono), "gap": gap, "pass": bool(mono and gap >= 5.0)}, "B5": {"diff": b5, "pass": bool(b5 >= 12.0)},
     "vs_base": {"LP-G": {"L": JL["LP-G"]["all"], "B": J10["LP-G"]["all"]}, "L[V3-8192]": {"L": JL["L[V3-8192]"]["all"], "B": J10["L[V3-8192]"]["all"]}},
     "vs_base_by_count": {"LP-G (B)": C10["LP-G"], "L[V3-8192] (B)": C10["L[V3-8192]"]}}
json.dump(R, open(out, "w"), indent=1); print(json.dumps({k: R[k] for k in ("mAP", "B4", "B5", "vs_base")}, indent=0))
