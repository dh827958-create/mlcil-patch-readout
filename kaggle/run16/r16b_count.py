"""RUN 16 B item 5: mAP of w and w^obj by number of classes (r10_count conventions) + weighted-bootstrap CI of the difference."""
import sys, json, os, numpy as np, torch
root, out = sys.argv[1:3]
exec(open(os.path.join(root, "kaggle/analysis/r10_count.py")).read().split("OLD = ")[0].replace("root, out = sys.argv[1:3]; ONLY = sys.argv[3] if len(sys.argv) > 3 else None", "ONLY = None"))
R = {}
for bk in ("dino", "dinov3b"):
    z = np.load(f"{root}/kaggle/run16/out/mlcil-run16b-{bk}/run16b_9k_{bk}_testc_scores.npz"); assert (z["ids"] == TC).all(); P = {m: prep(z[m]) for m in ("w", "w_obj")}; one = torch.ones(N, dtype=torch.float64)
    tab = {m: {g: float(torch.nanmean(ap(one, P[m], g))) * 100 for g in GRP} for m in P}; bs = {g: np.zeros(NB) for g in GRP}; gen = np.random.RandomState(0)
    for b in range(NB):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64)
        for g in GRP: bs[g][b] = (float(torch.nanmean(ap(w, P["w_obj"], g))) - float(torch.nanmean(ap(w, P["w"], g)))) * 100
    R[bk] = {"mAP": tab, "diff": {g: tab["w_obj"][g] - tab["w"][g] for g in GRP}, "ci": {g: [float(np.percentile(bs[g], 2.5)), float(np.percentile(bs[g], 97.5))] for g in GRP}}
    print(bk, R[bk], flush=True)
json.dump(R, open(out, "w"), indent=1)
