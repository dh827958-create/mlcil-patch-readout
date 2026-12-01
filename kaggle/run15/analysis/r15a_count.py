"""RUN 15 A: mAP by number of classes in the image (1 / 2 / 3-4 / 5+) for every seed (conventions of r10_count.py), from the stored test-C scores."""
import sys, json, os, numpy as np, torch
root, out = sys.argv[1:3]
exec(open(os.path.join(root, "kaggle/analysis/r10_count.py")).read().split("OLD = ")[0].replace("root, out = sys.argv[1:3]; ONLY = sys.argv[3] if len(sys.argv) > 3 else None", "ONLY = None"))
R = {}
for bk in ("dino", "dinov3b"):
    z = np.load(f"{root}/kaggle/run15/out/mlcil-run15a-{bk}/run15a_18k_{bk}_testc_scores.npz"); assert (z["ids"] == TC).all(); one = torch.ones(N, dtype=torch.float64)
    R[bk] = {m: {g: float(torch.nanmean(ap(one, prep(z[m]), g))) * 100 for g in GRP} for m in z.files if m != "ids"}
    for m in ("L", "S[LP]", "zAP+zL"):
        v = {g: [R[bk][f"{m} s{s}"][g] for s in (0, 1, 2)] for g in GRP}
        R[bk][f"{m} summary"] = {g: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "max_minus_min": float(max(x) - min(x))} for g, x in v.items()}
json.dump(R, open(out, "w"), indent=1); print(json.dumps({bk: {k: v for k, v in R[bk].items() if "summary" in k} for bk in R}, indent=0)[:3000])
