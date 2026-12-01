# RUN 6 P5 prerequisite: G scores of the 72k model (full COCO run) on the unused val and test-C, recomputed from the STORED sums of the parts
# (n, sum f, sum f f^T, sum y, sum f y^T over the train blocks one|hold + one|nonhold) with the lambda chosen by the full run, applied to the
# stored [CLS, mean patch] features. No training, no feature extraction. CPU. Output fp32.
import os, glob, json, numpy as np
INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); WORK = os.environ.get("NB2_WORK", "/kaggle/working")
parts = {}
for f in glob.glob(f"{INPUT}/**/inventory.json", recursive=True):
    inv = json.load(open(f))
    if inv["mode"] == "full" and inv["backbone"] == BACKBONE: parts[inv["part"]] = os.path.dirname(f)
assert sorted(parts) == list(range(NPARTS)), sorted(parts); print("parts", sorted(parts))
S = {}
for p, d in parts.items():
    z = np.load(f"{d}/blocks.npz")
    for b in ["one|hold", "one|nonhold"]:
        for k in ["n", "sf", "sff", "sy", "sfy"]: S[k] = S.get(k, 0) + z[f"{b}|{k}"].astype(np.float64)
DF = S["sf"].shape[0]; G = np.zeros((DF, DF)); G[np.triu_indices(DF)] = S["sff"]; G = G + G.T - np.diag(np.diag(G))
n = float(S["n"]); mu = S["sf"] / n; Gc = G - n * np.outer(mu, mu); yb = S["sy"] / n; XtY = S["sfy"] - n * np.outer(mu, yb)
W = np.linalg.solve(Gc + G_LAM * np.trace(Gc) / DF * np.eye(DF), XtY); print("n train", n, "lambda (relative)", G_LAM)
R5 = np.load(sorted(glob.glob(f"{INPUT}/**/run5_{BACKBONE}_lpg_scores.npz", recursive=True))[0])
out = {}
for sp, key, ref in [("val", "val_unused", R5["val_unused_ids"]), ("testc", "testc", R5["testc_ids"])]:
    ids = np.concatenate([np.load(f"{parts[p]}/ids_{sp}.npy") for p in sorted(parts)])
    X = np.concatenate([np.concatenate([np.load(f"{parts[p]}/cls_{sp}.npy"), np.load(f"{parts[p]}/mp_{sp}.npy")], 1) for p in sorted(parts)]).astype(np.float64)
    pos = {int(i): r for r, i in enumerate(ids)}; X = X[[pos[int(i)] for i in ref]]
    out[f"{key}_G"] = ((X - mu) @ W + yb).astype(np.float32); out[f"{key}_ids"] = ref; print(key, out[f"{key}_G"].shape)
np.savez_compressed(f"{WORK}/run6_g72k_{BACKBONE}_scores.npz", **out); json.dump({"status": "OK", "lambda": G_LAM, "n_train": n}, open(f"{WORK}/results_run6_g72k_{BACKBONE}.json", "w"))
print("status OK")
