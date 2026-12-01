"""Single-class images, part 1 (CPU, stored RUN 10 l18 test-C scores, no refit): within the test-C images with exactly one present class, split the
positive pairs by object size of that class in the image (largest non-crowd instance area: small < 32^2, medium < 96^2, large); AP of class c uses the
positives of the subgroup and every negative image of c. mAP of LP-G, L[RP 8192], AP; L - LP-G per size with weighted paired bootstrap (1000).
usage: python gap1.py <repo root> <instances_train2014.json> <out json>"""
import sys, json, os, numpy as np, torch
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r10_count.py")).read().split("OLD = ")[0].replace(
    "root, out = sys.argv[1:3]; ONLY = sys.argv[3] if len(sys.argv) > 3 else None", "root, ann, out = sys.argv[1:4]; ONLY = None"))
J = json.load(open(ann)); cats = sorted(J["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: i for i, c_ in enumerate(cats)}; rr = {int(i): r for r, i in enumerate(TC)}
A = np.zeros((N, C), np.float32)
for a in J["annotations"]:
    r = rr.get(a["image_id"])
    if r is not None and not a["iscrowd"]: A[r, cid[a["category_id"]]] = max(A[r, cid[a["category_id"]]], a["area"])
one_img = n_cls == 1; SZ = {"small": A < 32 ** 2, "medium": (A >= 32 ** 2) & (A < 96 ** 2), "large": A >= 96 ** 2}
GRP = {s: one_img for s in SZ}; MASK = {s: (~Y) | (Y & one_img[:, None] & m) for s, m in SZ.items()}
METH = ["LP-G", "L[V3-8192]", "AP"]; RES = {"n_positive_pairs": {s: int((Y & one_img[:, None] & m).sum()) for s, m in SZ.items()}, "n_classes_with_positives": {s: int((Y & one_img[:, None] & m).any(0).sum()) for s, m in SZ.items()}, "levels": {}}
for bk in ("dino", "dinov3b"):
    z = np.load(f"{root}/kaggle/run10/out/mlcil-run10-l18-{bk}/run10_18k_{bk}_testc_scores.npz"); assert (z["ids"] == TC).all()
    P = {m: prep(z[m]) for m in METH}; one = torch.ones(N, dtype=torch.float64); tab = {m: {s: float(torch.nanmean(ap(one, P[m], s))) * 100 for s in SZ} for m in METH}
    d = {s: tab["L[V3-8192]"][s] - tab["LP-G"][s] for s in SZ}; bs = {s: np.zeros(NB) for s in SZ}; gen = np.random.RandomState(0)
    for b in range(NB):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64)
        for s in SZ: bs[s][b] = (float(torch.nanmean(ap(w, P["L[V3-8192]"], s))) - float(torch.nanmean(ap(w, P["LP-G"], s)))) * 100
    ci = {s: [float(np.percentile(bs[s], 2.5)), float(np.percentile(bs[s], 97.5))] for s in SZ}
    h4 = d["large"] <= d["small"] - 3.0 and d["large"] <= d["medium"] - 3.0
    RES["levels"][f"{bk}|18k"] = {"mAP": tab, "L-LP-G": d, "ci": ci, "H4": {"pass": bool(h4)}}; print(bk, tab, d, ci, "H4", h4, flush=True)
json.dump(RES, open(out, "w"), indent=1); print("written", out)
