"""RUN 10 add-on (CPU, stored test-C scores of Run 10, no backbone): mAP by number of classes present in the image.
Groups of test-C images by number of present classes: 1, 2, 3-4, >= 5. For a group, the AP of class c uses the positive (image, c) pairs of images in
the group and every negative image of c (the area-group convention of the main runs). Weighted paired bootstrap (Run 4), 1000 resamples of the 10k images.
usage: python r10_count.py <repo root> <out json>"""
import sys, json, glob, os, numpy as np, torch
root, out = sys.argv[1:3]; ONLY = sys.argv[3] if len(sys.argv) > 3 else None; torch.set_num_threads(int(os.environ.get('NT', os.cpu_count())))
L = dict(np.load(f"{root}/data/full_coco_lists.npz")); C = 80
Ylab = np.unpackbits(L["train_labels_packed"], axis=1)[:, :C].astype(bool); row = {int(i): r for r, i in enumerate(L["train_ids"])}
TC = L["testC_ids"]; Y = Ylab[[row[int(i)] for i in TC]]; n_cls = Y.sum(1)
GRP = {"1": n_cls == 1, "2": n_cls == 2, "3-4": (n_cls >= 3) & (n_cls <= 4), "5+": n_cls >= 5}
MASK = {g: (~Y) | (Y & m[:, None]) for g, m in GRP.items()}
METH = ["G", "LP-G", "L[V0]", "L[V3-8192]", "AP", "S[LP][V3-8192]", "z(AP)+z(L[V3-8192])"]; NB = 1000
PAIRS = [("L[V3-8192]", "LP-G"), ("AP", "LP-G"), ("S[LP][V3-8192]", "L[V3-8192]"), ("S[LP][V3-8192]", "LP-G"), ("S[LP][V3-8192]", "AP")]
Yt = torch.tensor(Y); N = len(Y)
def prep(S):
    o = torch.argsort(-torch.tensor(S, dtype=torch.float32), dim=0, stable=True); return o, torch.gather(Yt, 0, o).double(), {g: torch.gather(torch.tensor(M), 0, o).double() for g, M in MASK.items()}
def ap(w, P, g):
    o, yo, vo = P; ww = w[o] * vo[g]; wy = ww * yo; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
    for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
    npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return a
OLD = json.load(open(out)) if os.path.exists(out) else {"levels": {}}
RES = {"groups": {g: {"n_images": int(m.sum()), "n_positive_pairs": int((Y & m[:, None]).sum()), "n_classes_with_positives": int((Y & m[:, None]).any(0).sum())} for g, m in GRP.items()}, "levels": {}}
for f in sorted(glob.glob(f"{root}/kaggle/run10/out/mlcil-run10-*/run10_*_testc_scores.npz")):
    lv, bk = os.path.basename(f).split("_")[1:3]; z = np.load(f); assert (z["ids"] == TC).all(); key = f"{bk}|{lv}"
    if ONLY and key != ONLY: continue
    if key in OLD["levels"]: RES["levels"][key] = OLD["levels"][key]; print(key, "cached"); continue
    P = {m: prep(z[m]) for m in METH}; one = torch.ones(N, dtype=torch.float64)
    tab = {m: {g: float(torch.nanmean(ap(one, P[m], g))) * 100 for g in GRP} for m in METH}
    diffs = {f"{a} - {b}": {g: tab[a][g] - tab[b][g] for g in GRP} for a, b in PAIRS}
    bs = {p: {g: np.zeros(NB) for g in GRP} for p in diffs}; gen = np.random.RandomState(0); need = sorted({m for p in PAIRS for m in p})
    for b in range(NB):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64)
        for g in GRP:
            c = {m: float(torch.nanmean(ap(w, P[m], g))) * 100 for m in need}
            for a_, b_ in PAIRS: bs[f"{a_} - {b_}"][g][b] = c[a_] - c[b_]
    ci = {p: {g: [float(np.percentile(v[g], 2.5)), float(np.percentile(v[g], 97.5))] for g in GRP} for p, v in bs.items()}
    d = diffs["L[V3-8192] - LP-G"]; gs = list(GRP); mono = all(d[gs[i + 1]] > d[gs[i]] for i in range(len(gs) - 1)); gap = d["5+"] - d["1"]
    k = diffs["S[LP][V3-8192] - L[V3-8192]"]; kl = diffs["S[LP][V3-8192] - LP-G"]
    RES["levels"][key] = {"mAP": tab, "diff": diffs, "ci": ci, "prediction": {"monotone_increasing": mono, "gap_5plus_minus_1": gap, "pass": bool(mono and gap >= 5.0)},
                          "K1": {"diff_group1": k["1"], "pass": bool(k["1"] >= 2.0)}, "K2": {"diff_group5plus": k["5+"], "pass": bool(-0.5 <= k["5+"] <= 1.0)},
                          "K3": {"S[LP]-LP-G_by_group": kl, "pass": bool(all(v >= 0 for v in kl.values()))}}
    print(key, {m: {g: round(v, 2) for g, v in t.items()} for m, t in tab.items()}); print(key, "pred", RES["levels"][key]["prediction"], {q: RES["levels"][key][q]["pass"] for q in ("K1", "K2", "K3")}, flush=True); json.dump(RES, open(out, "w"), indent=1)
json.dump(RES, open(out, "w"), indent=1); print("written", out)
