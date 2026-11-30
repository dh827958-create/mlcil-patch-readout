"""Resolution test 224 vs 448: absolute mAP by object size, predictions D1/D2, no-harm checks.
usage: python compare_res.py <out_res dir> <output .md> <output .csv>"""
import csv, json, sys, numpy as np
OUT, MD, CSV = sys.argv[1:4]
METH = [("1_cls", "(1) CLS ridge"), ("1_rp10000", "(1) CLS + RP-10000"), ("2_cls+meanpatch", "(2) CLS + trung bình patch"),
        ("4_pos_topk|d256", "(4) patch top-k"), ("6_fuse4|d256", "(6) CLS + patch top-k"), ("8a_three_heads|d256", "(8a) ba head")]
GR = [("area_small", "Vật nhỏ"), ("area_medium", "Vật vừa"), ("area_large", "Vật lớn"), ("not_largest", "Không phải vật lớn nhất"), ("all", "Toàn bộ")]
BK = {"dino": "DINOv2-reg", "sup": "ViT-B/16 in21k"}
sd = lambda v: float(np.std(v, ddof=1))
L, rows = [], []
def per_seed(G, m, g): return np.array([float(x) for x in G[(m, g)]["per_seed_mAP"].split(";")])
verdicts = {}
for bk, bname in BK.items():
    G, R = {}, {}
    for r in [224, 448]:
        G[r] = {(x["method"], x["group"]): x for x in csv.DictReader(open(f"{OUT}/{bk}-{r}/nb2_{bk}_groups.csv"))}
        R[r] = json.load(open(f"{OUT}/{bk}-{r}/results_nb2_{bk}.json"))
    L.append(f"\n### {bname}\n")
    for r in [224, 448]:
        L.append(f"\n**{r}x{r}** ({R[r]['n_classes']['area_small']} lớp ở nhóm vật nhỏ, {R[r]['n_classes']['all']} lớp toàn bộ)\n")
        L.append("| Phương pháp | " + " | ".join(g[1] for g in GR) + " |"); L.append("|---" * (len(GR) + 1) + "|")
        for m, lab in METH:
            cells = []
            for g, _ in GR:
                v = per_seed(G[r], m, g); cells.append(f"{v.mean():.2f} ± {sd(v):.2f}")
                rows.append({"backbone": bk, "res": r, "method": m, "group": g, "mAP": round(v.mean(), 3), "sd": round(sd(v), 3), "per_seed": ";".join(map(str, v))})
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
    # chosen k / weights
    ks = {r: [R[r]["selected"][f"4_pos_topk|d256|{s}"]["k"] for s in R[r]["config"]["SEEDS"]] for r in [224, 448]}
    eps = {r: [R[r]["selected"][f"4_pos_topk|d256|{s}"]["r"] for s in R[r]["config"]["SEEDS"]] for r in [224, 448]}
    w8 = {r: [(R[r]["selected"][f"8a_three_heads|d256|{s}"]["w_meanpatch"], R[r]["selected"][f"8a_three_heads|d256|{s}"]["w_patch_topk"]) for s in R[r]["config"]["SEEDS"]] for r in [224, 448]}
    al = {r: [R[r]["selected"][f"6_fuse4|d256|{s}"]["alpha"] for s in R[r]["config"]["SEEDS"]] for r in [224, 448]}
    L.append(f"\nk được chọn cho (4) (seed 0/1/2): 224 → {ks[224]}, 448 → {ks[448]}. eps: 224 → {eps[224]}, 448 → {eps[448]}.")
    L.append(f"Trọng số (8a) (trung bình patch, top-k): 224 → {w8[224]}, 448 → {w8[448]}. α của (6): 224 → {al[224]}, 448 → {al[448]}.\n")
    # D1
    d1 = []
    for m, lab in METH:
        dv = per_seed(G[448], m, "area_small") - per_seed(G[224], m, "area_small")
        d1.append((lab, dv.mean(), max(sd(dv), sd(per_seed(G[448], m, "area_small")), sd(per_seed(G[224], m, "area_small")))))
    D1 = all(x[1] > 0 for x in d1)
    L.append(f"**D1 (mAP vật nhỏ ở 448 > ở 224, mọi phương pháp): {'ĐÚNG' if D1 else 'SAI'}**\n")
    L.append("| Phương pháp | mAP vật nhỏ 448 − 224 | > 2 SD? |"); L.append("|---|---|---|")
    for lab, m_, s_ in d1: L.append(f"| {lab} | {m_:+.2f} | {'có' if m_ > 2 * s_ else 'không'} (SD {s_:.2f}) |")
    # D2
    gain = lambda r, g: per_seed(G[r], "8a_three_heads|d256", g) - per_seed(G[r], "2_cls+meanpatch", g)
    d2 = {}
    for g in ["area_small", "area_medium"]:
        dv = gain(448, g) - gain(224, g); s_ = max(sd(dv), sd(gain(448, g)), sd(gain(224, g)))
        d2[g] = (gain(224, g).mean(), gain(448, g).mean(), dv.mean(), s_, dv.mean() > 0 and dv.mean() > 2 * s_)
    D2 = all(v[4] for v in d2.values())
    L.append(f"\n**D2 ((8a) − (2) ở vật nhỏ và vật vừa lớn hơn ở 448, vượt 2 SD): {'ĐÚNG' if D2 else 'SAI'}**\n")
    L.append("| Nhóm | (8a)−(2) ở 224 | (8a)−(2) ở 448 | Chênh 448−224 | SD dùng | Đạt? |"); L.append("|---|---|---|---|---|---|")
    for g, (a, b, c, s_, ok) in d2.items(): L.append(f"| {dict(GR)[g]} | {a:+.2f} | {b:+.2f} | {c:+.2f} | {s_:.2f} | {'có' if ok else 'không'} |")
    L.append("\n**Kiểm tra không gây hại: (8a) − (2)**\n"); L.append("| Nhóm | 224 | 448 |"); L.append("|---|---|---|")
    for g in ["area_large", "all"]:
        L.append(f"| {dict(GR)[g]} | " + " | ".join(f"{gain(r, g).mean():+.2f} ± {sd(gain(r, g)):.2f}" for r in [224, 448]) + " |")
    verdicts[bk] = {"D1": D1, "D2": D2, "d2": {k: [float(x) for x in v[:4]] + [bool(v[4])] for k, v in d2.items()},
                    "no_harm": {g: {r: float(gain(r, g).mean()) for r in [224, 448]} for g in ["area_large", "all"]}, "k": ks}
with open(CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open(MD, "w").write("\n".join(L) + "\n"); print("\n".join(L)); print(json.dumps(verdicts, indent=1))
