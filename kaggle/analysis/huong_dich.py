"""Whitened direction of positives vs negatives in the (z_G, z_L) plane, per class and object-size group (CPU; stored scores, no new features).
usage: python huong_dich.py <root with <bk>/{nb4,nb6,nb7}> <repo results md> <nb7 per-seed csv dir>
z_G, z_L: the 20k-subset models frozen by NB4 (seed 0), z statistics of NB4's holdout, on the unused val (30,137 images), as NB7 ("NB4 U4")."""
import sys, json, numpy as np, pandas as pd, sys as _s
root, out_md, csvdir = sys.argv[1:4]
sys.path.insert(0, f"{csvdir}/../../nb2/src"); from c2_lib import mAP
def sqrtm_inv(S): w, V = np.linalg.eigh(S); return V @ np.diag(w ** -0.5) @ V.T
RES = {}; TAB = {}
for bk in ["dino", "dinov3b"]:
    d = f"{root}/{bk}"; M = np.load(f"{d}/nb7/feats_{bk}/meta.npz"); Y = M["val_labels"].astype(bool); A = M["val_maxarea"]; C = Y.shape[1]; names = M["class_names"]
    FR = json.load(open(f"{d}/nb4/frozen_{bk}/frozen.json")); f4 = np.load(f"{d}/nb4/frozen_{bk}/frozen_seed0.npz"); GH, LH = FR["G"], FR["L"]
    X = np.concatenate([np.load(f"{d}/nb7/feats_{bk}/val_cls.npy"), np.load(f"{d}/nb7/feats_{bk}/val_meanpatch.npy")], 1).astype(np.float32)
    g = (X - f4[f"{GH}|mx"]) @ f4[f"{GH}|W"] + f4[f"{GH}|my"]
    keys = json.load(open(f"{d}/nb6/cl_frozen_{bk}/final_state.json"))["keys"]; l = np.load(f"{d}/nb7/feats_{bk}/val_lscore.npy", mmap_mode="r")[keys.index("A|0")].astype(np.float64)
    zG = (g - f4[f"{GH}|zmu"]) / f4[f"{GH}|zsd"]; zL = (l - f4[f"{LH}|zmu"]) / f4[f"{LH}|zsd"]
    # check: the same scores as NB7 ("NB4 (2) G", "NB4 (4) L", "NB4 U4", seed 0, all)
    ref = pd.read_csv(f"{csvdir}/{bk}/out/nb7/nb7_{bk}_unused_val_per_seed.csv"); ref = ref[(ref.seed == 0) & (ref.group == "all") & (ref.protocol == "B40-C10")]
    chk = {m: (mAP(s, Y), float(ref[ref.method == m]["mAP"].iloc[0])) for m, s in [("NB4 (2) G", g), ("NB4 (4) L", l), ("NB4 U4", np.maximum(zG, zL + float(f4["U4_b"])))]}
    print(bk, "reproduces NB7 (mAP here, NB7):", chk); assert all(abs(a - b) < 0.01 for a, b in chk.values())
    grp = {"small": A < 32 ** 2, "medium": (A >= 32 ** 2) & (A < 96 ** 2), "large": A >= 96 ** 2}
    rows = []
    for c in range(C):
        neg = ~Y[:, c]; P = {s: Y[:, c] & m[:, c] for s, m in grp.items()}
        if P["medium"].sum() < 30 or P["large"].sum() < 30: continue
        Z0 = np.stack([zG[neg, c], zL[neg, c]], 1); mu0 = Z0.mean(0); S0 = np.cov(Z0.T); Wh = sqrtm_inv(S0); r = {"class": str(names[c]), "rho_neg": float(np.corrcoef(Z0.T)[0, 1])}
        for s, m in P.items():
            r[f"n_{s}"] = int(m.sum())
            if m.sum() == 0: r[f"theta_{s}"] = np.nan; r[f"len_{s}"] = np.nan; continue
            ms = np.array([zG[m, c].mean(), zL[m, c].mean()]) - mu0; v = Wh @ ms
            r[f"theta_{s}"] = float(np.degrees(np.arctan2(v[1], v[0]))); r[f"len_{s}"] = float(np.linalg.norm(v))
        r["D"] = r["theta_medium"] - r["theta_large"]; rows.append(r)
    T = pd.DataFrame(rows); TAB[bk] = T
    q = lambda x: [float(np.nanpercentile(x, 25)), float(np.nanmedian(x)), float(np.nanpercentile(x, 75))]
    R = {"n_classes": len(T), "theta_small": q(T.theta_small), "n_classes_with_small": int(T.theta_small.notna().sum()), "theta_medium": q(T.theta_medium), "theta_large": q(T.theta_large),
         "D": q(T.D), "D_pos": int((T.D > 0).sum()), "len_median": {s: float(np.nanmedian(T[f"len_{s}"])) for s in grp}, "rho_neg_median": float(T.rho_neg.median()), "check_vs_NB7": chk}
    R["H1"] = R["D"][1] >= 40; R["H2"] = R["D_pos"] >= 0.8 * len(T); R["reject_if_median_D_below_20"] = R["D"][1] < 20; RES[bk] = R
    print(bk, json.dumps({k: v for k, v in R.items() if k != "check_vs_NB7"}))
f = lambda x: f"{x:.1f}"
L = ["# Phép đo hướng dịch: hướng đã làm trắng của ảnh dương so với ảnh âm trong mặt phẳng (z_G, z_L)", "",
     "- **Dữ liệu:** val chưa dùng (30.137 ảnh), mô hình NB4 của tập con 20k, seed 0, z theo holdout NB4 (giống \"NB4 U4\" của NB7). Không trích feature mới, chạy trên CPU.",
     "- **Kiểm tra tái tạo:** mAP của G, L và U4 tính lại khớp NB7 seed 0 (sai lệch dưới 0,01 mAP).",
     "- **Nhóm kích cỡ:** như mAP theo kích cỡ, theo diện tích mask lớn nhất của lớp trong ảnh: nhỏ < 32², vừa 32²–96², lớn ≥ 96².",
     "- **Lớp được tính:** chỉ lớp có ít nhất 30 ảnh dương ở cả nhóm vừa và nhóm lớn.",
     "- **theta nhỏ:** tính khi lớp có ít nhất 1 ảnh dương nhỏ; số ảnh dương có ghi trong bảng theo lớp.",
     "- **Góc:** θ = atan2(v_L, v_G) theo độ (0 = thuần G, 90 = thuần L), v_s = Σ0^(-1/2)·m_s.", "",
     "## Tóm tắt (tứ phân vị 25% / trung vị / 75% qua các lớp)", "",
     "| Đại lượng | DINOv2-B | DINOv3-B |", "|---|---|---|"]
for k, lab in [("theta_small", "θ nhỏ"), ("theta_medium", "θ vừa"), ("theta_large", "θ lớn"), ("D", "D = θ vừa − θ lớn")]:
    L.append(f"| {lab} | " + " | ".join(" / ".join(f(x) for x in RES[b][k]) for b in TAB) + " |")
L += [f"| số lớp | " + " | ".join(str(RES[b]["n_classes"]) for b in TAB) + " |", f"| số lớp có θ nhỏ | " + " | ".join(str(RES[b]["n_classes_with_small"]) for b in TAB) + " |",
      f"| số lớp có D > 0 | " + " | ".join(f"{RES[b]['D_pos']} / {RES[b]['n_classes']}" for b in TAB) + " |"]
for s, lab in [("small", "nhỏ"), ("medium", "vừa"), ("large", "lớn")]: L.append(f"| trung vị \\|v\\| {lab} | " + " | ".join(f"{RES[b]['len_median'][s]:.2f}" for b in TAB) + " |")
L += [f"| trung vị tương quan z_G, z_L trên ảnh âm | " + " | ".join(f"{RES[b]['rho_neg_median']:.3f}" for b in TAB) + " |", "",
      "## Dự đoán đặt trước", "", "| Dự đoán | DINOv2-B | DINOv3-B |", "|---|---|---|",
      "| H1: trung vị D ≥ 40° | " + " | ".join(("ĐÚNG" if RES[b]["H1"] else "SAI") + f" ({RES[b]['D'][1]:.1f}°)" for b in TAB) + " |",
      "| H2: D > 0 ở ít nhất 80% số lớp | " + " | ".join(("ĐÚNG" if RES[b]["H2"] else "SAI") + f" ({RES[b]['D_pos']}/{RES[b]['n_classes']})" for b in TAB) + " |",
      "| Bác bỏ cách giải thích nếu trung vị D < 20° | " + " | ".join(("BÁC BỎ" if RES[b]["reject_if_median_D_below_20"] else "không bác bỏ") for b in TAB) + " |", ""]
for b, T in TAB.items():
    L += [f"## Bảng theo lớp: {'DINOv2-B' if b == 'dino' else 'DINOv3-B'}", "", "| Lớp | n nhỏ | n vừa | n lớn | θ nhỏ | θ vừa | θ lớn | D | \\|v\\| nhỏ | \\|v\\| vừa | \\|v\\| lớn | ρ âm |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        L.append(f"| {r['class']} | {r.n_small} | {r.n_medium} | {r.n_large} | {f(r.theta_small)} | {f(r.theta_medium)} | {f(r.theta_large)} | {f(r.D)} | {r.len_small:.2f} | {r.len_medium:.2f} | {r.len_large:.2f} | {r.rho_neg:.3f} |")
    L.append("")
open(out_md, "w").write("\n".join(L)); json.dump(RES, open(out_md.replace(".md", ".json"), "w"), indent=1, default=float)
for b, T in TAB.items(): T.to_csv(out_md.replace(".md", f"_{b}.csv"), index=False)
print("written", out_md)
