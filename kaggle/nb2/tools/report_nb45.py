"""Report for NB4 (Part A, old 10k val) and NB5 (Part B, unused val). usage: python report_nb45.py <kaggle dir> <out .md>"""
import csv, json, sys, os, numpy as np
K, MD = sys.argv[1:3]
GR = [("area_small", "Vật nhỏ"), ("area_medium", "Vật vừa"), ("area_large", "Vật lớn"), ("not_largest", "Không phải vật lớn nhất"), ("all", "Toàn bộ")]
LAB = {"1_cls": "(1) CLS ridge", "1_rp2048": "(1) CLS + RP-2048", "1_rp10000": "(1) CLS + RP-10000", "(2)": "(2) G: CLS + trung bình patch",
       "(4)": "(4) L: patch top-k", "(6)": "(6) CLS + α·z(L)", "S_(2)+a*z(L)": "S = (2) + α·z(L)", "U1_max_z": "U1 max z", "U2_max_platt": "U2 max Platt",
       "U3_noisy_or": "U3 noisy-OR", "U4_max_z_bias": "U4 max(z_G, z_L + b)"}
BK = {"dino": "DINOv2-reg", "sup": "ViT-B/16 in21k"}
def load(path):
    G = {}
    for r in csv.DictReader(open(path)):
        n = r["method"].split(" [")[0]; G[(n, r["group"])] = r
    return G
ps = lambda G, n, g: np.array([float(x) for x in G[(n, g)]["per_seed_mAP"].split(";")])
L = []
for bk, bname in BK.items():
    f4, f5 = f"{K}/nb4/out/{bk}/nb4_{bk}_groups.csv", f"{K}/nb5/out/{bk}/nb5_{bk}_groups.csv"
    if not os.path.exists(f4): continue
    G4 = load(f4); A4 = json.load(open(f"{K}/nb4/out/{bk}/nb4_{bk}_analysis.json")); R4 = json.load(open(f"{K}/nb4/out/{bk}/results_nb4_{bk}.json"))
    SEL = R4["selected_variant"]; L.append(f"\n## {bname}, 448x448\n\n**Biến thể được chọn trên phần giữ lại: {LAB[SEL]}** (mAP trên phần giữ lại, trung bình 3 seed: "
                                              + ", ".join(f"{LAB[n].split(':')[0]} {v:.2f}" for n, v in R4["holdout_mAP_mean"].items() if n.startswith("U")) + ")\n")
    P = {s: R4["selected"][f"union|{s}"] for s in map(str, R4["config"]["SEEDS"])} if "union|0" not in R4["selected"] else {s: R4["selected"][f"union|{s}"] for s in R4["config"]["SEEDS"]}
    L.append("Tham số chọn trên phần giữ lại (seed 0/1/2): k của L " + str([p["L_k"] for p in P.values()]) + ", ε của L " + str([p["L_eps"] for p in P.values()])
             + ", λ của G " + str([p["G_lam"] for p in P.values()]) + ", b của U4 " + str([p["U4_b"] for p in P.values()]) + ", α của S " + str([p["S_alpha"] for p in P.values()])
             + ", α của (6) " + str([p["6_alpha"] for p in P.values()]) + ", CLS của (6) " + str([p["6_cls"] for p in P.values()]) + ".\n")
    def tables(G, title, methods):
        nc = {g: G[("(2)", g)]["n_classes"] for g, _ in GR}
        for met in ["mAP", "AUROC"]:
            L.append(f"\n**{title}: {met}** (số lớp: " + ", ".join(f"{lab} {nc[g]}" for g, lab in GR) + ")\n")
            L.append("| Phương pháp | " + " | ".join(l for _, l in GR) + " |"); L.append("|---" * (len(GR) + 1) + "|")
            for n in methods:
                if (n, "all") not in G: continue
                L.append(f"| {LAB[n]}{' **[chọn]**' if n == SEL else ''} | " + " | ".join(f"{float(G[(n, g)][met]):.2f} ± {float(G[(n, g)][met + '_sd']):.2f}" for g, _ in GR) + " |")
    tables(G4, "Phần A, val cũ (10k ảnh)", ["(2)", "(4)", "(6)", "S_(2)+a*z(L)", "U1_max_z", "U2_max_platt", "U3_noisy_or", "U4_max_z_bias"])
    sh = A4["L_decides_pct"]
    L.append(f"\n**Head nào quyết** (biến thể được chọn, cặp (ảnh, lớp) dương trên val cũ): L quyết ở vật nhỏ {sh['area_small'][0]:.1f} ± {sh['area_small'][1]:.1f} %, "
             f"vật vừa {sh['area_medium'][0]:.1f} ± {sh['area_medium'][1]:.1f} %, vật lớn {sh['area_large'][0]:.1f} ± {sh['area_large'][1]:.1f} %. "
             f"Kỳ vọng (L > 50 % ở vật nhỏ, < 50 % ở vật lớn): **{'ĐÚNG' if A4['L_decides_expectation'] else 'SAI'}**.\n")
    pr = A4["prec_at_recall"]
    L.append("**Precision tại recall 50 % / 80 %** (trung bình qua lớp): " + "; ".join(f"{k.split('@')[0]} {pr[k][0]:.2f} / {pr[k.replace('R50', 'R80')][0]:.2f}" for k in pr if "R50" in k) + ".\n")
    L.append("**Kỳ vọng đặt trước cho biến thể được chọn so với (2)** (val cũ):\n"); L.append("| Nhóm | Mức hơn | Ngưỡng | Kết quả |"); L.append("|---|---|---|---|")
    for g, e in A4["expectations"].items(): L.append(f"| {dict(GR)[g]} | {e['gain']:+.2f} ± {e['sd']:.2f} | {e['rule']} | **{'ĐẠT' if e['pass'] else 'KHÔNG ĐẠT'}** |")
    if os.path.exists(f5):
        G5 = load(f5); R5 = json.load(open(f"{K}/nb5/out/{bk}/results_nb5_{bk}.json")); A5 = json.load(open(f"{K}/nb5/out/{bk}/nb5_{bk}_analysis.json"))
        u = R5["checks"]["unused_val"]
        L.append(f"\n### Phần B: val chưa dùng ({u['n_images']} ảnh; không trùng ảnh nào với val cũ; mô hình đóng băng, chấm đúng một lần)\n")
        L.append(f"Kiểm tra mô hình đóng băng tái tạo điểm của NB4 (sai số tương đối lớn nhất): {R5['checks']['frozen_reproduces_nb4']}.\n")
        tables(G5, "Phần B, val chưa dùng", ["1_cls", "1_rp10000", "(2)", "(4)", "(6)", "S_(2)+a*z(L)", "U1_max_z", "U2_max_platt", "U3_noisy_or", "U4_max_z_bias"])
        pr = A5["prec_at_recall"]
        L.append("\n**Precision tại recall 50 % / 80 %** (val chưa dùng): " + "; ".join(f"{k.split('@')[0]} {pr[k][0]:.2f} / {pr[k.replace('R50', 'R80')][0]:.2f}" for k in pr if "R50" in k) + ".\n")
        L.append(f"\n**Mức hơn so với (2): val cũ và val chưa dùng**\n"); L.append("| Phương pháp | Tập | " + " | ".join(l for _, l in GR) + " |"); L.append("|---" * (len(GR) + 2) + "|")
        for n in ["(6)", SEL]:
            for tag, G in [("val cũ (10k)", G4), (f"val chưa dùng ({u['n_images']})", G5)]:
                L.append(f"| {LAB[n]} | {tag} | " + " | ".join(f"{(ps(G, n, g) - ps(G, '(2)', g)).mean():+.2f} ± {(ps(G, n, g) - ps(G, '(2)', g)).std(ddof=1):.2f}" for g, _ in GR) + " |")
        L.append("\n**Kỳ vọng đặt trước, kiểm lại trên val chưa dùng:**\n"); L.append("| Nhóm | Mức hơn | Ngưỡng | Kết quả |"); L.append("|---|---|---|---|")
        for g, rule, f in [("area_large", ">= -0.5", lambda x: x >= -0.5), ("area_small", ">= +3", lambda x: x >= 3), ("area_medium", ">= +2", lambda x: x >= 2), ("all", ">= +2", lambda x: x >= 2)]:
            d = ps(G5, SEL, g) - ps(G5, "(2)", g); L.append(f"| {dict(GR)[g]} | {d.mean():+.2f} ± {d.std(ddof=1):.2f} | {rule} | **{'ĐẠT' if f(d.mean()) else 'KHÔNG ĐẠT'}** |")
open(MD, "w").write("\n".join(L) + "\n"); print("\n".join(L))
