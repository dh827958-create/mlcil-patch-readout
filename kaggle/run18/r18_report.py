"""Writes results/KET_QUA_RUN_18.md and results/run18.json from kaggle/run18/out (GPU notebooks mlcil-run18-*, CPU combination mlcil-run18c-*). usage: python r18_report.py <repo root>"""
import json, os, sys, glob
root = sys.argv[1]; O = f"{root}/kaggle/run18/out"
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "−") + f(abs(x)); fc = lambda c: f"[{fs(c[0])}; {fs(c[1])}]"; ok = lambda p: "ĐÚNG" if p else "SAI"; fe = lambda x: f"{x:.1e}"
pc = lambda x: ("−" if x < 0 else "") + f"{abs(x) * 100:.1f}".replace(".", ",") + " %"; th_ = lambda n: f"{n:,}".replace(",", "."); fg = lambda x: f"{x:g}".replace(".", ","); f3 = lambda x: f"{x:.3f}".replace(".", ",")
NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; BK = list(NM); GP = ["all", "1", "2", "3-4", "5+", "area_small", "area_medium", "area_large"]
GL = {"all": "all", "1": "1", "2": "2", "3-4": "3–4", "5+": "5+", "area_small": "small", "area_medium": "medium", "area_large": "large"}
RUN16B = {"dino": {"eps": 0.001, "cos": 0.59}, "dinov3b": {"eps": 0.01, "cos": 0.59}}; RHO = [0.05, 0.1, 0.25, 0.5]
ld = lambda p: json.load(open(p)) if p and os.path.exists(p) else None
G = {b: ld(f"{O}/mlcil-run18-{b}/results_run18_{b}.json") for b in BK}; CB = {b: ld(f"{O}/mlcil-run18c-{b}/run18_combine_{b}.json") for b in BK}
VN = {"w": "w (Run 10)", "G": "tinh chỉnh G", "L": "tinh chỉnh L", "w_obj": "w^obj (hộp, tính lại như Run 16 B)"}
L = ["# KẾT QUẢ RUN 18: tinh chỉnh tập patch dương không dùng hộp (COCO 9k)", "",
     "Đầu L[RP 8192] (seed 0, D = 8192, ε và k của Run 10), không huấn luyện. Vòng 0: w^(0) = (S_T + ε)^-1 (μ_c⁺ − μ) (= w của Run 10). Vòng r ≥ 1: với mỗi lớp c và mỗi ảnh dương, "
     "chấm patch bằng hướng của vòng trước, giữ ρ phần patch điểm cao nhất của ảnh, μ_c⁺(ρ) = trung bình φ trên các patch giữ lại (gộp mọi ảnh dương), giải lại với cùng S_T, μ, ε. "
     "G: hướng chấm toàn cục (vòng 2 dùng w^(1)). L: hướng chấm cục bộ theo task B0-C10, (S_t + ε_t)^-1 (μ_c⁺(·) − μ_t), S_t, μ_t trên mọi ảnh khớp có ≥ 1 lớp của task t "
     "(ε_t = ε·tr(S_t)/d; vòng 2 dùng hướng cục bộ của μ_c⁺ vòng 1); lời giải cuối dùng S_T, μ toàn cục. Lưới ρ ∈ {5, 10, 25, 50} % × số vòng {1, 2}; chọn theo mAP phần giữ lại của nhánh patch "
     "riêng (k của Run 10), cho từng backbone và từng bản. Phần giữ lại 9k (1.793 / 1.783 ảnh), test-C 10.000 ảnh. Ghép: z(nhánh nền) + α·z(nhánh patch), thống kê z và α chọn trên phần giữ lại "
     "(lưới α của Run 10 S); α = 1 cho AP. Ridge G tính lại (λ của Run 10); LP-G, AP: điểm 9k đã lưu của Run 16. KTC: bootstrap ghép cặp có trọng số, 1.000 lần, RandomState(0). mAP (%).", "",
     "Mã: `kaggle/run18/` (`r18.py`, `make_r18.py`, `r18_combine.py`, `make_r18c.py`, `r18_report.py`). Đầu ra: `kaggle/run18/out/`. Số liệu đầy đủ (kể cả KTC): `results/run18.json`.", ""]
# ---------------- predictions ----------------
def P(b, v, k, fn):
    J = CB[b]; return fn(J["predictions"][v][k] if v else J["predictions"][k]) if J else "(đang chạy)"
L += ["## Dự đoán (test-C, biến thể được chọn của mỗi bản)", "", "| Dự đoán | Bản | " + " | ".join(NM.values()) + " |", "|---|---|---|---|"]
for v in ("G", "L"):
    L.append(f"| P1: trung vị cos-S(w tinh chỉnh, w^obj) ≥ 0,70 | {v} | " + " | ".join(P(b, v, "P1", lambda p: f"{ok(p['pass'])} ({f(p['cos_median'])}; w: {f(p['cos_median_w'])})") for b in BK) + " |")
for v in ("G", "L"):
    L.append(f"| P2: R = (ref − w)/(w^obj − w), nhánh patch, nhóm 1 lớp, trong 30–60 % | {v} | " + " | ".join(P(b, v, "P2", lambda p: f"{ok(p['pass'])} ({pc(p['R'])})") for b in BK) + " |")
for v in ("G", "L"):
    L.append(f"| P3: small giảm, nhưng ít hơn bản hộp (−3,69 / −6,43) | {v} | " + " | ".join(P(b, v, "P3", lambda p: f"{ok(p['pass'])} ({fs(p['diff_small'])}; hộp {fs(p['box_ref_run16b'])})") for b in BK) + " |")
for v in ("G", "L"):
    L.append(f"| P4: nhánh patch, all: ref − w trong [−0,3; +1,0] | {v} | " + " | ".join(P(b, v, "P4", lambda p: f"{ok(p['pass'])} ({fs(p['diff_all'])})") for b in BK) + " |")
for v in ("G", "L"):
    L.append(f"| P5: Ridge+PB, all: giảm không quá 0,1 | {v} | " + " | ".join(P(b, v, "P5", lambda p: f"{ok(p['pass'])} ({fs(p['diff_all'])})") for b in BK) + " |")
L.append("| P6: \\|L − G\\| ≤ 0,3 (nhánh patch, all) | – | " + " | ".join(P(b, None, "P6", lambda p: f"{ok(p['pass'])} ({fs(p['L_minus_G'])})") for b in BK) + " |")
for v in ("G", "L"):
    L.append(f"| P7: vòng 2 thêm < 0,3 so với vòng 1 (ρ được chọn; test-C, all) | {v} | " + " | ".join(P(b, v, "P7", lambda p: f"{ok(p['pass'])} ({fs(p['r2_minus_r1_testc'])}; phần giữ lại {fs(p['r2_minus_r1_hold'])})") for b in BK) + " |")
L.append("| P8: L tăng dần = giải một lần, \\|hiệu mAP\\| < 1e-3 (test-C, all) | L | " + " | ".join(P(b, None, "P8", lambda p: f"{ok(p['pass'])} ({p['mAP_diff_testc']:+.1e})") for b in BK) + " |")
L += ["", "## Ngưỡng dừng", "", "ĐẠT nếu ở cả hai backbone: R ≥ 50 %, và Δall ≥ 0 cho cả nhánh patch riêng và Ridge+PB.", "", "| Bản | " + " | ".join(NM.values()) + " | Kết luận |", "|---|---|---|---|"]
for v in ("G", "L"):
    cells = [(f"R {pc(CB[b]['stop'][v]['R'])}; patch {fs(CB[b]['stop'][v]['patch_diff_all'])}; Ridge+PB {fs(CB[b]['stop'][v]['ridge_diff_all'])} → {'đạt' if CB[b]['stop'][v]['reached'] else 'không đạt'}") if CB[b] else "(đang chạy)" for b in BK]
    fin = all(CB[b] for b in BK); L.append(f"| {v} | " + " | ".join(cells) + " | " + (("**ĐẠT**" if all(CB[b]["stop"][v]["reached"] for b in BK) else "**KHÔNG ĐẠT**") if fin else "–") + " |")
L += ["", "Theo yêu cầu: dừng ở đây, không chạy 18k, không thử thêm quy tắc hay lưới khác.", ""]
# ---------------- per backbone ----------------
for b in BK:
    J, C = G[b], CB[b]; L += [f"## {NM[b]}", ""]
    if not J or "selected" not in J: L += ["(đang chạy)", ""]; continue
    S = J["selected"]; so = J["selected_obj"]; ck = J["checks"]; E0, K0 = J["run10_eps_k"]; tm = J["timings"]
    L += [f"- Biến thể được chọn: **G**: ρ = {S['G']['rho'] * 100:g} %, {S['G']['rounds']} vòng (mAP phần giữ lại {f(S['G']['hold_mAP'])}); **L**: ρ = {S['L']['rho'] * 100:g} %, {S['L']['rounds']} vòng ({f(S['L']['hold_mAP'])}). "
          f"Ở biên lưới: G ρ {'có' if S['G']['rho_at_grid_edge'] else 'không'}, số vòng {'có' if S['G']['rounds_at_grid_edge'] else 'không'}; L ρ {'có' if S['L']['rho_at_grid_edge'] else 'không'}, số vòng {'có' if S['L']['rounds_at_grid_edge'] else 'không'}.",
          f"- ε = {fg(E0)}, k = {K0} (Run 10, dùng cho w và mọi biến thể tinh chỉnh). w^obj: ε chọn lại trên phần giữ lại = {fg(so['eps'])} (k = 1; Run 16 B: {fg(RUN16B[b]['eps'])}){'; ở biên lưới' if so['eps_at_grid_edge'] else ''}; cos-S dùng ε = {fg(E0)}.",
          f"- Số ảnh: khớp {th_(J['n']['fit'])}, giữ lại {th_(J['n']['hold'])}, test-C {th_(J['n']['testc'])}; {J['n']['patches_per_image']} patch/ảnh. Số ảnh dương trung bình mỗi lớp " + f"{J['positive_images_per_class_mean']:.1f}".replace(".", ",") + ".",
          "- Số patch giữ lại trung bình mỗi lớp (trên mọi ảnh dương): " + "; ".join(f"ρ {r * 100:g} %: {th_(round(J['kept_patches_per_class_mean'][f'G r1 rho{r}']))} ({J['kept_per_image'][str(r)]} patch/ảnh)" for r in RHO) + " (như nhau cho G, L và hai vòng).",
          (f"- Thời gian (T4×2): thống kê {tm.get('stats_s', 0) / 60:.0f} phút; vòng 0 {tm.get('round0_s', 0) - tm.get('stats_s', 0):.0f} s; vòng 1 {tm.get('round1_s', 0) / 60:.1f} phút; vòng 1+2 {tm.get('round2_s', 0) / 60:.1f} phút; phần giữ lại {tm.get('holdout_s', 0) / 60:.1f} phút; "
          f"test-C {tm.get('testc_s', 0) / 60:.1f} phút; tổng {J['seconds_run18'] / 3600:.2f} giờ").replace(".", ",") + f". Trạng thái: {J['status']}.", ""]
    L += ["Kiểm tra:", "", "| Kiểm tra | Giá trị |", "|---|---|",
          f"| mAP phần giữ lại của w − Run 10 | {ck['w_hold_mAP_minus_run10']:+.1e} |", f"| điểm test-C của w − Run 10 (lệch tối đa) | {fe(ck['w_testc_maxabs_minus_run10'])} |",
          f"| Ridge G: mAP phần giữ lại − Run 10 | {ck['G_hold_mAP_minus_run10']:+.1e} |", f"| Ridge G: điểm test-C − Run 10 (lệch tối đa) | {fe(ck['G_testc_maxabs_minus_run10'])} |",
          f"| cos nhỏ nhất CLS test-C chạy lại / đã lưu | {ck['testc_cls_vs_stored_cos_min']:.7f} |",
          f"| thống kê tăng dần (dedup theo task) − một lần: S (tương đối), μ (tương đối), số patch | {fe(ck['incremental_stats_vs_oneshot']['S_max_rel'])}, {fe(ck['incremental_stats_vs_oneshot']['mu_max_rel'])}, {ck['incremental_stats_vs_oneshot']['nP_diff']:g} |",
          f"| số patch giữ lại = k_ρ × số ảnh dương (lệch tối đa) | {max(ck['kept_equals_k_times_positives'].values()):g} |"]
    if C:
        x = C["checks"]["w_obj: run18 - run16b"]; th = C["checks"]["w_obj_threshold"]
        L += [f"| w^obj test-C, Run 18 − Run 16 B: lệch tối đa ≤ 1e-3 × độ lệch chuẩn ({fe(th['maxabs_limit'])}) và \\|hiệu mAP all\\| ≤ 0,01 (ngưỡng đã đổi, xem dưới) | {fe(x['maxabs'])}; {x['mAP_diff']:+.1e} ({'đạt' if C['checks']['w_obj_pass'] else 'KHÔNG ĐẠT'}) |",
              f"| điểm phần giữ lại của w − Run 16 (hold_L, lệch tối đa) | {fe(C['checks']['w_hold_maxabs_vs_run16_hold_L'])} |"]
    L += [""]
    if C:
        L += ["**Ngưỡng kiểm w^obj đã đổi.** Ngưỡng ban đầu (lệch tuyệt đối tối đa ≤ 1e-3 so với điểm test-C đã lưu của Run 16 B) không đạt ở DINOv3-B (5,2e-3), phần ghép dừng (`out/mlcil-run18c-dinov3b-loi1/`). "
              "Lý do đổi: lệch tương đối chỉ ~3e-6, cùng cỡ với đầu w; lệch tuyệt đối lớn hơn vì thang điểm của w^obj lớn hơn; mAP all trùng; chính hai bản đã lưu của đầu w (Run 16 B và bản dựng lại Run 16) cũng lệch nhau ~1,1e-3. "
              "Theo quyết định của người dùng, ngưỡng mới: lệch tối đa ≤ 1e-3 × độ lệch chuẩn của điểm w^obj Run 18 và |hiệu mAP all| ≤ 0,01, áp dụng cho cả hai backbone; phần ghép dùng điểm w^obj của Run 18 (không trộn điểm của Run 16 B).", "",
              "Độ lớn chênh lệch (test-C):", "", "| So sánh | lệch tuyệt đối tối đa | phân vị 99,9 % | lệch tương đối tối đa | độ lệch chuẩn điểm | mAP all (hai bên) | hiệu mAP |", "|---|---|---|---|---|---|---|"]
        for k, lb in (("w_obj: run18 - run16b", "w^obj: Run 18 − Run 16 B"), ("w: run18 - run16b", "w: Run 18 − Run 16 B"), ("w: run16b - run16 rebuilt", "w: Run 16 B − Run 16 (bản dựng lại)")):
            x = C["checks"][k]; L.append(f"| {lb} | {fe(x['maxabs'])} | {fe(x['p99.9'])} | {fe(x['max_rel'])} | {f(x['std'])} | {x['mAP_a']:.4f} / {x['mAP_b']:.4f} | {x['mAP_diff']:+.1e} |")
        L += [""]
    L += ["### 6. Bảng phần giữ lại (mAP nhánh patch riêng, k của Run 10)", "", f"w: {f(J['hold_mAP']['w'])}; w^obj (ε {fg(so['eps'])}, k = 1): {f(J['hold_mAP']['w_obj'])}.", "",
          "| Bản | Vòng | " + " | ".join(f"ρ {r * 100:g} %" for r in RHO) + " |", "|---|---|---|---|---|---|"]
    for v in ("G", "L", "Linc"):
        for r in (1, 2): L.append(f"| {v if v != 'Linc' else 'L tăng dần'} | {r} | " + " | ".join(("**" if v != "Linc" and S[v]['name'] == f"{v} r{r} rho{x}" else "") + f(J["hold_mAP"][f"{v} r{r} rho{x}"]) + ("**" if v != "Linc" and S[v]['name'] == f"{v} r{r} rho{x}" else "") for x in RHO) + " |")
    L += ["", "(In đậm: biến thể được chọn.)", ""]
    if not C: L += ["(Phần ghép, nhóm, KTC: đang chạy.)", ""]; continue
    T = C["testc"]; CI = C["ci"]
    L += ["### 1. Nhánh patch riêng (test-C)", "", "| Đầu | " + " | ".join(GL[g] for g in GP) + " |", "|---" * (len(GP) + 1) + "|"]
    for p in ("w", "G", "L", "w_obj"): L.append(f"| {VN[p]} | " + " | ".join(f(T[f'patch {p}'][g]) for g in GP) + " |")
    L += ["", "### 2. Ghép với nhánh nền (test-C; α chọn trên phần giữ lại, AP: α = 1)", "", "| Ghép | Nhánh patch | all | 1 lớp | α |", "|---|---|---|---|---|"]
    for base in ("Ridge", "LP", "AP"):
        for p in ("w", "G", "L", "w_obj"):
            a = C["alpha"][f"{base}+{p}"]; L.append(f"| {base}+PB | {VN[p]} | {f(T[f'{base}+{p}']['all'])} | {f(T[f'{base}+{p}']['1'])} | {fg(a['alpha'])}{' (biên)' if a['at_grid_edge'] else ''} |")
    L += ["", "### 3. KTC 95 % của tinh chỉnh − w", "", "| Ô | Nhóm | G − w | L − w |", "|---|---|---|---|"]
    for g in GP: L.append(f"| nhánh patch | {GL[g]} | " + " | ".join(f"{fs(CI[f'patch {v} - patch w | {g}']['diff'])} {fc(CI[f'patch {v} - patch w | {g}']['ci'])}" for v in ("G", "L")) + " |")
    for base in ("Ridge", "LP", "AP"):
        for g in ("all", "1"): L.append(f"| {base}+PB | {GL[g]} | " + " | ".join(f"{fs(CI[f'{base}+{v} - {base}+w | {g}']['diff'])} {fc(CI[f'{base}+{v} - {base}+w | {g}']['ci'])}" for v in ("G", "L")) + " |")
    dob = T["patch w_obj"]["1"] - T["patch w"]["1"]
    L += ["", "### 4. R = (ref − w) / (w^obj − w), nhánh patch, nhóm 1 lớp", "", f"w^obj − w (nhóm 1 lớp) = {fs(dob)} (Run 16 B: +14,03 / +9,77).", "", "| Bản | ref − w | R |", "|---|---|---|"]
    for v in ("G", "L"): L.append(f"| {v} | {fs(T[f'patch {v}']['1'] - T['patch w']['1'])} | {pc(C['predictions'][v]['P2']['R'])} |")
    q = J["cos_S_quartiles"]
    L += ["", f"### 5. cos-S với hướng chỉ-vật (w^obj, ε = {fg(E0)}), trung vị trên {J['n_classes_cos']} lớp", "", "| Đầu | trung vị | tứ phân vị 25 / 75 % |", "|---|---|---|",
          f"| w (Run 16 B: {f(RUN16B[b]['cos'])}) | {f(J['cos_S_median']['w'])} | {f(q['w'][0])} / {f(q['w'][2])} |"]
    for v in ("G", "L"): L.append(f"| tinh chỉnh {v} ({S[v]['name']}) | {f(J['cos_S_median'][S[v]['name']])} | {f(q[S[v]['name']][0])} / {f(q[S[v]['name']][2])} |")
    L += ["", "Trung vị cos-S của mọi biến thể (vòng 1 / vòng 2):", "", "| Bản | " + " | ".join(f"ρ {r * 100:g} %" for r in RHO) + " |", "|---|---|---|---|---|"]
    for v in ("G", "L"): L.append(f"| {v} | " + " | ".join(f"{f(J['cos_S_median'][f'{v} r1 rho{r}'])} / {f(J['cos_S_median'][f'{v} r2 rho{r}'])}" for r in RHO) + " |")
    p7 = {v: C["predictions"][v]["P7"] for v in ("G", "L")}; p8 = C["predictions"]["P8"]; wi = ck["L_incremental_vs_oneshot_weight_max_rel"]; hi = ck["L_incremental_vs_oneshot_hold_mAP"]
    L += ["", "### Chi tiết P7, P8", "", "| Bản | ρ | vòng 1 (test-C, all) | vòng 2 | hiệu |", "|---|---|---|---|---|"]
    for v in ("G", "L"): r_ = p7[v]["rho"]; a1, a2 = T[f"patch {v} r1 rho{r_}"]["all"], T[f"patch {v} r2 rho{r_}"]["all"]; L.append(f"| {v} | {r_ * 100:g} % | {f(a1)} | {f(a2)} | {fs(a2 - a1)} |")
    L += ["", f"L tăng dần − giải một lần: mAP test-C (biến thể được chọn) {p8['mAP_diff_testc']:+.1e}; mAP phần giữ lại, mọi biến thể: tối đa {max(abs(x) for x in hi.values()):.1e}; "
          f"lệch trọng số tương đối tối đa {max(wi.values()):.1e}.", ""]
L += [open(f"{root}/kaggle/run18/r18_deviations.md").read().strip(), ""]
open(f"{root}/results/KET_QUA_RUN_18.md", "w").write("\n".join(L))
json.dump({"gpu": G, "combine": CB}, open(f"{root}/results/run18.json", "w"), indent=1, default=float); print("written")
