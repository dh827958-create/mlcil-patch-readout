"""Writes results/KET_QUA_RUN_10.md from the Run 10 result jsons, the timing notebook, Part B, and the count analyses (run10_count.json, run10_count_s.json)."""
import json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "") + f(x); fc = lambda c: f"[{fs(c[0])}; {fs(c[1])}]"
G5 = ["area_small", "area_medium", "area_large", "not_largest", "all"]; GC = ["1", "2", "3-4", "5+"]; NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; BK = list(NM)
ok = lambda p: "ĐÚNG" if p else "SAI"
ld = lambda p: json.load(open(os.path.join(root, p)))
A = {(b, lv): ld(f"kaggle/run10/out/mlcil-run10-{k}-{b}/results_run10_{k}_{b}.json") for b in BK for k, lv in (("a9", "9k"), ("l18", "18k"))}
T = {b: ld(f"kaggle/run10/out/mlcil-run10-t9-{b}/results_run10_t9_{b}.json") for b in BK}
PB = {b: ld(f"kaggle/run10/out/mlcil-run10-b-{b}/results_run10_b_{b}.json")["B"] for b in BK}
CNT = ld("results/run10_count.json"); CS = ld("results/run10_count_s.json")["levels"]
SETS = [(b, lv) for b in BK for lv in ("9k", "18k")]
L = ["# KẾT QUẢ RUN 10: attentive probe (đầu patch có huấn luyện) và phép tính phụ", "",
     "Phần A: COCO, mức 9k và 18k của P4, giao thức không khớp lại cho mọi phương pháp (như Run 8). Test-C 10.000 ảnh, mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần. "
     "Phần B: G-RP(20000) của Run 7 ghép với đầu L (PCA-256), COCO 72k. Kèm đo thời gian ở mức 9k và phân tích theo số lớp trong ảnh.", "",
     "Mã: `kaggle/run10/r10.py`, `r10_ap.py`, `r10_worker.py`, `r10t.py`, `r10b.py`, `r10s.py`; `kaggle/analysis/r10_count.py`, `r10_count_s.py`. Đầu ra: `kaggle/run10/out/`, `results/run10_count.json`, `results/run10_count_s.json`.", "",
     "## Dự đoán", "", "### Phần A (nhóm all)", "", "| Dự đoán | DINOv2-B | DINOv3-B |", "|---|---|---|"]
def pa(b, lv, k): p = A[(b, lv)]["predictions"][k]; return f"{ok(p['pass'])} ({fs(p['diff'])})"
L.append("| A1: mức 9k, L[RP 8192] − AP ≥ 0 | " + " | ".join(pa(b, "9k", "A1") for b in BK) + " |")
L.append("| A2: mức 18k, L[RP 8192] − AP ≥ −1,0 | " + " | ".join(pa(b, "18k", "A2") for b in BK) + " |")
L.append("| A3: mức 9k, AP − LP-G ≥ +1,0 | " + " | ".join(pa(b, "9k", "A3") for b in BK) + " |")
L += ["", "### Phân tích theo số lớp trong ảnh (từng backbone, từng mức)", "", "| Dự đoán | DINOv2-B 9k | DINOv2-B 18k | DINOv3-B 9k | DINOv3-B 18k |", "|---|---|---|---|---|"]
C = CNT["levels"]; key = lambda b, lv: f"{b}|{lv}"
L.append("| Hiệu L[RP 8192] − LP-G tăng đơn điệu theo số lớp, và nhóm 5+ − nhóm 1 ≥ +5,0 | " + " | ".join(f"{ok(C[key(*s)]['prediction']['pass'])} (đơn điệu: {'có' if C[key(*s)]['prediction']['monotone_increasing'] else 'không'}; 5+ − 1 = {fs(C[key(*s)]['prediction']['gap_5plus_minus_1'])})" for s in SETS) + " |")
L.append("| K1: nhóm 1 lớp, S[LP] − L[RP 8192] ≥ +2,0 | " + " | ".join(f"{ok(C[key(*s)]['K1']['pass'])} ({fs(C[key(*s)]['K1']['diff_group1'])})" for s in SETS) + " |")
L.append("| K2: nhóm 5+, S[LP] − L[RP 8192] trong [−0,5; +1,0] | " + " | ".join(f"{ok(C[key(*s)]['K2']['pass'])} ({fs(C[key(*s)]['K2']['diff_group5plus'])})" for s in SETS) + " |")
L.append("| K3: S[LP] ≥ LP-G ở cả bốn nhóm | " + " | ".join(f"{ok(C[key(*s)]['K3']['pass'])} (" + "; ".join(fs(C[key(*s)]['K3']['S[LP]-LP-G_by_group'][g]) for g in GC) + ")" for s in SETS) + " |")
for m, lab in (("M1", "M1: nhóm 1 lớp, U4[LP] − S[LP] ≥ +1,0"), ("M2", "M2: nhóm 5+, U4[LP] − S[LP] ≥ −1,0"), ("M3", "M3: nhóm 1 lớp, U4[LP] − LP-G ≥ −2,0")):
    L.append(f"| {lab} | " + " | ".join(f"{ok(CS[key(*s)][m]['pass'])} ({fs(CS[key(*s)][m]['diff'])})" if key(*s) in CS else "(chưa có)" for s in SETS) + " |")
L += ["", "Thứ tự trong ngoặc của K3: nhóm 1 / 2 / 3–4 / 5+.", "", "## Phần A: attentive probe trên COCO", ""]
METHA = ["AP", "G", "LP-G", "L[V0]", "L[V2]", "L[V3-8192]", "S[LP][V3-8192]", "z(AP)+z(L[V3-8192])"]
for b in BK:
    for lv in ("9k", "18k"):
        J = A[(b, lv)]; v = J["levels"][lv]; AP = v["AP"]; S = v["selected"]; seg = J["segments"]
        L += [f"### {NM[b]}, mức {lv}", "",
              f"Ảnh: {v['n']} (học {v['n_fit']}, giữ lại {v['n_hold']}). Đoạn patch đã lưu: " + "; ".join(f"{k}: {s['n']} ảnh (giữ lại {s['n_hold']}), mã ảnh {s['first_id']}–{s['last_id']}, sha256 danh sách {s['ids_sha256'][:12]}…" for k, s in seg.items()) + ".", "",
              "test-C, small / medium / large / not_largest / all:", "", "| Phương pháp | mAP |", "|---|---|"]
        for m in METHA: L.append(f"| {m} | " + " / ".join(f(v['testc'][m][g]) for g in G5) + " |")
        L += ["", "KTC:", "", "| Hiệu | small | medium | large | not_largest | all |", "|---|---|---|---|---|---|"]
        for p, c in v["ci"].items():
            a, b_ = p.split(" - "); d = {g: v["testc"][a][g] - v["testc"][b_][g] for g in G5}
            L.append(f"| {p}{' (chỉ báo)' if p.startswith('z(') else ''} | " + " | ".join(f"{fs(d[g])} {fc(c[g])}" for g in G5) + " |")
        sa = AP["selected"]
        L += ["", f"AP: {int(AP['params']):,} tham số".replace(",", ".") + f"; batch {AP['batch']}, {AP['epochs']} epoch, khởi động {AP['warmup_epochs']} epoch. Chọn lr {sa['lr']:g}, epoch {sa['epoch']}, mAP holdout {f(sa['hold_mAP'])}; lr ở biên lưới: {'có' if sa['lr_at_grid_edge'] else 'không'}; epoch ở biên: {'có' if sa['epoch_at_edge'] else 'không'}. Huấn luyện cả lưới {float(AP['seconds_train']):.0f} s, chấm holdout {float(AP['seconds_holdout_eval']):.0f} s (2 GPU T4).", "",
              "Đường mAP holdout theo epoch:", "", "| lr | " + " | ".join(sorted(next(iter(AP["curves"].values())), key=int)) + " |", "|---|" + "---|" * len(next(iter(AP["curves"].values())))]
        for lr, cv in AP["curves"].items(): L.append(f"| {float(lr):g} | " + " | ".join(f(cv[e]) for e in sorted(cv, key=int)) + " |")
        L += ["", "Cấu hình các phương pháp khác (chọn trên phần giữ lại):", "",
              f"- G: λ {S['G']['r_lam']:g} (holdout {f(S['G']['hold_mAP'])}). LP-G: lr {S['LP-G']['lr']:g}, wd {S['LP-G']['wd']:g}, epoch {S['LP-G']['epoch']} (holdout {f(S['LP-G']['hold_mAP'])}). S[LP]: α {S['S[LP][V3-8192]_alpha']:g}.",
              "- " + "; ".join(f"{h}: eps {S[h]['eps']:g}, k {S[h]['k']}, holdout {f(S[h]['hold_mAP'])}{', eps ở biên lưới' if S[h]['eps_at_grid_edge'] else ''}" for h in ("L[V0]", "L[V2]", "L[V3-8192]")) + ".",
              f"- Thời gian notebook: G + LP-G {v['seconds_G_LP']:.0f} s; thống kê L {v['seconds_L_stats']:.0f} s (L tổng {v['seconds_L_total']:.0f} s); AP {v['seconds_AP']:.0f} s; cả mức {v['seconds']:.0f} s. GPU tối đa {v['gpu_max_alloc_GB']:.2f} GB; RAM CPU tối đa {J['cpu_max_rss_GB']:.1f} GB. cos nhỏ nhất CLS test-C chạy lại / đã lưu: {v['testc_cls_vs_stored_cos_min']:.7f}.", ""]
L += ["## Thời gian học ở mức 9k (giây-GPU, T4)", "",
      "Đo lại trong notebook riêng (`r10t.py`) trên patch đã lưu, 1 GPU, không tính chạy backbone. Thời gian chấm test-C lấy từ log notebook a9 (2 GPU × 5.000 ảnh, cộng hai GPU; không tính backbone). mAP là nhóm all trên test-C của notebook a9.", "",
      "| Phương pháp | " + " | ".join(NM[b] for b in BK) + " |", "|---|---|---|"]
def tsc(b, key_):
    w = A[(b, "9k")]["levels"]["9k"]["pass_testc"]["workers"]; return sum(x["timing_s"][key_] for x in w.values())
for lr in ("0.0001", "0.0003", "0.001"): L.append(f"| AP, lr {float(lr):g}: huấn luyện 30 epoch / chấm holdout | " + " | ".join(f"{T[b]['timing'][f'AP_lr{lr}']['train_gpu_s']:.0f} / {T[b]['timing'][f'AP_lr{lr}']['holdout_eval_gpu_s']:.0f}" for b in BK) + " |")
L.append("| AP, cả lưới (3 lr) | " + " | ".join(f"{sum(T[b]['timing'][f'AP_lr{lr}']['train_gpu_s'] for lr in ('0.0001','0.0003','0.001')):.0f}" for b in BK) + " |")
L.append("| AP, chấm test-C | " + " | ".join(f"{tsc(b, 'score_ap'):.1f}" for b in BK) + " |")
for h, sk in (("L[V2]", "score_raw"), ("L[V3-4096]", None), ("L[V3-8192]", "score_rp8192")):
    L.append(f"| {h}: thống kê / giải 8 eps / chấm holdout | " + " | ".join(f"{T[b]['timing'][h]['stats_gpu_s']:.1f} / {T[b]['timing'][h]['solve_8eps_gpu_s']:.2f} / {T[b]['timing'][h]['holdout_scoring_gpu_s']:.1f}" for b in BK) + " |")
    if sk: L.append(f"| {h}: chấm test-C | " + " | ".join(f"{tsc(b, sk):.1f}" for b in BK) + " |")
    L.append(f"| {h}: bộ cộng dồn (MB) | " + " | ".join(f"{T[b]['timing'][h]['accumulator_MB']:.1f}" for b in BK) + " |")
L.append("| mAP all: AP / L[V2] / L[V3-8192] | " + " | ".join(" / ".join(f(A[(b, '9k')]['levels']['9k']['testc'][m]['all']) for m in ('AP', 'L[V2]', 'L[V3-8192]')) for b in BK) + " |")
L += ["", "L[V3-4096] không có điểm test-C ở mức 9k (Run 10 không chấm biến thể này).", "", "## Phần B: G-RP(20000) ghép đầu L (PCA-256), COCO 72k", "",
      "Từ số đã có của Run 7, không chạy lại backbone. Chỉ báo số.", ""]
for b in BK:
    B_ = PB[b]; s = B_["selected"]
    L += [f"### {NM[b]}", "", "test-C, small / medium / large / not_largest / all:", "", "| Phương pháp | mAP |", "|---|---|"]
    for m, v in B_["testc"].items(): L.append(f"| {m} | " + " / ".join(f(v[g]) for g in G5) + " |")
    L += ["", f"Chọn trên phần giữ lại: G-RP(20000) λ {s['G-RP(20000)_lambda']:g} (holdout {f(s['hold_mAP'])}); S α {s['S_alpha']:g} (full run: {s['S_alpha_full_run']:g}); U4 b {s['U4_b']:g} (full run: {s['U4_b_full_run']:g}); G λ {s['G_lambda']:g}; L eps {s['L_eps']:g}, k {s['L_k']}. Thời gian {B_['seconds']:.0f} s; GPU tối đa {B_['memory']['gpu_max_alloc_GB_per_device']:.2f} GB mỗi thiết bị ({B_['memory']['n_gpu']} GPU); RAM CPU tối đa {B_['memory']['cpu_max_rss_GB']:.1f} GB.", ""]
L += ["## Phân tích theo số lớp trong ảnh (CPU, từ điểm test-C đã lưu)", "",
      "Nhóm ảnh test-C theo số lớp có mặt: " + ", ".join(f"{g}: {CNT['groups'][g]['n_images']} ảnh, {CNT['groups'][g]['n_positive_pairs']} cặp dương, {CNT['groups'][g]['n_classes_with_positives']} lớp có dương" for g in GC) + ". AP của lớp c trong một nhóm dùng các cặp dương của ảnh trong nhóm và mọi ảnh âm của c. S, U4, U4[LP] lấy từ notebook S (`r10s.py`): G, L[RP 8192] và LP-G dựng lại, điểm phần giữ lại tính lại, α và b chọn trên phần giữ lại như Run 8.", ""]
for b, lv in SETS:
    k = key(b, lv); c = C[k]; cs = CS.get(k)
    L += [f"### {NM[b]}, mức {lv}", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
    for m in ("G", "LP-G", "L[V0]", "L[V3-8192]", "AP", "S[LP][V3-8192]", "z(AP)+z(L[V3-8192])"): L.append(f"| {m} | " + " | ".join(f(c['mAP'][m][g]) for g in GC) + " |")
    if cs:
        for m, lab in (("S", "S (G + L[V3-8192])"), ("U4", "U4 (G + L[V3-8192])"), ("U4[LP]", "U4[LP] (LP-G + L[V3-8192])")): L.append(f"| {lab} | " + " | ".join(f(cs['mAP'][m][g]) for g in GC) + " |")
    L += ["", "| Hiệu [KTC] | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
    for p, d in c["diff"].items(): L.append(f"| {p} | " + " | ".join(f"{fs(d[g])} {fc(c['ci'][p][g])}" for g in GC) + " |")
    if cs:
        for p, d in cs["diff"].items(): L.append(f"| {p} | " + " | ".join(f"{fs(d[g])} {fc(cs['ci'][p][g])}" for g in GC) + " |")
        L.append(f"\nKiểm tra: S[LP] của notebook S trùng điểm đã lưu của Run 10 (lệch điểm tối đa {cs['check_S[LP]_maxabs_score_diff_vs_run10']:.1e}).")
    L.append("")
L.append(open(os.path.join(root, "kaggle/analysis/r10_deviations.md")).read())
open(os.path.join(root, "results/KET_QUA_RUN_10.md"), "w").write("\n".join(L) + "\n"); print("written")
