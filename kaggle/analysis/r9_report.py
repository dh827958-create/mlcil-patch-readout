"""Writes results/KET_QUA_RUN_9.md from the Run 9 merge and Objects365 result jsons (missing ones are marked as pending)."""
import json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "") + f(x); fc = lambda c: f"[{fs(c[0])}; {fs(c[1])}]"
G5 = ["area_small", "area_medium", "area_large", "not_largest", "all"]; GC = ["1", "2", "3-4", "5+"]; NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; BK = list(NM)
def ld(p):
    p = os.path.join(root, p); return json.load(open(p)) if os.path.exists(p) else None
A = {b: ld(f"kaggle/run9/out/mlcil-run9-{b}-merge/results_run9_{b}.json") for b in BK}
B = {b: ld(f"kaggle/run9/out/mlcil-run9-o365-{b}/results_run9_o365_{b}.json") for b in BK}
PEND = "(đang chạy)"
def ok(p): return "ĐÚNG" if p else "SAI"
def cell(J, fn):
    return fn(J) if J else PEND
HEADS = [("V0 PCA-256", "L[V0]"), ("V2 gốc 768", "L[V2]"), ("V3 RP 8192", "L[V3-8192]")]
UN = ["", "S ", "S[LP] ", "U4 ", "U4[LP] "]
L = ["# KẾT QUẢ RUN 9: đầu patch rộng hơn trên toàn bộ dữ liệu", "",
     "Phần A: COCO 72.081 ảnh học (phần giữ lại cố định), test-C 10.000 ảnh. Phần B: Objects365 theo phần chia của Run 3 (20.000 ảnh học có phần giữ lại cố định, 10.000 ảnh đánh giá). "
     "Giao thức của full run, có khớp lại: lượt 1 thống kê, lượt 2 điểm phần giữ lại của mô hình chỉ khớp trên phần học (mọi eps, k ∈ {1, 3}), lượt 3 chấm test bằng mô hình khớp lại trên toàn bộ ảnh học. "
     "Chạy lại backbone, không lưu patch. mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần.", "",
     "Mã: `kaggle/run9/r9_part.py`, `r9_worker.py`, `r9_merge.py`, `r9_o365.py`. Đầu ra: `kaggle/run9/out/`.", "",
     "## Dự đoán (nhóm all)", "", "| Dự đoán | DINOv2-B | DINOv3-B |", "|---|---|---|"]
P = lambda J, k: J["predictions"][k]
L.append("| N1: COCO, L8192 − LP-G ≥ 0 | " + " | ".join(cell(A[b], lambda J: f"{ok(P(J,'N1')['pass'])} ({fs(P(J,'N1')['diff'])})") for b in BK) + " |")
L.append("| N2: COCO, L8192 − L[V0] ≥ +4,0 | " + " | ".join(cell(A[b], lambda J: f"{ok(P(J,'N2')['pass'])} ({fs(P(J,'N2')['diff'])})") for b in BK) + " |")
L.append("| N3: COCO, S[LP]8192 − S[LP]V0 ≥ +0,5 | " + " | ".join(cell(A[b], lambda J: f"{ok(P(J,'N3')['pass'])} ({fs(P(J,'N3')['diff'])})") for b in BK) + " |")
n4 = lambda J: f"{ok(P(J,'N4')['pass'])} (\\|ΔmAP\\| ≤ {max(abs(v) for v in P(J,'N4')['mAP_abs_diff'].values()):.1e}; trọng số ≤ {max(P(J,'N4')['weight_max_rel'].values()):.1e})"
L.append("| N4: COCO, incremental: \\|ΔmAP\\| < 0,05 và lệch trọng số tương đối < 1e-3, cả B0-C10 và B40-C10 | " + " | ".join(cell(A[b], n4) for b in BK) + " |")
L.append("| N5: O365, L8192 − L[V0] ≥ +2,0 | " + " | ".join(cell(B[b], lambda J: f"{ok(P(J,'N5')['pass'])} ({fs(P(J,'N5')['diff'])})") for b in BK) + " |")
L.append("| N6: O365, S[LP]8192 − S[LP]V0 ≥ +0,5 | " + " | ".join(cell(B[b], lambda J: f"{ok(P(J,'N6')['pass'])} ({fs(P(J,'N6')['diff'])})") for b in BK) + " |")
L.append("| Chỉ báo số: O365, L8192 − LP-G | " + " | ".join(cell(B[b], lambda J: fs(J['numbers_only']['L[V3-8192] - LP-G'])) for b in BK) + " |")
L.append("| Chỉ báo số: COCO, U4 − S (L8192) | " + " | ".join(cell(A[b], lambda J: fs(J['testc']['U4 L[V3-8192]']['all'] - J['testc']['S L[V3-8192]']['all'])) for b in BK) + " |")
L.append("| Chỉ báo số: O365, U4 − S (L8192) | " + " | ".join(cell(B[b], lambda J: fs(J['numbers_only']['U4 - S (L[V3-8192])'])) for b in BK) + " |")
def part(J, name, ev, bkn, is_o365):
    out = [f"### {name}, {bkn}", ""]
    if not J: return out + [PEND, ""]
    T = J[ev]
    out += ["Nhóm all:", "", "| Đầu | L | S | S[LP] | U4 | U4[LP] |", "|---|---|---|---|---|---|"]
    for hn, h in HEADS: out.append(f"| {hn} | " + " | ".join(f(T[u + h]['all']) for u in UN) + " |")
    out += ["", f"G {f(T['G']['all'])}; LP-G {f(T['LP-G']['all'])}.", "", "Đủ năm nhóm (small / medium / large / not_largest / all):", "", "| Phương pháp | mAP |", "|---|---|"]
    for m in T: out.append(f"| {m} | " + " / ".join(f(T[m][g]) for g in G5) + " |")
    out += ["", "KTC:", "", "| Hiệu | small | medium | large | not_largest | all |", "|---|---|---|---|---|---|"]
    for p, v in J["ci"].items():
        a, b_ = p.split(" - "); d = {g: T[a][g] - T[b_][g] for g in G5}
        out.append(f"| {p} | " + " | ".join(f"{fs(d[g])} {fc(v[g])}" for g in G5) + " |")
    bc = J["by_count"]; nimg = J.get("by_count_n_images") or {g: v["n_images"] for g, v in json.load(open(os.path.join(root, "results/run10_count.json")))["groups"].items()}
    out += ["", "mAP theo số lớp trong ảnh" + (f" (số ảnh: " + ", ".join(f"{g}: {nimg[g]}" for g in GC) + ")" if nimg else "") + ":", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
    for m, v in bc.items(): out.append(f"| {m} | " + " | ".join(f(v[g]) for g in GC) + " |")
    S = J["selected9"] if is_o365 else J["selected"]
    out += ["", "Chọn trên phần giữ lại:", "", "| Đầu | eps | k | mAP holdout | eps ở biên lưới | α (S) | α (S[LP]) | b (U4) | b (U4[LP]) |", "|---|---|---|---|---|---|---|---|---|"]
    for hn, h in HEADS:
        s = S[h]; out.append(f"| {h} | {s['eps']:g} | {s['k']} | {f(s['hold_mAP'])} | {'có' if s['eps_at_grid_edge'] else 'không'} | {s['S_alpha']:g} | {s['S[LP]_alpha']:g} | {s['U4_b']:g} | {s['U4[LP]_b']:g} |")
    C = J["checks"]
    if is_o365:
        g = S["G"]; lp = S["LP-G_P3"]
        out += ["", f"G: λ {g['r_lam']:g} (Run 3). LP-G: cấu hình P3 (lr {lp['lr']:g}, {lp['epoch']} epoch), huấn luyện lại.", "",
                f"Kiểm tra: L[V0] k = 1 (eps {S['L[V0] k=1 (check)']['eps']:g}) − L Run 3: lệch tối đa {max(abs(v) for v in C['V0_k1_minus_run3_L'].values()):.4f} (5 nhóm); G − G Run 3: {max(abs(v) for v in C['G_minus_run3_G'].values()):.1e}; LP-G − P3: {max(abs(v) for v in C['LP-G_minus_P3'].values()):.1e}; Run 3 dựng lại: {C['run3_reproduced_max_abs']:.1e}; cos nhỏ nhất CLS chạy lại / Run 3: {C['rerun_cls_vs_run3_cos_min']:.7f}. Số lớp được đánh giá: {J['n_classes_evaluated']}."]
        W = J["pass1"]["workers"]; sp = J["score_pass"]["workers"]
        out += ["", "Thời gian và bộ nhớ (T4):", "",
                f"- Lượt 1 ({len(W)} GPU): " + "; ".join(f"{k}: {v['seconds']:.0f} s ({v['images']} ảnh; backbone {v['timing_s']['backbone']:.0f}, V2 {v['timing_s']['raw']:.0f}, RP 8192 {v['timing_s']['rp']:.0f}), GPU tối đa {v['gpu_max_alloc_GB']:.2f} GB, accumulator {v['accumulator_bytes']/1e9:.2f} GB" for k, v in W.items()) + ".",
                f"- Giải đầu: " + "; ".join(f"{k} {v:.1f} s" for k, v in J["solve_seconds"].items()) + ".",
                "- Lượt 2 + 3 (một lượt backbone qua phần giữ lại + tập đánh giá): " + "; ".join(f"{k}: {v['seconds']:.0f} s ({v['images']} ảnh; backbone {v['timing_s']['backbone']:.0f}, V0 {v['timing_s']['score_pca0']:.0f}, V2 {v['timing_s']['score_raw']:.0f}, RP 8192 {v['timing_s']['score_rp8192']:.0f}), GPU tối đa {v['gpu_max_alloc_GB']:.2f} GB" for k, v in sp.items()) + ".",
                f"- Cả notebook: {J['seconds_run9']:.0f} s; RAM CPU tối đa {J['cpu_max_rss_GB']:.1f} GB.", ""]
    else:
        out += ["", f"G: λ {S['G_lambda']:g} (chọn trên phần giữ lại như full run). LP-G: cấu hình Run 5 (lr {S['LP-G_run5']['lr']:g}, wd {S['LP-G_run5']['wd']:g}, lịch {S['LP-G_run5']['schedule']} epoch, dừng ở epoch {S['LP-G_run5']['epoch']}), huấn luyện lại.", "",
                f"Kiểm tra: L[V0] − L của full run: lệch tối đa {max(abs(v) for v in C['V0_minus_full_run_L_testc'].values()):.4f} (5 nhóm); LP-G − Run 5 (all): {C['LP-G_testc_all_here_minus_run5']:.1e}; G − G full run: {max(abs(v) for v in C['G_minus_full_run_G_testc'].values()):.1e}; phủ đủ {C['parts_cover']['train']['n']} ảnh học (trùng {C['parts_cover']['train']['duplicates']}, thiếu {C['parts_cover']['train']['missing']}); cos nhỏ nhất CLS chạy lại / đã lưu: {C['rerun_cls_vs_stored_cos_min']:.7f}.", "",
                "Incremental (bỏ đếm lặp, V3) so với mô hình batch:", "", "| Giao thức | lệch trọng số tương đối lớn nhất | lệch tuyệt đối lớn nhất | ΔmAP small / medium / large / not_largest / all |", "|---|---|---|---|"]
        for pn in ("B0-C10", "B40-C10"):
            w = J["incremental_weights_vs_batch"][pn]; m = J["incremental_mAP_minus_batch"][pn]
            out.append(f"| {pn} | {w['max_rel']:.2e} | {w['max_abs']:.2e} | " + " / ".join(f"{m[g]:+.1e}" for g in G5) + " |")
        PW = J["pass1"]["workers"]; sp = J["score_pass"]["workers"]
        out += ["", "Thời gian và bộ nhớ (T4):", "",
                f"- Lượt 1 ({len(PW)} phần, mỗi phần một GPU): " + "; ".join(f"{k} {v['seconds']:.0f} s ({v['images']} ảnh; backbone {v['timing_s']['backbone']:.0f}, V2 {v['timing_s']['raw']:.0f}, RP 8192 {v['timing_s']['rp']:.0f})" for k, v in PW.items()) + f". GPU tối đa {max(v['gpu_max_alloc_GB'] for v in PW.values()):.2f} GB; accumulator {max(v['accumulator_bytes'] for v in PW.values())/1e9:.2f} GB mỗi phần.",
                f"- Giải đầu: chỉ khớp trên phần học V0+V2 {J['solve_seconds']['fit']['V0+V2']:.1f} s, V3 {J['solve_seconds']['fit']['V3']:.1f} s (8 eps); khớp lại V3 {J['solve_seconds']['refit']['V3']:.1f} s; incremental V3 B0-C10 {J['solve_seconds']['incremental_V3']['B0-C10']:.1f} s, B40-C10 {J['solve_seconds']['incremental_V3']['B40-C10']:.1f} s.",
                "- Lượt 2 + 3 (một lượt backbone qua phần giữ lại + test-C, 2 GPU): " + "; ".join(f"{k}: {v['seconds']:.0f} s ({v['images']} ảnh; backbone {v['timing_s']['backbone']:.0f}, V0 {v['timing_s']['score_pca0']:.0f}, V2 {v['timing_s']['score_raw']:.0f}, RP 8192 {v['timing_s']['score_rp8192']:.0f}), GPU tối đa {v['gpu_max_alloc_GB']:.2f} GB" for k, v in sp.items()) + ".",
                f"- Notebook merge: {J['seconds_run9']:.0f} s (nạp thống kê {J['seconds_load']:.0f} s); RAM CPU tối đa {J['cpu_max_rss_GB']:.1f} GB.", ""]
    return out
L += ["", "## Phần A: COCO 72k", ""]
for b in BK: L += part(A[b], "COCO", "testc", NM[b], False)
L += ["## Phần B: Objects365", ""]
for b in BK: L += part(B[b], "Objects365", "eval", NM[b], True)
DEV = ["## Sai lệch so với prompt", "",
 "1. **L[V0] ở COCO** không tích luỹ riêng: đầu được dựng từ thống kê 768 chiều qua cơ sở PCA-256 của full run (Pᵀ S P, Pᵀ μ). Về toán học là một; dòng kiểm tra V0 − full run ở trên cho thấy trùng.",
 "2. **Incremental B0-C10 và B40-C10 cho cùng một mô hình:** cả hai cộng thống kê của 8 nhóm xuất hiện lần đầu (nhóm theo task của B0-C10) theo cùng thứ tự; task đầu của B40-C10 là nhóm 0–3. Phép so với mô hình batch (tích luỹ theo batch trên mọi ảnh) vì vậy chỉ đo sai số do thứ tự cộng.",
 "3. **LP-G được huấn luyện lại** với cấu hình đã chọn (Run 5 cho COCO, P3 cho O365) chứ không nạp lại điểm. Kết quả trùng điểm đã lưu (dòng kiểm tra).",
 "4. **Hợp S, U4, S[LP], U4[LP]:** z chuẩn hoá và α, b chọn trên điểm phần giữ lại của các mô hình chỉ khớp trên phần học; chấm test bằng các mô hình khớp lại.",
 "5. **Account:** phần A chạy trên emmdua (DINOv2-B) và pmaiiiii (DINOv3-B), lượt 1 chia thành notebook theo phần rồi một notebook merge; phần B chạy trên nlnk1607 (DINOv2-B) và dyhngg (DINOv3-B)."]
k = 6
for nm, D_, o3 in (("COCO", A, False), ("O365", B, True)):
    for b in BK:
        J = D_[b]
        if not J: continue
        S = J["selected9"] if o3 else J["selected"]
        e = [h for _, h in HEADS if S[h]["eps_at_grid_edge"]]
        if e: DEV.append(f"{k}. **eps ở biên lưới ({nm}, {NM[b]}):** " + ", ".join(f"{h} (eps {S[h]['eps']:g})" for h in e) + "; giữ nguyên lựa chọn trên phần giữ lại."); k += 1
        if o3 and S["L[V0]"]["k"] != 1: DEV.append(f"{k}. **O365 {NM[b]}, L[V0]:** phần giữ lại chọn k = {S['L[V0]']['k']} (eps {S['L[V0]']['eps']:g}); phép kiểm tra tái tạo Run 3 dùng k = 1 vì L của Run 3 dùng k = 1."); k += 1
L += DEV
open(os.path.join(root, "results/KET_QUA_RUN_9.md"), "w").write("\n".join(L) + "\n"); print("written")
