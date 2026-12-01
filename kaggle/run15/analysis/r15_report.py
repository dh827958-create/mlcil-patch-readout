"""Writes results/KET_QUA_RUN_15.md from the RUN 15 outputs present (missing parts are marked as pending)."""
import json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."; O = f"{root}/kaggle/run15/out"
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "") + f(x); fc = lambda c: f"[{fs(c[0])}; {fs(c[1])}]"; ok = lambda p: "ĐÚNG" if p else "SAI"
G5 = ["area_small", "area_medium", "area_large", "not_largest", "all"]; GC = ["1", "2", "3-4", "5+"]; NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; BK = list(NM); PEND = "(đang chạy)"
ld = lambda p: json.load(open(p)) if os.path.exists(p) else None
A = {b: ld(f"{O}/mlcil-run15a-{b}/results_run15a_{b}.json") for b in BK}; AC = ld(f"{root}/results/run15a_count.json") or {}
B = ld(f"{O}/mlcil-run15b-dinov2l/results_run15b_dino.json"); BC = ld(f"{root}/results/run15b_count.json")
CC = {b: (ld(f"{O}/mlcil-run15c-ctrain-{b}/results_run15c_ctrain_{b}.json") or ld(f"{O}/mlcil-run15c-ctrain10-{b}/results_run15c_ctrain10_{b}.json")) for b in BK}
D = ld(f"{O}/mlcil-run15a-dino/run15d/run15d_index.json")
L = ["# KẾT QUẢ RUN 15: seed của ma trận chiếu, DINOv2-L, attentive probe trên Objects365, hình định tính", "",
     "mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần. Mọi lựa chọn trên phần giữ lại. Mã: `kaggle/run15/`. Đầu ra: `kaggle/run15/out/`.", "", "## Dự đoán", "",
     "| Dự đoán | DINOv2-B | DINOv3-B |", "|---|---|---|"]
pa = lambda b, k, fn: fn(A[b]["predictions"][k]) if A[b] else PEND
L.append("| A1: độ lệch chuẩn qua 3 seed của L[RP 8192] (all) ≤ 0,15 | " + " | ".join(pa(b, "A1", lambda p: f"{ok(p['pass'])} ({p['sd']:.3f})".replace(".", ",")) for b in BK) + " |")
L.append("| A2: max − min của z(AP)+z(L) (all) ≤ 0,20 | " + " | ".join(pa(b, "A2", lambda p: f"{ok(p['pass'])} ({p['max_minus_min']:.3f})".replace(".", ",")) for b in BK) + " |")
L.append("| A3: mọi seed, z(AP)+z(L) − AP > 0 và cận dưới KTC > 0 | " + " | ".join(pa(b, "A3", lambda p: ok(p["pass"]) + " (" + "; ".join(f"s{s}: {fs(v['diff'])}, cận dưới {fs(v['ci_low'])}" for s, v in zip((0, 1, 2), p["per_seed"].values())) + ")") for b in BK) + " |")
if B:
    P = B["predictions"]; L += [f"| B1: DINOv2-L, L[V3] − LP-G ≥ +3,0 | {ok(P['B1']['pass'])} ({fs(P['B1']['diff'])}) | |", f"| B2: DINOv2-L, L[V3] − L[V0] ≥ +4,0 | {ok(P['B2']['pass'])} ({fs(P['B2']['diff'])}) | |",
                                f"| B3: DINOv2-L, S[LP] − LP-G ≥ +3,0 | {ok(P['B3']['pass'])} ({fs(P['B3']['diff'])}) | |"]
    if BC: L += [f"| B4: DINOv2-L, L[V3] − LP-G tăng đơn điệu theo số lớp và (5+) − (1) ≥ +5,0 | {ok(BC['B4']['pass'])} (đơn điệu: {'có' if BC['B4']['monotone'] else 'không'}; 5+ − 1 = {fs(BC['B4']['gap'])}) | |",
                 f"| B5: DINOv2-L, LP-G(1 lớp) − LP-G(5+) ≥ +12,0 | {ok(BC['B5']['pass'])} ({fs(BC['B5']['diff'])}) | |"]
else: L += ["| B1–B5 (DINOv2-L) | " + PEND + " | |"]
pc = lambda b, k, fn: fn(CC[b]["predictions"][k]) if CC[b] and CC[b].get("predictions") else PEND
L.append("| C1: O365, z(AP)+z(L) − AP ≥ +1,0 và cận dưới KTC > 0 | " + " | ".join(pc(b, "C1", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])}; cận dưới {fs(p['ci_low'])})") for b in BK) + " |")
L.append("| C2: O365, L − AP ≥ −1,0 | " + " | ".join(pc(b, "C2", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])})") for b in BK) + " |")
L.append("| C3: O365, AP − LP-G ≥ +3,0 | " + " | ".join(pc(b, "C3", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])})") for b in BK) + " |")
L += ["", "## Phần A: ba seed của ma trận chiếu W (COCO 18k, giao thức không khớp lại)", "",
      "Seed 0 là W của Run 7–12 (`manual_seed(s·100003 + 8192)`). Mỗi seed: thống kê và eps, k chọn lại trên phần giữ lại. S[LP] = z(LP-G) + α·z(L); z(AP)+z(L) = z(AP) + α·z(L) với AP đã lưu của Run 10; α chọn lại trên phần giữ lại cho từng seed.", ""]
for b in BK:
    J = A[b]
    if not J: L += [f"### {NM[b]}", "", PEND, ""]; continue
    T = J["testc"]; S = J["selected"]; al = J["alpha"]; ck = J["checks"]
    L += [f"### {NM[b]}", "", f"Ảnh: {J['n']['images']} (khớp {J['n']['fit']}, giữ lại {J['n']['hold']}).", "", "test-C, small / medium / large / not_largest / all:", "", "| Phương pháp | mAP |", "|---|---|"]
    for m in ["AP", "LP-G"] + [f"{x} s{s}" for s in (0, 1, 2) for x in ("L", "S[LP]", "zAP+zL")]: L.append(f"| {m.replace('zAP+zL', 'z(AP)+z(L)')} | " + " / ".join(f(T[m][g]) for g in G5) + " |")
    L += ["", "Tổng hợp qua 3 seed (nhóm all): trung bình / độ lệch chuẩn / max − min:", "", "| Phương pháp | Trung bình | Độ lệch chuẩn | max − min |", "|---|---|---|---|"]
    for m, v in J["seed_summary_all"].items(): L.append(f"| {m.replace('zAP+zL', 'z(AP)+z(L)')} | {f(v['mean'])} | {v['sd']:.3f} | {v['max_minus_min']:.3f} |".replace(".", ","))
    if b in AC:
        L += ["", "Theo số lớp trong ảnh (1 / 2 / 3–4 / 5+): từng seed, rồi trung bình ± độ lệch chuẩn (max − min):", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
        for m in ["AP", "LP-G"] + [f"{x} s{s}" for s in (0, 1, 2) for x in ("L", "S[LP]", "zAP+zL")]: L.append(f"| {m.replace('zAP+zL', 'z(AP)+z(L)')} | " + " | ".join(f(AC[b][m][g]) for g in GC) + " |")
        for m in ("L", "S[LP]", "zAP+zL"): L.append(f"| {m.replace('zAP+zL', 'z(AP)+z(L)')} (tổng hợp) | " + " | ".join(f"{f(AC[b][m + ' summary'][g]['mean'])} ± {AC[b][m + ' summary'][g]['sd']:.2f} ({AC[b][m + ' summary'][g]['max_minus_min']:.2f})".replace(".", ",") for g in GC) + " |")
    L += ["", "KTC z(AP)+z(L) − AP:", "", "| Seed | small | medium | large | not_largest | all |", "|---|---|---|---|---|---|"]
    for s in (0, 1, 2): L.append(f"| {s} | " + " | ".join(f"{fs(T[f'zAP+zL s{s}'][g] - T['AP'][g])} {fc(J['ci'][f'zAP+zL s{s} - AP'][g])}" for g in G5) + " |")
    L += ["", "Chọn trên phần giữ lại:", "", "| Seed | eps | k | mAP holdout | eps ở biên | α S[LP] | α z(AP)+z(L) |", "|---|---|---|---|---|---|---|"]
    for s in (0, 1, 2): x = S[f"seed{s}"]; L.append(f"| {s} | {x['eps']:g} | {x['k']} | {f(x['hold_mAP'])} | {'có' if x['eps_at_grid_edge'] else 'không'} | {al[f'seed{s}']['S[LP]']:g} | {al[f'seed{s}']['zAP+zL']:g} |")
    L += ["", f"Kiểm tra: seed 0 chọn eps, k trùng Run 10: {'có' if ck['seed0_selection_equals_run10'] else 'không'}; mAP holdout seed 0 − Run 10: {ck['seed0_hold_mAP_minus_run10']:.1e}; L seed 0 test-C − Run 10: lệch điểm tối đa {ck['seed0_testc_L_maxabs_minus_run10']:.1e}; "
          f"AP (checkpoint Run 10) holdout − Run 10: {ck['AP_hold_mAP_minus_run10']:.1e}; LP-G holdout − Run 10: {ck['LP-G_hold_mAP_minus_run10']:.1e}; z(AP)+z(L) với α = 1 (all) − Run 10: {ck['seed0_zAP+zL_alpha1_all_minus_run10']:.1e}; cos nhỏ nhất CLS test-C / đã lưu: {ck['testc_cls_vs_stored_cos_min']:.7f}.", "",
          f"Thời gian (s, T4): thống kê L 3 seed {J['timings']['L_stats_3seeds']:.0f}; giải 3 seed {J['timings']['L_solve_3seeds']:.0f}; chấm holdout 3 seed {J['timings']['L_holdout_scoring_3seeds']:.0f}; lượt test-C {J['pass_testc']['seconds']:.0f}. RAM tối đa {J['cpu_max_rss_GB']:.1f} GB; GPU tối đa {J['gpu_max_alloc_GB']:.1f} GB.", ""]
L += ["## Phần B: DINOv2-L/14 có register (COCO 18k)", ""]
if not B: L += [PEND, ""]
else:
    T = B["testc"]; S = B["selected"]; L += [f"Checkpoint: `{B.get('checkpoint', {}).get('timm_name', B['model'])}`; " + "; ".join(f"`{k}` sha256 {v[:16]}…" for k, v in B.get("checkpoint", {}).get("files", {}).items()) + f". Ảnh: khớp {B['n']['fit']}, giữ lại {B['n']['hold']}, test-C {B['n']['testc']}.", "",
                                             "test-C, small / medium / large / not_largest / all:", "", "| Phương pháp | mAP |", "|---|---|"]
    for m in ("G", "LP-G", "L[V0]", "L[V2]", "L[V3-8192]", "S", "S[LP]"): L.append(f"| {m} | " + " / ".join(f(T[m][g]) for g in G5) + " |")
    L += ["", "KTC:", "", "| Hiệu | small | medium | large | not_largest | all |", "|---|---|---|---|---|---|"]
    for p, c in B["ci"].items(): a_, b_ = p.split(" - "); L.append(f"| {p} | " + " | ".join(f"{fs(T[a_][g] - T[b_][g])} {fc(c[g])}" for g in G5) + " |")
    if BC:
        L += ["", "Theo số lớp (1 / 2 / 3–4 / 5+):", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
        for m, v in BC["mAP"].items(): L.append(f"| {m} | " + " | ".join(f(v[g]) for g in GC) + " |")
        L += ["", "| Hiệu [KTC] | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
        for p, d in BC["diff"].items(): L.append(f"| {p} | " + " | ".join(f"{fs(d[g])} {fc(BC['ci'][p][g])}" for g in GC) + " |")
        if BC.get("vs_base"): L += ["", "Chỉ báo số, bản L so với bản B (Run 10, 18k), nhóm all: " + "; ".join(f"{m}: {f(v['L'])} so với {f(v['B'])}" for m, v in BC["vs_base"].items()) + "."]
    L += ["", "Chọn trên phần giữ lại: " + "; ".join(f"{h}: eps {S[h]['eps']:g}, k {S[h]['k']}{' (eps ở biên)' if S[h]['eps_at_grid_edge'] else ''}" for h in ("L[V0]", "L[V2]", "L[V3-8192]")) + f"; G λ {S['G']['r_lam']:g}; LP-G lr {S['LP-G']['lr']:g}, epoch {S['LP-G']['epoch']}; α S {S['S_alpha']:g}, α S[LP] {S['S[LP]_alpha']:g}. PCA-256 giữ {100 * B['pca_explained_256']:.1f} % phương sai.", "",
          "Thời gian và bộ nhớ (T4): " + "; ".join(f"{ps} {k}: {v['seconds']:.0f} s (backbone {v['timing_s'].get('backbone', 0):.0f}, thống kê gốc {v['timing_s'].get('stats_raw', 0):.0f}, thống kê RP {v['timing_s'].get('stats_rp', 0):.0f}, chấm {sum(x for kk, x in v['timing_s'].items() if kk.startswith('score')):.0f}), GPU tối đa {v['gpu_max_alloc_GB']:.2f} GB" for ps, nm in (("lượt 1 (phần khớp)", "pass1"), ("lượt 2 (giữ lại + test-C)", "pass2")) for k, v in B[nm]['workers'].items()) + f"; giải V0+V2 {B['timings']['solve_V0_V2']:.1f} s, V3 {B['timings']['solve_V3']:.1f} s; RAM tối đa {B['cpu_max_rss_GB']:.1f} GB.", ""]
L += ["## Phần C: attentive probe trên Objects365", ""]
for b in BK:
    J = CC[b]
    if not J or not J.get("eval"): L += [f"### {NM[b]}", "", PEND, ""]; continue
    E = J["eval"]; n = J["n"]; L += [f"### {NM[b]}", "", f"**Số ảnh khớp thực tế: {n['fit']}** (giữ lại {n['hold']}, ảnh học dùng {n.get('learn_used', n['fit'] + n['hold'])}); đánh giá {n['eval']} ảnh, {n['classes_evaluated']} lớp.", "",
                                     "Nhóm của Run 3, small / medium / large / not_largest / all:", "", "| Phương pháp | mAP |", "|---|---|"]
    for m, v in E.items(): L.append(f"| {m} | " + " / ".join(f(v[g]) for g in G5) + " |")
    L += ["", "| Hiệu [KTC] | small | medium | large | not_largest | all |", "|---|---|---|---|---|---|"]
    for p, c in J["ci"].items(): a_, b_ = p.split(" - "); L.append(f"| {p} | " + " | ".join(f"{fs(E[a_][g] - E[b_][g])} {fc(c[g])}" for g in G5) + " |")
    L += ["", f"Theo số lớp (số ảnh: " + ", ".join(f"{g}: {J['by_count_n_images'][g]}" for g in GC) + "):", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
    for m, v in J["by_count"].items(): L.append(f"| {m} | " + " | ".join(f(v[g]) for g in GC) + " |")
    ap_ = J["AP"]; sa = ap_["selected"]; L += ["", f"AP: {ap_['params']:,} tham số".replace(",", ".") + f"; chọn lr {sa['lr']:g}, epoch {sa['epoch']} (holdout {f(sa['hold_mAP'])}); lr ở biên: {'có' if sa['lr_at_grid_edge'] else 'không'}; epoch ở biên: {'có' if sa['epoch_at_edge'] else 'không'}.", "",
                                               "| lr | " + " | ".join(sorted(next(iter(ap_['curves'].values())), key=int)) + " |", "|---|" + "---|" * len(next(iter(ap_['curves'].values())))]
    for lr, cv in ap_["curves"].items(): L.append(f"| {float(lr):g} | " + " | ".join(f(cv[e]) for e in sorted(cv, key=int)) + " |")
    s = J["selected"]; L += ["", f"L[RP 8192]: eps {s['L[V3-8192]']['eps']:g}, k {s['L[V3-8192]']['k']} (holdout {f(s['L[V3-8192]']['hold_mAP'])}); LP-G cấu hình P3 (lr {s['LP-G_P3']['lr']:g}, {s['LP-G_P3']['epoch']} epoch), khớp trên phần khớp; α z(AP)+z(L) {s['zAP+zL_alpha']:g}.",
          "Kiểm tra: " + "; ".join(f"{k}: {v if not isinstance(v, float) else f'{v:.2e}'}" for k, v in J["checks"].items()) + f". Thời gian (s): " + "; ".join(f"{k} {v:.0f}" for k, v in J["timings"].items()) + f"; RAM tối đa {J['cpu_max_rss_GB']:.1f} GB.", ""]
L += ["## Phần D: dữ liệu cho hình định tính (DINOv2-B, 18k, L[RP 8192] seed 0)", ""]
if not D: L += [PEND, ""]
else:
    L += [f"Quy tắc chọn: {D['rule']}", "", f"Đầu ra: `kaggle/run15/out/mlcil-run15a-dino/run15d/` (png 448×448, npz bản đồ {D['patch_grid']}×{D['patch_grid']}, `run15d_index.json`, `run15d_preview.png`). k = {D['k']}, α S[LP] = {D['alpha_S[LP]']:g}.", "",
          "| Ảnh | Nhóm | Lớp (cỡ) | z LP-G | z L | S[LP] | Patch cực đại (hàng, cột) | Số hộp |", "|---|---|---|---|---|---|---|---|"]
    for it in D["images"]:
        for c in it["classes"]: L.append(f"| {it['image_id']} | {it['group']} ({it['n_classes']} lớp) | {c['name']} ({c['size']}) | {fs(c['z_LP-G'])} | {fs(c['z_L'])} | {fs(c['S[LP]'])} | {tuple(c['max_patch_rowcol'])} | {len(c['boxes_xywh_448'])} |")
    if A["dino"]: L += ["", f"Kiểm tra: điểm L của ảnh dựng lại từ bản đồ (top-k) − điểm test-C: lệch tối đa {A['dino']['D']['check_L_score_maxabs_vs_testc']:.1e}.", ""]
L.append(open(f"{root}/kaggle/run15/analysis/r15_deviations.md").read())
open(f"{root}/results/KET_QUA_RUN_15.md", "w").write("\n".join(L) + "\n"); print("written")
