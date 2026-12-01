"""Writes results/KET_QUA_RUN_16.md (part A from results/run16a_gate.json, part B from kaggle/run16/out + results/run16b_count.json); missing parts marked as pending."""
import json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."; O = f"{root}/kaggle/run16/out"
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "") + f(x); fc = lambda c: f"[{fs(c[0])}; {fs(c[1])}]"; ok = lambda p: "ĐÚNG" if p else "SAI"
G5 = ["area_small", "area_medium", "area_large", "not_largest", "all"]; GC = ["1", "2", "3-4", "5+"]; NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; BK = list(NM); PEND = "(đang chạy)"
ld = lambda p: json.load(open(p)) if os.path.exists(p) else None
A = ld(f"{root}/results/run16a_gate.json"); H = {b: ld(f"{O}/mlcil-run16h-{b}/results_run16h_{b}.json") for b in BK}
B = {b: ld(f"{O}/mlcil-run16b-{b}/results_run16b_{b}.json") for b in BK}; BC = ld(f"{root}/results/run16b_count.json") or {}
RN = {"first": "nhánh thứ nhất", "S": "S (cộng)", "R1-g1": "R1-g1", "R1-g2": "R1-g2", "R1-g3": "R1-g3", "R1-g4": "R1-g4", "R2-g1": "R2-g1", "R2-g2": "R2-g2", "oracle": "oracle (chẩn đoán)"}
L = ["# KẾT QUẢ RUN 16: ghép theo từng ảnh và kiểm giả thiết của Mệnh đề 2", "", "mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần. Mọi lựa chọn trên phần giữ lại. Mã: `kaggle/run16/`. Đầu ra: `kaggle/run16/out/`, `results/run16a_gate.json`, `results/run16b_count.json`.", "",
     "## Dự đoán", "", "| Dự đoán | Kết quả |", "|---|---|"]
if A and A.get("predictions"):
    P = A["predictions"]; br = A["best_common_rule"]["rule"]
    L += [f"| G1: oracle − nhánh thứ nhất ≥ −1,0 ở nhóm 1 lớp, ít nhất 8/10 thiết lập | {ok(P['G1']['pass'])} ({P['G1']['count']}/10) |",
          f"| G2: quy tắc tốt nhất chung ({br}) − S ≥ +1,0 ở nhóm 1 lớp, ít nhất 7/10 | {ok(P['G2']['pass'])} ({P['G2']['count']}/10) |",
          f"| G3: quy tắc tốt nhất chung − S ≥ −0,10 ở nhóm all, cả 10/10 | {ok(P['G3']['pass'])} ({P['G3']['count']}/10) |",
          f"| G4: quy tắc tốt nhất chung ≥ nhánh thứ nhất ở cả bốn nhóm số lớp, ít nhất 5/10 | {ok(P['G4']['pass'])} ({P['G4']['count']}/10) |"]
else: L += [f"| G1–G4 | {PEND} |"]
pb = lambda b, k, fn: fn(B[b]["predictions"][k]) if B[b] else PEND
for k, lab_, fn in (("P1", "P1: trung vị cosine (theo S) ≥ 0,70", lambda p: f"{ok(p['pass'])} ({f(p['median_cos'])})"), ("P2", "P2: Spearman(π_c, cosine) > 0", lambda p: f"{ok(p['pass'])} (ρ = {f(p['rho'])})"),
                    ("P3", "P3: mAP all, w^obj − w trong [−1,0; +2,0]", lambda p: f"{ok(p['pass'])} ({fs(p['diff_all'])})"), ("P4", "P4: nhóm small, w^obj − w ≥ +1,0", lambda p: f"{ok(p['pass'])} ({fs(p['diff_small'])})")):
    L.append(f"| {lab_} | " + "; ".join(f"{NM[b]}: {pb(b, k, fn)}" for b in BK) + " |")
if A and A.get("predictions") and not A["predictions"]["G1"]["pass"]: L += ["", "**G1 sai: ở nhóm 1 lớp, ngay cả oracle (biết số lớp thật) cũng không đưa được bản ghép về gần nhánh thứ nhất ở ít nhất 8/10 thiết lập; theo prompt, khi đó không quy tắc ghép theo ảnh nào cứu được nhóm 1 lớp.**"]
L += ["", "## Phần A: ghép theo từng ảnh", ""]
if not A or not A.get("settings"): L += [PEND, ""]
else:
    if A.get("best_common_rule"):
        mh = A["best_common_rule"]["mean_hold_mAP"]; L += [f"Quy tắc tốt nhất chung (trung bình mAP phần giữ lại cao nhất trên 10 thiết lập): **{A['best_common_rule']['rule']}**. Trung bình mAP phần giữ lại: " + "; ".join(f"{k} {f(v)}" for k, v in sorted(mh.items(), key=lambda x: -x[1])) + ". Chỉ quy tắc này là kết quả; các quy tắc khác là bảng phụ.", ""]
    for key, s in A["settings"].items():
        lv, bk, fb = key.split("|"); T = s["testc"]; br = A.get("best_common_rule", {}).get("rule")
        L += [f"### {lv}, {NM[bk]}, nhánh thứ nhất {fb} (phần giữ lại {s['n_hold']} ảnh)", "", "test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |", "|---|---|---|---|---|---|---|"]
        for m in T: L.append(f"| {RN.get(m, m)}{' **(tốt nhất chung)**' if m == br else ''} | " + " | ".join(f(T[m][g]) for g in GC + ["all"]) + f" | {f(s['hold_mAP'][m]) if m in s['hold_mAP'] else '–'} |")
        L += ["", "| Hiệu [KTC] | nhóm 1 lớp | all |", "|---|---|---|"]
        for p, c in s["ci"].items(): a_, b_ = p.split(" - "); L.append(f"| {RN.get(a_, a_)} − {RN.get(b_, b_)} | {fs(T[a_]['1'] - T[b_]['1'])} {fc(c['1'])} | {fs(T[a_]['all'] - T[b_]['all'])} {fc(c['all'])} |")
        L += ["", "Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):", ""]
        for m, p in s["params"].items():
            e = p.get("at_edge"); ed = [k for k, v in (e.items() if isinstance(e, dict) else [("alpha", e)]) if v]
            L.append(f"- {RN.get(m, m)}: " + ", ".join(f"{k} = {v:g}" if isinstance(v, (int, float)) and v is not None else f"{k} = {v}" for k, v in p.items() if k != "at_edge") + (f" (ở biên: {', '.join(ed)})" if ed else ""))
        L.append("")
    if any(H.values()):
        L += ["Kiểm tra bản dựng lại điểm phần giữ lại và test-C (so với Run 9/10):", ""]
        for b in BK:
            if not H[b]: L.append(f"- {NM[b]}: {PEND}"); continue
            c = H[b]["checks"]
            L.append(f"- {NM[b]}: mAP phần giữ lại − Run 10: 9k {', '.join(f'{k} {v:.1e}' for k, v in c['9k_hold_mAP_minus_run10'].items())}; 18k {', '.join(f'{k} {v:.1e}' for k, v in c['18k_hold_mAP_minus_run10'].items())}. "
                     f"Điểm test-C − Run 10 (lệch tối đa): 9k {', '.join(f'{k} {v:.1e}' for k, v in c['9k_testc_maxabs_minus_run10'].items())}; 18k {', '.join(f'{k} {v:.1e}' for k, v in c['18k_testc_maxabs_minus_run10'].items())}; mAP all test-C − Run 10: 9k {', '.join(f'{k} {v:.1e}' for k, v in c['9k_testc_all_mAP_minus_run10'].items())}, 18k {', '.join(f'{k} {v:.1e}' for k, v in c['18k_testc_all_mAP_minus_run10'].items())}. "
                     f"72k: L chỉ khớp, mAP phần giữ lại − Run 9 {c['72k']['L_fit_hold_mAP_minus_run9']:.1e}; L khớp lại test-C lệch tối đa {c['72k']['L_refit_testc_maxabs_minus_run9']:.1e} (mAP all {c['72k']['L_refit_testc_all_minus_run9']:.1e}); LP-G test-C lệch tối đa {c['72k']['LP-G_testc_maxabs_minus_run9']:.1e}.")
        L.append("")
L += ["## Phần B: kiểm giả thiết của Mệnh đề 2 (COCO 9k, không gian RP 8192, seed 0)", ""]
for b in BK:
    J = B[b]
    if not J: L += [f"### {NM[b]}", "", PEND, ""]; continue
    P = J["prop2"]; T = J["testc"]; q = lambda v: " / ".join(f(x) for x in v)
    L += [f"### {NM[b]}", "", f"Ảnh khớp {J['n']['fit']}, giữ lại {J['n']['hold']}; eps của Run 10 = {J['run10_eps_k'][0]:g}, k = {J['run10_eps_k'][1]}; {P['n_classes']} lớp.", "",
          f"1. Kiểm tra số: w_c = π_c·w_c^obj + (1−π_c)·w_c^ctx, sai số tương đối lớn nhất {P['decomposition_max_rel_err']:.1e}.",
          f"2. Cosine theo S giữa w_c và w_c^obj: tứ phân vị (25 / 50 / 75 %) {q(P['cos_S_quartiles'])}. 5 lớp thấp nhất: " + "; ".join(f"{x['class']} {f(x['cos'])} (π {x['pi']:.3f})" for x in P["cos_S_lowest5"]) + ".",
          f"3. Tỉ số ‖(1−π_c)·w_c^ctx‖_S / ‖π_c·w_c^obj‖_S: tứ phân vị {q(P['norm_ratio_quartiles'])}. π_c: tứ phân vị {' / '.join(f'{x:.3f}' for x in P['pi_quartiles'])}.",
          f"4. Spearman(π_c, cosine) = {f(P['spearman_pi_cos']['rho'])} (p = {P['spearman_pi_cos']['p']:.1e}).",
          f"5. test-C, w (Run 10) so với w^obj (eps chọn lại trên phần giữ lại: {J['selected_obj']['eps']:g}{', ở biên' if J['selected_obj']['eps_at_grid_edge'] else ''}; quy tắc max, k = 1):", "",
          "| | small | medium | large | not_largest | all |", "|---|---|---|---|---|---|"]
    for m in ("w", "w_obj"): L.append(f"| {m.replace('w_obj', 'w^obj')} | " + " | ".join(f(T[m][g]) for g in G5) + " |")
    L.append("| w^obj − w [KTC] | " + " | ".join(f"{fs(T['w_obj'][g] - T['w'][g])} {fc(J['ci']['w_obj - w'][g])}" for g in G5) + " |")
    if b in BC:
        c = BC[b]; L += ["", "| | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
        for m in ("w", "w_obj"): L.append(f"| {m.replace('w_obj', 'w^obj')} | " + " | ".join(f(c["mAP"][m][g]) for g in GC) + " |")
        L.append("| w^obj − w [KTC] | " + " | ".join(f"{fs(c['diff'][g])} {fc(c['ci'][g])}" for g in GC) + " |")
    ck = J["checks"]; L += ["", f"Kiểm tra: w dựng lại − Run 10: mAP phần giữ lại {ck['w_hold_mAP_minus_run10']:.1e}, điểm test-C lệch tối đa {ck['w_testc_maxabs_minus_run10']:.1e}. Tỉ lệ cặp (ảnh, lớp có nhãn) không có tâm patch nào trong hộp (2.000 ảnh đầu): {100 * ck['labelled_class_without_onobject_patch_share_first2000']:.1f} %. Thời gian: thống kê {J['timings']['stats_s']:.0f} s; lượt test-C {J['pass_testc']['seconds']:.0f} s.", ""]
L.append(open(f"{root}/kaggle/run16/r16_deviations.md").read())
open(f"{root}/results/KET_QUA_RUN_16.md", "w").write("\n".join(L) + "\n"); print("written")
