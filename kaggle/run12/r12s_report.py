"""RUN 12 add-on report (CPU, no backbone): S = z(G) + alpha z(L[RP 8192]) with the incremental closed-form heads, from the mlcil-run12s-* outputs.
Groups by number of classes present (1 / 2 / 3-4 / 5+) with the conventions of kaggle/analysis/r10_count.py; S joint = RUN 10 S (run10s_18k_*_testc_S.npz).
Writes the section between the markers in results/KET_QUA_RUN_12.md. usage: python r12s_report.py <repo root>"""
import sys, os, json, glob, numpy as np, torch
root = sys.argv[1]; O = f"{root}/kaggle/run12/out"; MD = f"{root}/results/KET_QUA_RUN_12.md"
sys.argv = [sys.argv[0], root, "/dev/null"]; exec(open(f"{root}/kaggle/analysis/r10_count.py").read().split("OLD = ")[0])
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "−") + f(abs(x)); ok = lambda p: "ĐÚNG" if p else "SAI"; fe = lambda x: f"{x:.1e}"
NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; PROT_ = ["B40-C10", "B0-C10"]; VAR = ["dedup", "naive"]; GC = ["1", "2", "3-4", "5+"]; G5 = ["area_small", "area_medium", "area_large", "not_largest", "all"]
CNT = json.load(open(f"{root}/results/run10_count_s.json"))["levels"]; one = torch.ones(N, dtype=torch.float64)
cnt = lambda s: {g: float(torch.nanmean(ap(one, prep(s), g))) * 100 for g in GC}
L = ["<!-- r12s:start -->", "", "## Bổ sung: S = z(G tăng dần) + α·z(L[RP 8192] tăng dần)", "",
     "G và L[RP 8192] tăng dần của Run 12 (sau task cuối, mức 18k, hai giao thức; dedup = bỏ đếm lặp, naive = có đếm lặp) được học lại đúng như Run 12 từ feature và patch đã lưu "
     "của Run 10 (không chạy backbone để học), chấm phần giữ lại của mức 18k; test-C chấm bằng một lượt backbone chỉ để kiểm tra với điểm đã lưu của Run 12. "
     "S = z(G) + α·z(L), thống kê z (trung bình, độ lệch chuẩn theo lớp) trên phần giữ lại như Run 8 / Run 10 S; (a) α chọn trên phần giữ lại (lưới 0–20 như Run 10 S); "
     "(b) α cố định = 5 (α của S học gộp Run 10, cả hai backbone). S trên test-C tính từ điểm đã lưu của Run 12. S học gộp = S của Run 10 (87,09 / 84,72). mAP (%) trên test-C.", "",
     "Notebook: `kaggle/run12/r12s.py`, `r12s_worker.py`, `make_r12s.py`. Đầu ra: `kaggle/run12/out/mlcil-run12s-{dino,dinov3b}/` (điểm phần giữ lại và test-C của G, L; trọng số sau task cuối; thống kê z; α; điểm S). Báo cáo: `kaggle/run12/r12s_report.py`.", ""]
R, PR = {}, {}
for bk in NM:
    jf = glob.glob(f"{O}/mlcil-run12s-{bk}/results_run12s_{bk}.json")
    if not jf: continue
    J = json.load(open(jf[0])); R[bk] = J
    if "S" not in J: continue
    Z = np.load(glob.glob(f"{O}/mlcil-run12s-{bk}/run12s_18k_{bk}_S.npz")[0]); assert (Z["testc_ids"] == TC).all()
    J10 = json.load(open(glob.glob(f"{root}/kaggle/run10/out/mlcil-run10s-{bk}*/results_run10_s_{bk}.json")[0]))["S"]["18k"]; SJ = J10["testc"]["S"]; assert J10["selected"]["S_alpha"] == 5.0
    zj = np.load(glob.glob(f"{root}/kaggle/run10/out/mlcil-run10s-{bk}*/run10s_18k_{bk}_testc_S.npz")[0]); cj = cnt(zj["S"]); cref = CNT[f"{bk}|18k"]["mAP"]["S"]
    J["_cnt"] = {"S joint": cj, "S joint check vs run10_count_s": max(abs(cj[g] - cref[g]) for g in GC)}
    for p in PROT_:
        for v in VAR:
            for ver in ("a", "b"): J["_cnt"][f"S{ver} {p} {v}"] = cnt(Z[f"S{ver}_run12 {p} {v}"].astype(np.float64))
    J["_SJ"] = SJ; PR[bk] = {p: J["S"][f"{p} dedup"]["testc"]["Sa run12"]["all"] - SJ["all"] for p in PROT_}
L += ["### Dự đoán", "", "| Dự đoán | " + " | ".join(NM.values()) + " |", "|---|---|---|"]
L.append("| \\|S dedup − S học gộp\\| ≤ 0,05 (nhóm all; S dedup bản (a)), cả hai giao thức | " + " | ".join(
    (f"{ok(all(abs(d) <= 0.05 for d in PR[b].values()))} (" + "; ".join(f"{p} {d:+.1e}" for p, d in PR[b].items()) + ")") if b in PR else "(chưa có)" for b in NM) + " |")
for bk in NM:
    L += ["", f"### {NM[bk]}", ""]
    if bk not in R: L += ["(đang chạy)"]; continue
    J = R[bk]
    CK = J["checks"]["testc_vs_run12"]
    L += ["Kiểm tra bắt buộc (điểm test-C tính lại − điểm đã lưu của Run 12; ngưỡng: lệch điểm tối đa 1e-3, lệch mAP all tối đa 0,01):", "", "| Đầu | lệch điểm tối đa | lệch mAP all | Đạt |", "|---|---|---|---|"]
    for k, x in CK.items(): L.append(f"| {k} | {fe(x['maxabs_score'])} | {x['mAP_all_diff']:+.1e} | {'có' if x['pass'] else 'KHÔNG'} |")
    hj = J["checks"]["hold_mAP_dedup_minus_run10_joint"]
    L += ["", f"cos nhỏ nhất giữa CLS test-C chạy lại và CLS đã lưu: {J['checks']['testc_cls_vs_stored_cos_min']:.7f}. mAP phần giữ lại của bản dedup − bản gộp Run 10: "
          + "; ".join(f"{p}: G {hj[p]['G']:+.1e}, L {hj[p]['L']:+.1e}" for p in PROT_) + f". Trạng thái: {J['status']}.", ""]
    if "S" not in J: L += ["Kiểm tra không đạt: dừng, không ghép S."]; continue
    SJ = J["_SJ"]; C_ = J["_cnt"]
    L += [f"S học gộp (Run 10, α = 5): {f(SJ['all'])}.", "", "Nhóm all (hiệu so với S học gộp; α):", "",
          "| Giao thức | Bản | (a) α chọn trên phần giữ lại | α (a) | (b) α = 5 |", "|---|---|---|---|---|"]
    for p in PROT_:
        for v in VAR:
            s = J["S"][f"{p} {v}"]; a, b = s["testc"]["Sa run12"]["all"], s["testc"]["Sb run12"]["all"]
            L.append(f"| {p} | {v} | {f(a)} ({fs(a - SJ['all'])}) | {s['alpha_selected']:g} ({'đổi' if s['alpha_changed_vs_joint'] else 'không đổi'} so với 5{'; ở biên lưới' if s['alpha_at_grid_edge'] else ''}) | {f(b)} ({fs(b - SJ['all'])}) |")
    big = [(k, s) for k, s in J["S"].items() if max(abs(s["Sa_here_minus_run12_all"]), abs(s["Sb_here_minus_run12_all"])) > 0.01]
    L += ["", "S tính từ điểm test-C của lượt này − S tính từ điểm đã lưu của Run 12 (nhóm all): " + "; ".join(f"{k}: (a) {s['Sa_here_minus_run12_all']:+.1e}, (b) {s['Sb_here_minus_run12_all']:+.1e}" for k, s in J["S"].items()) + "."]
    if big:
        L += ["", "Lệch quá 0,01 mAP, báo cả hai:", "", "| Giao thức, bản | (a) Run 12 | (a) lượt này | (b) Run 12 | (b) lượt này |", "|---|---|---|---|---|"]
        for k, s in big: L.append(f"| {k} | {f(s['testc']['Sa run12']['all'])} | {f(s['testc']['Sa here']['all'])} | {f(s['testc']['Sb run12']['all'])} | {f(s['testc']['Sb here']['all'])} |")
    L += ["", "Năm nhóm diện tích (small / medium / large / not_largest / all):", "", "| S | mAP |", "|---|---|", "| S học gộp (Run 10) | " + " / ".join(f(SJ[g]) for g in G5) + " |"]
    for p in PROT_:
        for v in VAR:
            for ver in ("a", "b"): L.append(f"| S{ver} {p} {v} | " + " / ".join(f(J["S"][f"{p} {v}"]["testc"][f"S{ver} run12"][g]) for g in G5) + " |")
    L += ["", "Theo số lớp (1 / 2 / 3–4 / 5+), S tăng dần bản dedup:", "", "| S | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|", "| S học gộp (Run 10) | " + " | ".join(f(C_["S joint"][g]) for g in GC) + " |"]
    for p in PROT_:
        for ver in ("a", "b"): x = C_[f"S{ver} {p} dedup"]; L.append(f"| S{ver} {p} dedup | " + " | ".join(f"{f(x[g])} ({fs(x[g] - C_['S joint'][g])})" for g in GC) + " |")
    L += ["", f"(Số trong ngoặc: hiệu so với S học gộp. S học gộp theo số lớp tính lại ở đây, lệch so với `results/run10_count_s.json` tối đa {fe(C_['S joint check vs run10_count_s'])}.)", "",
          "Đường mAP phần giữ lại theo α (bản (a)):", "", "| Giao thức, bản | " + " | ".join(f"{float(x):g}" for x in J["S"][f"{PROT_[0]} dedup"]["hold_curve"]) + " |", "|---|" + "---|" * len(J["S"][f"{PROT_[0]} dedup"]["hold_curve"])]
    for k, s in J["S"].items(): L.append(f"| {k} | " + " | ".join(f(x) for x in s["hold_curve"].values()) + " |")
    L += ["", f"Thời gian (giây, T4×2): G {J.get('seconds_G', 0):.0f}; L (thống kê, hai giao thức song song) {J.get('seconds_L', 0):.0f}; L chấm phần giữ lại {J.get('seconds_L_holdout', 0):.0f}; "
          f"lượt backbone test-C {J.get('testc_pass', {}).get('seconds', 0):.0f}; tổng {J.get('seconds_run12s', 0):.0f}. Ảnh: học {J['n']['fit']}, giữ lại {J['n']['hold']}, test-C {J['n']['testc']}."]
L += ["", open(f"{root}/kaggle/run12/r12s_deviations.md").read().strip(), "", "<!-- r12s:end -->"]
s = open(MD).read(); a, b = "<!-- r12s:start -->", "<!-- r12s:end -->"
s = (s[:s.index(a)] + "\n".join(L) + s[s.index(b) + len(b):]) if a in s else s.rstrip("\n") + "\n\n" + "\n".join(L) + "\n"
open(MD, "w").write(s); print("written", {b: PR.get(b) for b in NM})
