"""Writes results/KET_QUA_RUN_17.md from kaggle/run17/out (training notebooks, combination notebooks). usage: python r17_report.py <repo root> [TẠM]"""
import json, os, sys, glob
root = sys.argv[1]; TMP = len(sys.argv) > 2; O = f"{root}/kaggle/run17/out"
f = lambda x: f"{x:.2f}".replace(".", ","); fs = lambda x: ("+" if x >= 0 else "") + f(x); fc = lambda c: f"[{fs(c[0])}; {fs(c[1])}]"; ok = lambda p: "ĐÚNG" if p else "SAI"
NM = {"dino": "DINOv2-B", "dinov3b": "DINOv3-B"}; BK = list(NM); G5 = ["area_small", "area_medium", "area_large", "not_largest", "all"]; GC = ["1", "2", "3-4", "5+"]
ld = lambda p: json.load(open(p)) if p and os.path.exists(p) else None
def comb(bk):
    c = sorted(glob.glob(f"{O}/mlcil-run17c-{bk}-*/run17_combine_{bk}.json")); fin = [x for x in c if "-tmp/" not in x]; return ld((fin or c)[-1] if c else None), bool(fin)
TR = {}
for bk in BK:
    for d in sorted(glob.glob(f"{O}/mlcil-run17-{bk}-lr*")):
        for jf in glob.glob(f"{d}/results_run17_*.json"): J = json.load(open(jf)); TR.setdefault((bk, J["lr"]), []).append((os.path.basename(d), J))
REF = {"9k": {"dino": 2.84, "dinov3b": 2.40}, "18k": {"dino": 1.89, "dinov3b": 1.37}}
L = [f"# KẾT QUẢ RUN 17: attentive probe trên COCO 72k (huấn luyện trực tuyến, không lưu token){' — BẢN TẠM' if TMP else ''}", ""]
if TMP: L += ["**TẠM:** cấu hình AP đang dùng (lr, epoch) chọn trên lưới hiện có; lr 1e-3 đang chạy cho cả hai backbone. Khi xong sẽ chọn lại trên cả ba lr và báo bảng chính thức.", ""]
L += ["Danh sách của full run: 57.665 ảnh khớp, 14.416 ảnh giữ lại, test-C 10.000 ảnh; AP không khớp lại. mAP (%); KTC: bootstrap ghép cặp có trọng số, 1.000 lần. Mã: `kaggle/run17/`. Đầu ra: `kaggle/run17/out/`.", "",
      "## Dự đoán (nhóm all trừ khi ghi khác)", "", "| Dự đoán | " + " | ".join(NM.values()) + " |", "|---|---|---|"]
CB = {b: comb(b) for b in BK}
def pr(b, k, fn): J = CB[b][0]; return fn(J["predictions"][k]) if J else "(đang chạy)"
L.append("| H1: AP − LP-G ≥ +3,0 | " + " | ".join(pr(b, "H1", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])})") for b in BK) + " |")
L.append("| H2: ghép chính − AP ≥ +0,5 và cận dưới KTC > 0 | " + " | ".join(pr(b, "H2", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])}; cận dưới {fs(p['ci_low'])})") for b in BK) + " |")
L.append("| H3: L chỉ khớp − AP trong [−3,0; −1,0] | " + " | ".join(pr(b, "H3", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])})") for b in BK) + " |")
L.append("| H4: ghép chính − S[LP] ≥ +0,5 | " + " | ".join(pr(b, "H4", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])})") for b in BK) + " |")
L.append("| H5: nhóm 5+, ghép chính − AP ≥ +1,0 | " + " | ".join(pr(b, "H5", lambda p: f"{ok(p['pass'])} ({fs(p['diff'])})") for b in BK) + " |")
L.append("| Chỉ báo số: ghép chính − AP ở 9k / 18k / 72k | " + " | ".join(f"{f(REF['9k'][b])} / {f(REF['18k'][b])} / " + (fs(CB[b][0]["predictions"]["H2"]["diff"]) if CB[b][0] else "–") for b in BK) + " |")
MN = "main: z(AP)+a z(L fit-only)"; ORDER = ["LP-G", "L fit-only", "L refit", "AP", "S[LP]", MN, "aux: z(AP)+a z(L refit)"]
LBL = {MN: "ghép chính: z(AP) + α·z(L chỉ khớp)", "aux: z(AP)+a z(L refit)": "ghép phụ: z(AP) + α·z(L khớp lại)", "L fit-only": "L chỉ khớp", "L refit": "L khớp lại"}
for b in BK:
    J, fin = CB[b]; L += ["", f"## {NM[b]}" + ("" if (fin or not J) else " (TẠM)"), ""]
    if not J: L += ["(đang chạy)"]; continue
    S = J["selected"]; T = J["testc"]
    L += [f"AP chọn trên phần giữ lại: lr {float(S['lr']):g}, epoch {S['epoch']} (mAP holdout {f(S['hold_mAP'])}); lưới lr của Run 17: {{{', '.join(f'{float(x):g}' for x in S['lr_grid'])}}}. "
          f"**Ở biên:** lr {'có' if S['lr_at_grid_edge'] else 'không'}, epoch {'có' if S['epoch_at_edge'] else 'không'}. α ghép chính {S['alpha_main']:g}{' (ở biên lưới)' if S['alpha_main_at_edge'] else ''}; α S[LP] {S['alpha_S[LP]']:g}.", "",
          "Đường mAP phần giữ lại theo epoch:", "", "| lr | " + " | ".join(str(e) for e in range(1, 7)) + " |", "|---|" + "---|" * 6]
    for lr, cv in S["curves"].items(): L.append(f"| {float(lr):g} | " + " | ".join(f(cv[str(e)] if str(e) in cv else cv.get(e, float('nan'))) for e in range(1, 7)) + " |")
    L += ["", "test-C, small / medium / large / not_largest / all:", "", "| Phương pháp | mAP |", "|---|---|"]
    for m in ORDER: L.append(f"| {LBL.get(m, m)} | " + " / ".join(f(T[m][g]) for g in G5) + " |")
    L += ["", "Theo số lớp (1 / 2 / 3–4 / 5+):", "", "| Phương pháp | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|"]
    for m in ORDER: L.append(f"| {LBL.get(m, m)} | " + " | ".join(f(T[m][g]) for g in GC) + " |")
    L += ["", "KTC:", "", "| Hiệu | all | 1 | 2 | 3–4 | 5+ |", "|---|---|---|---|---|---|"]
    for p, c in J["ci"].items():
        a_, b_ = p.split(" - "); L.append(f"| {LBL.get(a_, a_)} − {LBL.get(b_, b_)} | " + " | ".join(f"{fs(T[a_][g] - T[b_][g])} {fc(c[g])}" for g in ["all"] + GC) + " |")
    L += ["", "Thời gian (giây, T4×2) và bộ nhớ:", "", "| Notebook | lr | Epoch | Huấn luyện (backbone GPU0 / GPU1; probe) | Chấm phần giữ lại | mAP holdout |", "|---|---|---|---|---|---|"]
    for (bk, lr), runs in sorted(TR.items()):
        if bk != b: continue
        for nm, R in runs:
            for e, v in R.get("epochs", {}).items(): L.append(f"| {nm} | {lr:g} | {e} | {v['train_s']:.0f} ({v['backbone_s_per_gpu'][0]:.0f} / {v['backbone_s_per_gpu'][1]:.0f}; {v['probe_s']:.0f}) | {v['holdout_eval_s']:.0f} | {f(v['hold_mAP'])} |")
    for (bk, lr), runs in sorted(TR.items()):
        if bk != b: continue
        for nm, R in runs: L.append(f"- {nm}: trạng thái {R['status']}; tổng {R['seconds_run17'] / 3600:.2f} giờ; lượt test-C {R.get('testc_pass_s') or 0:.0f} s; GPU tối đa {', '.join(f'{x:.1f}' for x in R['gpu_max_alloc_GB'])} GB; RAM tối đa {R['cpu_max_rss_GB']:.1f} GB" + (f"; ghi chú: {'; '.join(R['notes'])}" if R.get("notes") else "") + (f"; lỗi: {', '.join(R['failed'])}" if R.get("failed") else ""))
    L += ["", f"Kiểm tra (so với Run 9, test-C all): LP-G {f(T['LP-G']['all'])}, L khớp lại {f(T['L refit']['all'])}, S[LP] {f(T['S[LP]']['all'])} (Run 9: xem mục kiểm tra Run 16, lệch mAP all ≤ 2e-4)."]
L.append(open(f"{root}/kaggle/run17/r17_deviations.md").read())
open(f"{root}/results/KET_QUA_RUN_17.md", "w").write("\n".join(L) + "\n"); print("written")
