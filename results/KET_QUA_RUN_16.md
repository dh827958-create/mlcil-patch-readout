# KẾT QUẢ RUN 16: ghép theo từng ảnh và kiểm giả thiết của Mệnh đề 2

mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần. Mọi lựa chọn trên phần giữ lại. Mã: `kaggle/run16/`. Đầu ra: `kaggle/run16/out/`, `results/run16a_gate.json`, `results/run16b_count.json`.

## Dự đoán

| Dự đoán | Kết quả |
|---|---|
| G1–G4 | (đang chạy) |
| P1: trung vị cosine (theo S) ≥ 0,70 | DINOv2-B: SAI (0,59); DINOv3-B: SAI (0,59) |
| P2: Spearman(π_c, cosine) > 0 | DINOv2-B: ĐÚNG (ρ = 0,94); DINOv3-B: ĐÚNG (ρ = 0,94) |
| P3: mAP all, w^obj − w trong [−1,0; +2,0] | DINOv2-B: ĐÚNG (+1,25); DINOv3-B: ĐÚNG (+0,82) |
| P4: nhóm small, w^obj − w ≥ +1,0 | DINOv2-B: SAI (-3,69); DINOv3-B: SAI (-6,43) |

## Phần A: ghép theo từng ảnh

(đang chạy)

## Phần B: kiểm giả thiết của Mệnh đề 2 (COCO 9k, không gian RP 8192, seed 0)

### DINOv2-B

Ảnh khớp 7167, giữ lại 1793; eps của Run 10 = 0.1, k = 1; 80 lớp.

1. Kiểm tra số: w_c = π_c·w_c^obj + (1−π_c)·w_c^ctx, sai số tương đối lớn nhất 1.3e-13.
2. Cosine theo S giữa w_c và w_c^obj: tứ phân vị (25 / 50 / 75 %) 0,45 / 0,59 / 0,72. 5 lớp thấp nhất: sports ball 0,15 (π 0.006); baseball glove 0,20 (π 0.012); frisbee 0,23 (π 0.019); mouse 0,28 (π 0.021); traffic light 0,33 (π 0.027).
3. Tỉ số ‖(1−π_c)·w_c^ctx‖_S / ‖π_c·w_c^obj‖_S: tứ phân vị 1,39 / 2,04 / 4,46. π_c: tứ phân vị 0.054 / 0.125 / 0.232.
4. Spearman(π_c, cosine) = 0,94 (p = 1.9e-38).
5. test-C, w (Run 10) so với w^obj (eps chọn lại trên phần giữ lại: 0.001; quy tắc max, k = 1):

| | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| w | 42,56 | 77,68 | 83,15 | 78,63 | 85,78 |
| w^obj | 38,87 | 81,29 | 92,88 | 79,93 | 87,03 |
| w^obj − w [KTC] | -3,69 [-4,92; -2,59] | +3,61 [+2,81; +4,35] | +9,73 [+8,39; +10,67] | +1,29 [+0,80; +1,83] | +1,25 [+0,90; +1,62] |

| | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| w | 68,69 | 72,71 | 76,64 | 66,30 |
| w^obj | 82,71 | 80,38 | 79,93 | 69,74 |
| w^obj − w [KTC] | +14,03 [+8,55; +15,45] | +7,67 [+6,14; +9,32] | +3,29 [+2,65; +3,95] | +3,43 [+2,06; +4,80] |

Kiểm tra: w dựng lại − Run 10: mAP phần giữ lại 0.0e+00, điểm test-C lệch tối đa 4.9e-04. Tỉ lệ cặp (ảnh, lớp có nhãn) không có tâm patch nào trong hộp (2.000 ảnh đầu): 2.4 %. Thời gian: thống kê 4531 s; lượt test-C 303 s.

### DINOv3-B

Ảnh khớp 7182, giữ lại 1783; eps của Run 10 = 0.1, k = 1; 80 lớp.

1. Kiểm tra số: w_c = π_c·w_c^obj + (1−π_c)·w_c^ctx, sai số tương đối lớn nhất 1.8e-13.
2. Cosine theo S giữa w_c và w_c^obj: tứ phân vị (25 / 50 / 75 %) 0,44 / 0,59 / 0,72. 5 lớp thấp nhất: sports ball 0,16 (π 0.007); frisbee 0,24 (π 0.022); baseball glove 0,24 (π 0.009); remote 0,33 (π 0.037); traffic light 0,34 (π 0.025).
3. Tỉ số ‖(1−π_c)·w_c^ctx‖_S / ‖π_c·w_c^obj‖_S: tứ phân vị 1,43 / 2,15 / 4,76. π_c: tứ phân vị 0.055 / 0.119 / 0.227.
4. Spearman(π_c, cosine) = 0,94 (p = 4.4e-38).
5. test-C, w (Run 10) so với w^obj (eps chọn lại trên phần giữ lại: 0.01; quy tắc max, k = 1):

| | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| w | 37,90 | 73,44 | 80,32 | 74,78 | 83,11 |
| w^obj | 31,47 | 78,12 | 92,16 | 75,51 | 83,94 |
| w^obj − w [KTC] | -6,43 [-7,53; -5,41] | +4,69 [+3,94; +5,41] | +11,84 [+10,28; +12,76] | +0,73 [+0,19; +1,17] | +0,82 [+0,43; +1,18] |

| | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| w | 68,49 | 69,43 | 72,19 | 63,36 |
| w^obj | 78,26 | 77,63 | 75,94 | 65,46 |
| w^obj − w [KTC] | +9,77 [+6,26; +12,40] | +8,19 [+6,98; +9,50] | +3,75 [+2,97; +4,42] | +2,10 [+0,55; +3,40] |

Kiểm tra: w dựng lại − Run 10: mAP phần giữ lại 0.0e+00, điểm test-C lệch tối đa 4.7e-04. Tỉ lệ cặp (ảnh, lớp có nhãn) không có tâm patch nào trong hộp (2.000 ảnh đầu): 3.0 %. Thời gian: thống kê 3456 s; lượt test-C 512 s.

## Sai lệch so với prompt

1. **Phần A không chạy được chỉ trên CPU** vì Run 9/10 không lưu điểm phần giữ lại. Theo quyết định của người dùng, điểm phần giữ lại và test-C của mọi nhánh được dựng lại trên GPU (`r16h.py`, mỗi backbone một notebook): L[RP 8192] từ patch / thống kê đã lưu với đúng eps, k của Run 9/10; LP-G huấn luyện lại đúng cấu hình và seed; AP chấm lại từ checkpoint tốt nhất đã lưu của Run 10; một lượt backbone qua phần giữ lại 72k + test-C. Điểm của bản dựng lại được dùng nhất quán cho mọi phép tính của Run 16 (mục kiểm tra cho thấy khớp Run 9/10). Toàn bộ điểm lưu trong `kaggle/run16/out/mlcil-run16h-*/run16_<mức>_<backbone>_scores.npz`.
2. **Mức 72k:** theo giao thức Run 9 (có khớp lại), điểm phần giữ lại là của mô hình chỉ khớp (L, LP-G), điểm test-C của mô hình khớp lại; chuẩn hoá z dùng điểm phần giữ lại.
3. **Lưới phụ không ghi trong prompt (phần A):** τ ∈ {0; 0,5; 1; 1,5; 2; 2,5; 3; 4}; ngưỡng của g1, g2 ∈ {0, …, 5} (số lớp); ngưỡng của g3, g4 là các phân vị 10–90 % của tín hiệu trên phần giữ lại; g0 ∈ {1, 2, 3, 4, 5, 6, 8}. Hướng "ít vật": g1, g2, g4 ≤ ngưỡng; g3 ≥ ngưỡng. α của S chọn trên lưới α của các run trước (0–20) để S trùng các bản cộng đã báo; α của quy tắc dùng lưới của prompt. Oracle chọn α_lo, α_hi trên phần giữ lại với số lớp thật của ảnh giữ lại.
4. **Phần B, patch "trên vật":** chỉ dùng hộp không crowd (như nhãn mức ảnh); một lớp có nhãn nhưng hộp quá nhỏ có thể không chứa tâm patch nào (tỉ lệ ghi ở mục kiểm tra). Tích trong S dùng ma trận đã chính quy hoá S + eps·tr/d·I (đúng ma trận nghịch đảo trong đầu L). Mục 5: w là đầu L của Run 10 (eps, k của Run 10); w^obj chọn eps trên phần giữ lại với k = 1 (quy tắc max).
5. **Phần B, bảng theo số lớp:** tính trên CPU từ điểm test-C đã lưu (quy ước của phân tích theo số lớp ở Run 10).

