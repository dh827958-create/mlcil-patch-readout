# KẾT QUẢ: ĐIỂM YẾU Ở ẢNH MỘT LỚP (mức 18k)

Mức 18k của Run 10, hai backbone; test-C (10.000 ảnh). mAP (%). Giao thức không khớp lại (như Run 10). Khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần.

Mã: `kaggle/analysis/gap1.py` (phần 1), `kaggle/run10/r10g.py`, `r10g_worker.py` (phần 2). Đầu ra: `results/gap1_part1.json`, `kaggle/run10/out/mlcil-gap1-{dino,dinov3b}-x/`.

## Dự đoán

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| H1: nhóm 1 lớp, L-single − L-all ≥ +2,0 | SAI (-1,85) | SAI (-1,61) |
| H2: cos(w_all, w_multi) > cos(w_all, w_single) ở ≥ 70 % số lớp | ĐÚNG (81,82 % số lớp) | ĐÚNG (80,00 % số lớp) |
| H3: L-2proto − L-all ≥ +1,0 (nhóm 1 lớp) và ≥ −0,3 (all) | SAI (1 lớp -1,90; all -0,96) | SAI (1 lớp -1,43; all -0,95) |
| H4: nhóm 1 lớp, L − LP-G ở vật lớn thấp hơn ở vật nhỏ và vừa ≥ 3 điểm | ĐÚNG (lớn -5,95; nhỏ -0,28; vừa -0,83) | ĐÚNG (lớn -5,44; nhỏ +0,14; vừa +3,54) |
| H5: nhóm 1 lớp, L-all k = 3 − k = 1 ≥ +1,0 | SAI (+0,30) | SAI (+0,76) |

## Phần 1: nhóm ảnh 1 lớp, theo cỡ vật (từ điểm test-C đã lưu của Run 10)

Cỡ vật = diện tích của đối tượng lớn nhất (không tính crowd) thuộc lớp đó trong ảnh: nhỏ < 32², vừa < 96², lớn ≥ 96². AP lớp c dùng các ảnh dương trong nhóm con và mọi ảnh âm của c. Số cặp dương: nhỏ 108, vừa 427, lớn 1550; số lớp có dương: 21 / 48 / 65.

| Cỡ | v2 LP-G | v2 L[RP 8192] | v2 AP | v2 L − LP-G [KTC] | v3 LP-G | v3 L[RP 8192] | v3 AP | v3 L − LP-G [KTC] |
|---|---|---|---|---|---|---|---|---|
| nhỏ | 63,54 | 63,26 | 77,32 | -0,28 [-10,41; +8,96] | 55,03 | 55,18 | 74,18 | +0,14 [-7,47; +8,50] |
| vừa | 65,90 | 65,08 | 75,86 | -0,83 [-5,60; +6,30] | 59,40 | 62,94 | 72,65 | +3,54 [-0,82; +8,15] |
| lớn | 79,51 | 73,56 | 78,92 | -5,95 [-8,37; -2,62] | 78,07 | 72,63 | 74,70 | -5,44 [-8,21; -1,96] |

v2 = DINOv2-B, v3 = DINOv3-B.

## Phần 2: thay cách tính trung bình lớp của L (từ patch đã lưu)

### DINOv2-B

eps, k của Run 10: eps = 1e-05, k = 1. Lớp đủ điều kiện (≥ 20 ảnh 1 lớp trong phần học): 33/80; lớp còn lại dùng L-all.

| Biến thể | 1 lớp | 2 lớp | 3–4 lớp | 5+ lớp | all |
|---|---|---|---|---|---|
| L-all | 69,75 | 73,74 | 78,28 | 67,17 | 86,82 |
| L-single | 67,90 | 69,29 | 71,13 | 55,59 | 82,19 |
| L-multi | 63,79 | 71,34 | 76,59 | 66,63 | 85,96 |
| L-2proto | 67,85 | 71,44 | 75,45 | 63,64 | 85,86 |
| L-all k=1 | 69,75 | 73,74 | 78,28 | 67,17 | 86,82 |
| L-all k=3 | 70,05 | 73,96 | 78,27 | 66,88 | 86,74 |

Cosine (lớp đủ điều kiện): trung vị cos(w_all, w_single) = 0,53; cos(w_all, w_multi) = 0,89; tỉ lệ lớp có cos(all, multi) > cos(all, single) = 81,82 %.

Kiểm tra: L-all dựng lại, mAP holdout lệch Run 10 -5.7e-06 điểm. Thời gian (s): thống kê 599, giải 3.6, holdout 178, test-C 272.

### DINOv3-B

eps, k của Run 10: eps = 0.01, k = 1. Lớp đủ điều kiện (≥ 20 ảnh 1 lớp trong phần học): 35/80; lớp còn lại dùng L-all.

| Biến thể | 1 lớp | 2 lớp | 3–4 lớp | 5+ lớp | all |
|---|---|---|---|---|---|
| L-all | 69,01 | 71,17 | 74,03 | 64,62 | 84,41 |
| L-single | 67,41 | 66,20 | 65,65 | 50,97 | 78,43 |
| L-multi | 63,96 | 69,05 | 73,41 | 64,73 | 83,75 |
| L-2proto | 67,58 | 68,91 | 72,04 | 61,78 | 83,46 |
| L-all k=1 | 69,01 | 71,17 | 74,03 | 64,62 | 84,41 |
| L-all k=3 | 69,78 | 71,20 | 73,96 | 64,23 | 84,28 |

Cosine (lớp đủ điều kiện): trung vị cos(w_all, w_single) = 0,50; cos(w_all, w_multi) = 0,89; tỉ lệ lớp có cos(all, multi) > cos(all, single) = 80,00 %.

Kiểm tra: L-all dựng lại, mAP holdout lệch Run 10 -1.9e-04 điểm. Thời gian (s): thống kê 1079, giải 2.9, holdout 596, test-C 530.

## Sai lệch so với prompt

1. **H5 (k = 3 so với k = 1)** không làm được từ điểm đã lưu, vì Run 10 chỉ lưu điểm test-C ở k đã chọn (k = 1). Phép so được làm trong notebook phần 2: chạy lại backbone trên test-C, chấm L-all ở cả k = 1 và k = 3.
2. **Phần 2 chạy trên account khác:** DINOv2-B ở nlnk1607, DINOv3-B ở dyhngg, dùng dataset riêng tư chứa patch đã lưu của Run 10 (vì emmdua và pmaiiiii hết slot). L-all dựng lại trùng Run 10 (dòng kiểm tra ở trên).
3. **L-2proto:** hai đầu (single, multi) được chuẩn hoá z bằng thống kê điểm trên phần giữ lại rồi lấy max. Lớp không đủ điều kiện dùng L-all.
4. **Phần 2 không có KTC.** Phần 1 có KTC cho L − LP-G.
5. **Cỡ vật ở phần 1:** lấy theo đối tượng lớn nhất của lớp đó trong ảnh, bỏ crowd.
