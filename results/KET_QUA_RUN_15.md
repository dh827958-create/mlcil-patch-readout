# KẾT QUẢ RUN 15: seed của ma trận chiếu, DINOv2-L, attentive probe trên Objects365, hình định tính

mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần. Mọi lựa chọn trên phần giữ lại. Mã: `kaggle/run15/`. Đầu ra: `kaggle/run15/out/`.

## Dự đoán

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| A1: độ lệch chuẩn qua 3 seed của L[RP 8192] (all) ≤ 0,15 | ĐÚNG (0,036) | ĐÚNG (0,083) |
| A2: max − min của z(AP)+z(L) (all) ≤ 0,20 | ĐÚNG (0,076) | ĐÚNG (0,073) |
| A3: mọi seed, z(AP)+z(L) − AP > 0 và cận dưới KTC > 0 | ĐÚNG (s0: +1,93, cận dưới +1,60; s1: +1,86, cận dưới +1,54; s2: +1,90, cận dưới +1,58) | ĐÚNG (s0: +1,48, cận dưới +1,23; s1: +1,52, cận dưới +1,22; s2: +1,56, cận dưới +1,26) |
| B1: DINOv2-L, L[V3] − LP-G ≥ +3,0 | ĐÚNG (+5,00) | |
| B2: DINOv2-L, L[V3] − L[V0] ≥ +4,0 | ĐÚNG (+10,98) | |
| B3: DINOv2-L, S[LP] − LP-G ≥ +3,0 | ĐÚNG (+6,03) | |
| B4: DINOv2-L, L[V3] − LP-G tăng đơn điệu theo số lớp và (5+) − (1) ≥ +5,0 | ĐÚNG (đơn điệu: có; 5+ − 1 = +14,14) | |
| B5: DINOv2-L, LP-G(1 lớp) − LP-G(5+) ≥ +12,0 | ĐÚNG (+19,04) | |
| C1: O365, z(AP)+z(L) − AP ≥ +1,0 và cận dưới KTC > 0 | ĐÚNG (+5,94; cận dưới +5,59) | ĐÚNG (+6,11; cận dưới +5,75) |
| C2: O365, L − AP ≥ −1,0 | ĐÚNG (+3,99) | ĐÚNG (+3,91) |
| C3: O365, AP − LP-G ≥ +3,0 | ĐÚNG (+5,04) | SAI (+2,48) |

## Phần A: ba seed của ma trận chiếu W (COCO 18k, giao thức không khớp lại)

Seed 0 là W của Run 7–12 (`manual_seed(s·100003 + 8192)`). Mỗi seed: thống kê và eps, k chọn lại trên phần giữ lại. S[LP] = z(LP-G) + α·z(L); z(AP)+z(L) = z(AP) + α·z(L) với AP đã lưu của Run 10; α chọn lại trên phần giữ lại cho từng seed.

### DINOv2-B

Ảnh: 17902 (khớp 14325, giữ lại 3577).

test-C, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| AP | 48,46 / 79,80 / 86,92 / 80,09 / 87,45 |
| LP-G | 35,51 / 68,13 / 84,58 / 70,30 / 81,12 |
| L s0 | 44,34 / 78,86 / 84,69 / 79,79 / 86,82 |
| S[LP] s0 | 44,43 / 79,13 / 86,93 / 80,11 / 87,36 |
| z(AP)+z(L) s0 | 51,01 / 82,75 / 88,85 / 83,08 / 89,39 |
| L s1 | 43,82 / 79,18 / 84,45 / 79,72 / 86,81 |
| S[LP] s1 | 43,99 / 79,32 / 86,88 / 79,99 / 87,29 |
| z(AP)+z(L) s1 | 50,07 / 82,83 / 88,77 / 83,04 / 89,31 |
| L s2 | 44,02 / 78,84 / 84,28 / 79,66 / 86,75 |
| S[LP] s2 | 44,45 / 79,04 / 86,84 / 80,00 / 87,29 |
| z(AP)+z(L) s2 | 50,88 / 82,78 / 88,94 / 83,09 / 89,35 |

Tổng hợp qua 3 seed (nhóm all): trung bình / độ lệch chuẩn / max − min:

| Phương pháp | Trung bình | Độ lệch chuẩn | max − min |
|---|---|---|---|
| L | 86,79 | 0,036 | 0,069 |
| S[LP] | 87,31 | 0,040 | 0,071 |
| z(AP)+z(L) | 89,35 | 0,038 | 0,076 |

Theo số lớp trong ảnh (1 / 2 / 3–4 / 5+): từng seed, rồi trung bình ± độ lệch chuẩn (max − min):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| AP | 79,20 | 79,07 | 79,08 | 67,65 |
| LP-G | 75,80 | 72,81 | 71,39 | 57,32 |
| L s0 | 69,75 | 73,74 | 78,28 | 67,17 |
| S[LP] s0 | 72,19 | 76,20 | 78,76 | 67,60 |
| z(AP)+z(L) s0 | 79,06 | 80,02 | 81,97 | 71,28 |
| L s1 | 69,79 | 73,86 | 78,11 | 67,41 |
| S[LP] s1 | 72,63 | 76,07 | 78,62 | 67,72 |
| z(AP)+z(L) s1 | 79,13 | 80,20 | 81,86 | 71,58 |
| L s2 | 70,08 | 73,23 | 77,95 | 67,40 |
| S[LP] s2 | 72,75 | 75,77 | 78,61 | 67,81 |
| z(AP)+z(L) s2 | 78,44 | 79,82 | 81,89 | 71,59 |
| L (tổng hợp) | 69,87 ± 0,18 (0,33) | 73,61 ± 0,33 (0,63) | 78,11 ± 0,17 (0,33) | 67,33 ± 0,13 (0,23) |
| S[LP] (tổng hợp) | 72,53 ± 0,29 (0,56) | 76,01 ± 0,22 (0,43) | 78,66 ± 0,09 (0,15) | 67,71 ± 0,11 (0,21) |
| z(AP)+z(L) (tổng hợp) | 78,88 ± 0,38 (0,70) | 80,01 ± 0,19 (0,38) | 81,91 ± 0,05 (0,10) | 71,48 ± 0,18 (0,31) |

KTC z(AP)+z(L) − AP:

| Seed | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| 0 | +2,55 [+1,04; +3,40] | +2,94 [+2,30; +3,42] | +1,93 [+1,14; +2,81] | +2,99 [+2,50; +3,43] | +1,93 [+1,60; +2,25] |
| 1 | +1,61 [+0,62; +2,68] | +3,02 [+2,38; +3,49] | +1,85 [+1,03; +2,74] | +2,95 [+2,45; +3,38] | +1,86 [+1,54; +2,17] |
| 2 | +2,42 [+0,93; +3,32] | +2,98 [+2,35; +3,47] | +2,02 [+1,17; +2,98] | +3,00 [+2,51; +3,43] | +1,90 [+1,58; +2,21] |

Chọn trên phần giữ lại:

| Seed | eps | k | mAP holdout | eps ở biên | α S[LP] | α z(AP)+z(L) |
|---|---|---|---|---|---|---|
| 0 | 1e-05 | 1 | 87,10 | không | 3 | 0.75 |
| 1 | 0.0001 | 1 | 86,99 | không | 3 | 0.75 |
| 2 | 0.0001 | 1 | 87,10 | không | 3 | 0.75 |

Kiểm tra: seed 0 chọn eps, k trùng Run 10: có; mAP holdout seed 0 − Run 10: 0.0e+00; L seed 0 test-C − Run 10: lệch điểm tối đa 1.1e-04; AP (checkpoint Run 10) holdout − Run 10: 2.0e-03; LP-G holdout − Run 10: 0.0e+00; z(AP)+z(L) với α = 1 (all) − Run 10: 7.6e-06; cos nhỏ nhất CLS test-C / đã lưu: 0.9999999.

Thời gian (s, T4): thống kê L 3 seed 737; giải 3 seed 45; chấm holdout 3 seed 243; lượt test-C 373. RAM tối đa 28.6 GB; GPU tối đa 4.0 GB.

### DINOv3-B

Ảnh: 17929 (khớp 14326, giữ lại 3603).

test-C, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| AP | 45,47 / 77,21 / 84,79 / 77,76 / 85,98 |
| LP-G | 33,85 / 65,55 / 82,87 / 68,43 / 80,26 |
| L s0 | 39,06 / 75,39 / 82,74 / 76,24 / 84,41 |
| S[LP] s0 | 39,76 / 75,45 / 84,20 / 76,69 / 85,13 |
| z(AP)+z(L) s0 | 45,48 / 79,95 / 86,31 / 80,08 / 87,46 |
| L s1 | 38,10 / 75,21 / 83,21 / 76,07 / 84,33 |
| S[LP] s1 | 38,52 / 75,38 / 83,68 / 76,34 / 84,66 |
| z(AP)+z(L) s1 | 45,30 / 79,92 / 86,90 / 80,08 / 87,50 |
| L s2 | 39,16 / 75,67 / 82,96 / 76,44 / 84,50 |
| S[LP] s2 | 39,66 / 75,60 / 84,64 / 76,77 / 85,16 |
| z(AP)+z(L) s2 | 45,78 / 79,99 / 86,81 / 80,21 / 87,53 |

Tổng hợp qua 3 seed (nhóm all): trung bình / độ lệch chuẩn / max − min:

| Phương pháp | Trung bình | Độ lệch chuẩn | max − min |
|---|---|---|---|
| L | 84,41 | 0,083 | 0,166 |
| S[LP] | 84,98 | 0,281 | 0,504 |
| z(AP)+z(L) | 87,50 | 0,036 | 0,073 |

Theo số lớp trong ảnh (1 / 2 / 3–4 / 5+): từng seed, rồi trung bình ± độ lệch chuẩn (max − min):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| AP | 75,30 | 75,75 | 75,97 | 66,65 |
| LP-G | 72,95 | 71,26 | 69,29 | 56,18 |
| L s0 | 69,01 | 71,17 | 74,04 | 64,62 |
| S[LP] s0 | 71,93 | 73,32 | 74,89 | 64,88 |
| z(AP)+z(L) s0 | 76,46 | 77,41 | 78,24 | 69,40 |
| L s1 | 69,61 | 71,32 | 74,07 | 64,05 |
| S[LP] s1 | 71,29 | 72,10 | 74,44 | 64,18 |
| z(AP)+z(L) s1 | 76,44 | 77,44 | 78,37 | 69,07 |
| L s2 | 69,96 | 71,73 | 74,41 | 64,67 |
| S[LP] s2 | 72,17 | 73,58 | 75,07 | 64,76 |
| z(AP)+z(L) s2 | 76,68 | 77,32 | 78,49 | 69,15 |
| L (tổng hợp) | 69,53 ± 0,48 (0,94) | 71,40 ± 0,29 (0,56) | 74,17 ± 0,20 (0,37) | 64,45 ± 0,35 (0,62) |
| S[LP] (tổng hợp) | 71,79 ± 0,46 (0,88) | 73,00 ± 0,79 (1,48) | 74,80 ± 0,32 (0,63) | 64,61 ± 0,38 (0,70) |
| z(AP)+z(L) (tổng hợp) | 76,53 ± 0,13 (0,24) | 77,39 ± 0,06 (0,12) | 78,37 ± 0,12 (0,25) | 69,21 ± 0,17 (0,33) |

KTC z(AP)+z(L) − AP:

| Seed | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| 0 | +0,01 [-0,79; +0,86] | +2,74 [+2,08; +3,52] | +1,52 [+0,65; +2,31] | +2,32 [+1,95; +2,73] | +1,48 [+1,23; +1,76] |
| 1 | -0,17 [-0,91; +0,59] | +2,71 [+2,06; +3,50] | +2,12 [+0,87; +3,23] | +2,32 [+1,90; +2,78] | +1,52 [+1,22; +1,87] |
| 2 | +0,31 [-0,51; +1,12] | +2,79 [+2,13; +3,57] | +2,02 [+0,78; +3,15] | +2,45 [+2,03; +2,90] | +1,56 [+1,26; +1,88] |

Chọn trên phần giữ lại:

| Seed | eps | k | mAP holdout | eps ở biên | α S[LP] | α z(AP)+z(L) |
|---|---|---|---|---|---|---|
| 0 | 0.01 | 1 | 84,77 | không | 2 | 0.5 |
| 1 | 0.001 | 3 | 85,27 | không | 10 | 0.5 |
| 2 | 1e-06 | 1 | 85,42 | không | 2 | 0.5 |

Kiểm tra: seed 0 chọn eps, k trùng Run 10: có; mAP holdout seed 0 − Run 10: 0.0e+00; L seed 0 test-C − Run 10: lệch điểm tối đa 4.3e-04; AP (checkpoint Run 10) holdout − Run 10: -4.5e-04; LP-G holdout − Run 10: 0.0e+00; z(AP)+z(L) với α = 1 (all) − Run 10: 0.0e+00; cos nhỏ nhất CLS test-C / đã lưu: 0.9999999.

Thời gian (s, T4): thống kê L 3 seed 580; giải 3 seed 44; chấm holdout 3 seed 228; lượt test-C 476. RAM tối đa 24.9 GB; GPU tối đa 3.9 GB.

## Phần B: DINOv2-L/14 có register (COCO 18k)

Checkpoint: `vit_large_patch14_reg4_dinov2.lvd142m`; `.cache/huggingface/hub/models--timm--vit_large_patch14_reg4_dinov2.lvd142m/snapshots/f3c408e77602bb412aa65fb03dfa0d5f95cb3832/model.safetensors` sha256 c893d72294d4c327…. Ảnh: khớp 14325, giữ lại 3577, test-C 10000.

test-C, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| G | 38,26 / 71,26 / 85,58 / 73,00 / 82,74 |
| LP-G | 37,63 / 71,32 / 86,19 / 72,61 / 82,43 |
| L[V0] | 36,96 / 64,33 / 65,60 / 68,05 / 76,44 |
| L[V2] | 42,01 / 74,05 / 78,80 / 76,47 / 84,20 |
| L[V3-8192] | 45,82 / 79,42 / 83,90 / 80,19 / 87,43 |
| S | 46,48 / 80,06 / 86,10 / 80,99 / 88,15 |
| S[LP] | 46,93 / 80,44 / 87,35 / 81,38 / 88,46 |

KTC:

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| L[V3-8192] - LP-G | +8,20 [+6,23; +10,04] | +8,09 [+7,23; +8,95] | -2,29 [-3,38; -0,94] | +7,58 [+6,84; +8,38] | +5,00 [+4,53; +5,46] |
| L[V3-8192] - L[V0] | +8,87 [+7,69; +10,85] | +15,09 [+13,99; +15,90] | +18,30 [+16,83; +19,43] | +12,14 [+11,40; +12,73] | +10,98 [+10,47; +11,43] |
| S[LP] - LP-G | +9,31 [+7,86; +10,75] | +9,11 [+8,47; +9,77] | +1,16 [+0,47; +2,04] | +8,76 [+8,09; +9,35] | +6,03 [+5,67; +6,39] |

Theo số lớp (1 / 2 / 3–4 / 5+):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 79,27 | 76,44 | 73,35 | 60,24 |
| L[V3-8192] | 72,54 | 73,43 | 78,12 | 67,64 |
| S[LP] | 77,71 | 78,60 | 79,67 | 69,10 |
| L[V0] | 51,85 | 56,46 | 62,17 | 55,49 |

| Hiệu [KTC] | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| L[V3-8192] - LP-G | -6,74 [-8,88; -3,30] | -3,00 [-4,35; -1,38] | +4,77 [+3,86; +5,67] | +7,41 [+6,09; +8,81] |
| L[V3-8192] - L[V0] | +20,69 [+18,26; +24,00] | +16,97 [+15,24; +18,34] | +15,95 [+14,91; +16,73] | +12,16 [+10,63; +13,80] |
| S[LP] - LP-G | -1,56 [-3,27; +0,71] | +2,16 [+1,28; +3,07] | +6,32 [+5,55; +7,11] | +8,87 [+7,79; +9,96] |

Chỉ báo số, bản L so với bản B (Run 10, 18k), nhóm all: LP-G: 82,43 so với 81,12; L[V3-8192]: 87,43 so với 86,82.

Chọn trên phần giữ lại: L[V0]: eps 1e-07, k 3 (eps ở biên); L[V2]: eps 1e-07, k 1 (eps ở biên); L[V3-8192]: eps 0.0001, k 1; G λ 0.01; LP-G lr 0.001, epoch 70; α S 3, α S[LP] 2. PCA-256 giữ 69.3 % phương sai.

Thời gian và bộ nhớ (T4): lượt 1 (phần khớp) g0: 1020 s (backbone 754, thống kê gốc 5, thống kê RP 255, chấm 0), GPU tối đa 2.68 GB; lượt 1 (phần khớp) g1: 1001 s (backbone 734, thống kê gốc 5, thống kê RP 257, chấm 0), GPU tối đa 2.68 GB; lượt 2 (giữ lại + test-C) g0: 724 s (backbone 653, thống kê gốc 0, thống kê RP 0, chấm 70), GPU tối đa 1.88 GB; lượt 2 (giữ lại + test-C) g1: 699 s (backbone 632, thống kê gốc 0, thống kê RP 0, chấm 66), GPU tối đa 1.88 GB; giải V0+V2 1.0 s, V3 14.0 s; RAM tối đa 5.7 GB.

## Phần C: attentive probe trên Objects365

### DINOv2-B

**Số ảnh khớp thực tế: 16000** (giữ lại 4000, ảnh học dùng 20000); đánh giá 10000 ảnh, 305 lớp.

Nhóm của Run 3, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| LP-G | 14,89 / 31,64 / 48,06 / 43,31 / 50,24 |
| L[V3-8192] | 18,55 / 42,35 / 53,45 / 53,59 / 59,28 |
| AP | 18,66 / 39,12 / 48,03 / 49,36 / 55,29 |
| z(AP)+z(L) | 20,13 / 44,54 / 55,17 / 55,54 / 61,23 |

| Hiệu [KTC] | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| z(AP)+z(L) - AP | +1,47 [+0,98; +2,05] | +5,42 [+4,91; +6,07] | +7,14 [+6,34; +7,86] | +6,19 [+5,76; +6,56] | +5,94 [+5,59; +6,25] |
| L[V3-8192] - AP | -0,10 [-0,89; +0,71] | +3,23 [+2,53; +4,05] | +5,41 [+4,59; +6,54] | +4,24 [+3,66; +4,78] | +3,99 [+3,54; +4,44] |
| AP - LP-G | +3,76 [+3,12; +4,53] | +7,48 [+6,75; +8,10] | -0,02 [-1,02; +0,97] | +6,04 [+5,48; +6,52] | +5,04 [+4,56; +5,45] |

Theo số lớp (số ảnh: 1: 848, 2: 835, 3-4: 2068, 5+: 6249):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 47,41 | 31,98 | 33,16 | 42,54 |
| L[V3-8192] | 40,98 | 29,23 | 36,44 | 52,27 |
| AP | 41,90 | 29,18 | 33,50 | 48,42 |
| z(AP)+z(L) | 46,09 | 32,57 | 38,30 | 54,14 |

AP: 7.370.861 tham số; chọn lr 0.0003, epoch 10 (holdout 55,18); lr ở biên: không; epoch ở biên: không.

| lr | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 10,73 | 27,02 | 38,63 | 45,66 | 49,55 | 51,22 | 52,79 | 53,42 | 54,00 | 54,15 | 54,17 | 54,32 | 54,36 | 54,32 | 54,33 |
| 0.0003 | 22,73 | 46,34 | 52,20 | 53,77 | 55,18 | 54,92 | 55,01 | 54,84 | 54,96 | 54,77 | 54,64 | 54,66 | 54,61 | 54,62 | 54,62 |
| 0.001 | 40,11 | 50,93 | 53,36 | 53,34 | 53,07 | 53,21 | 53,94 | 54,20 | 54,22 | 54,20 | 54,19 | 54,18 | 54,16 | 54,18 | 54,17 |

L[RP 8192]: eps 1e-05, k 1 (holdout 59,12); LP-G cấu hình P3 (lr 0.0003, 260 epoch), khớp trên phần khớp; α z(AP)+z(L) 0.75.
Kiểm tra: run3_reproduced_max_abs: 7.11e-15; stored_cls_vs_run3_cos_min: 1.00e+00; L_hold_mAP_at_run9_eps_k_minus_run9: -4.09e-05; run9_L_selection: {'eps': 1e-05, 'k': 1}; eval_cls_vs_run3_cos_min: 1.00e+00. Thời gian (s): L_stats 302; L_solve 17; L_holdout_scoring 212; L 532; AP 40301; LP-G 25; eval_pass 471; report 456; RAM tối đa 31.0 GB.

### DINOv3-B

**Số ảnh khớp thực tế: 16000** (giữ lại 4000, ảnh học dùng 20000); đánh giá 10000 ảnh, 305 lớp.

Nhóm của Run 3, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| LP-G | 14,75 / 30,86 / 46,84 / 42,70 / 49,86 |
| L[V3-8192] | 16,55 / 38,65 / 52,01 / 50,15 / 56,25 |
| AP | 17,14 / 36,65 / 45,61 / 46,45 / 52,35 |
| z(AP)+z(L) | 18,42 / 41,56 / 53,34 / 52,50 / 58,45 |

| Hiệu [KTC] | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| z(AP)+z(L) - AP | +1,28 [+0,79; +1,80] | +4,92 [+4,37; +5,54] | +7,73 [+7,08; +8,52] | +6,05 [+5,62; +6,39] | +6,11 [+5,75; +6,38] |
| L[V3-8192] - AP | -0,60 [-1,49; -0,01] | +2,01 [+1,27; +2,79] | +6,40 [+5,48; +7,37] | +3,70 [+3,14; +4,21] | +3,91 [+3,46; +4,33] |
| AP - LP-G | +2,39 [+1,77; +3,13] | +5,78 [+5,09; +6,43] | -1,23 [-2,03; -0,20] | +3,75 [+3,19; +4,26] | +2,48 [+2,06; +2,90] |

Theo số lớp (số ảnh: 1: 848, 2: 835, 3-4: 2068, 5+: 6249):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 44,30 | 30,89 | 31,39 | 42,34 |
| L[V3-8192] | 38,18 | 27,91 | 33,91 | 49,21 |
| AP | 39,63 | 26,97 | 31,33 | 45,31 |
| z(AP)+z(L) | 41,37 | 30,08 | 36,23 | 51,41 |

AP: 7.370.861 tham số; chọn lr 0.0003, epoch 18 (holdout 52,15); lr ở biên: không; epoch ở biên: không.

| lr | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 9,61 | 24,75 | 35,41 | 41,64 | 45,66 | 48,32 | 49,83 | 50,39 | 51,30 | 51,52 | 51,76 | 51,88 | 51,91 | 51,90 | 51,89 |
| 0.0003 | 19,89 | 41,75 | 48,07 | 50,31 | 51,36 | 51,50 | 51,82 | 51,90 | 52,15 | 51,91 | 51,87 | 51,85 | 51,83 | 51,83 | 51,82 |
| 0.001 | 35,19 | 47,45 | 50,49 | 50,68 | 50,30 | 50,18 | 50,98 | 51,20 | 51,12 | 51,06 | 51,07 | 51,06 | 51,02 | 51,02 | 51,02 |

L[RP 8192]: eps 1e-07, k 1 (holdout 56,23); LP-G cấu hình P3 (lr 0.0003, 210 epoch), khớp trên phần khớp; α z(AP)+z(L) 0.75.
Kiểm tra: run3_reproduced_max_abs: 7.11e-15; stored_cls_vs_run3_cos_min: 1.00e+00; L_hold_mAP_at_run9_eps_k_minus_run9: 5.53e-04; run9_L_selection: {'eps': 1e-07, 'k': 1}; eval_cls_vs_run3_cos_min: 1.00e+00. Thời gian (s): L_stats 542; L_solve 16; L_holdout_scoring 328; L 887; AP 2249; LP-G 22; eval_pass 706; report 453; RAM tối đa 30.3 GB.

## Phần D: dữ liệu cho hình định tính (DINOv2-B, 18k, L[RP 8192] seed 0)

Quy tắc chọn: test-C sorted by image id; first 4 images with 3-4 present classes and first 4 with >= 5, among images with >= 1 present class whose largest non-crowd instance is small or medium (< 96^2 px area); per image up to 3 present classes, smallest (largest-instance area) first. L[RP 8192] seed 0, eps/k of the holdout.

Đầu ra: `kaggle/run15/out/mlcil-run15a-dino/run15d/` (png 448×448, npz bản đồ 32×32, `run15d_index.json`, `run15d_preview.png`). k = 1, α S[LP] = 3.

| Ảnh | Nhóm | Lớp (cỡ) | z LP-G | z L | S[LP] | Patch cực đại (hàng, cột) | Số hộp |
|---|---|---|---|---|---|---|---|
| 151 | 3-4 (3 lớp) | stop sign (medium) | +4,66 | +7,32 | +26,61 | (16, 16) | 1 |
| 151 | 3-4 (3 lớp) | person (medium) | -0,04 | +1,03 | +3,04 | (22, 31) | 1 |
| 151 | 3-4 (3 lớp) | train (large) | -0,50 | +0,61 | +1,34 | (14, 26) | 1 |
| 307 | 3-4 (3 lớp) | car (small) | +0,55 | +1,37 | +4,65 | (3, 20) | 1 |
| 307 | 3-4 (3 lớp) | frisbee (medium) | +3,16 | +5,17 | +18,68 | (29, 16) | 1 |
| 307 | 3-4 (3 lớp) | dog (large) | +3,52 | +4,00 | +15,52 | (31, 21) | 1 |
| 722 | 3-4 (4 lớp) | backpack (small) | +1,44 | +0,52 | +3,01 | (20, 19) | 2 |
| 722 | 3-4 (4 lớp) | car (medium) | +2,15 | +2,26 | +8,93 | (18, 14) | 6 |
| 722 | 3-4 (4 lớp) | person (medium) | +0,88 | +0,95 | +3,73 | (27, 5) | 13 |
| 965 | 3-4 (3 lớp) | skis (medium) | +3,48 | +5,55 | +20,11 | (0, 30) | 3 |
| 965 | 3-4 (3 lớp) | snowboard (large) | +6,53 | +7,80 | +29,93 | (14, 24) | 1 |
| 965 | 3-4 (3 lớp) | person (large) | +0,78 | +0,33 | +1,78 | (0, 29) | 1 |
| 1822 | 5+ (7 lớp) | cup (small) | +0,42 | +0,39 | +1,59 | (15, 18) | 1 |
| 1822 | 5+ (7 lớp) | person (small) | -0,08 | -0,19 | -0,66 | (21, 24) | 1 |
| 1822 | 5+ (7 lớp) | bottle (small) | +1,44 | +2,77 | +9,76 | (18, 21) | 4 |
| 1906 | 5+ (8 lớp) | apple (small) | +1,52 | +0,42 | +2,79 | (2, 2) | 1 |
| 1906 | 5+ (8 lớp) | vase (small) | +2,14 | +3,51 | +12,67 | (0, 30) | 5 |
| 1906 | 5+ (8 lớp) | wine glass (small) | +1,74 | +2,74 | +9,96 | (10, 5) | 6 |
| 1915 | 5+ (5 lớp) | traffic light (small) | +1,67 | +2,95 | +10,51 | (1, 3) | 1 |
| 1915 | 5+ (5 lớp) | dog (medium) | +0,67 | +4,86 | +15,27 | (16, 20) | 1 |
| 1915 | 5+ (5 lớp) | car (large) | +2,48 | +3,32 | +12,46 | (8, 6) | 4 |
| 2284 | 5+ (5 lớp) | toothbrush (small) | +1,79 | +2,79 | +10,16 | (17, 5) | 3 |
| 2284 | 5+ (5 lớp) | bottle (small) | +1,25 | +1,46 | +5,64 | (18, 23) | 2 |
| 2284 | 5+ (5 lớp) | cup (small) | +1,15 | +0,44 | +2,46 | (17, 12) | 1 |

Kiểm tra: điểm L của ảnh dựng lại từ bản đồ (top-k) − điểm test-C: lệch tối đa 7.2e-05.

## Sai lệch so với prompt

1. **Phần A, điểm phần giữ lại của AP:** lấy bằng cách chấm lại checkpoint AP tốt nhất đã lưu của Run 10 (`_ap_best.pt`) trên patch phần giữ lại đã lưu; mAP holdout trùng Run 10 (dòng kiểm tra). Điểm test-C của AP là điểm đã lưu của Run 10.
2. **Phần A, α của z(AP)+z(L):** chọn lại trên phần giữ lại cho mọi seed, kể cả seed 0 (Run 10 dùng α = 1); dòng kiểm tra cho thấy với α = 1, seed 0 trùng số của Run 10.
3. **Phần A, bảng theo số lớp:** tính trên CPU từ điểm test-C đã lưu của notebook (cùng quy ước với phân tích theo số lớp của Run 10).
4. **Phần B, checkpoint:** trọng số DINOv2 ViT-L/14 reg lấy qua timm (`vit_large_patch14_reg4_dinov2.lvd142m`, bản chuyển từ `dinov2_vitl14_reg4_pretrain.pth` chính thức của Meta, tải từ Hugging Face `timm/`); sha256 ghi là của tệp `model.safetensors` đã dùng, không phải của tệp `.pth` gốc.
   **Phần B, cơ sở PCA-256 của L[V0]:** DINOv2-L không có cơ sở PCA của NB1 như DINOv2-B; cơ sở là 256 vector riêng lớn nhất của hiệp phương sai patch trên phần khớp (cùng dữ liệu với các đầu L). Bảng theo số lớp và KTC theo số lớp tính trên CPU từ điểm test-C đã lưu.
5. **Phần C, số lớp đầu ra của AP:** 365 lớp của Objects365 (Run 10: 80 lớp), nên AP có 7.370.861 tham số thay vì 7.151.696; mọi phần khác giữ cấu hình Run 10.
6. **Phần C, DINOv2-B:** token 20.000 ảnh (31,5 GB) lớn hơn RAM; theo quyết định của người dùng, giữ 20k ảnh, token fp16 trên đĩa, memmap chỉ đọc, batch đọc theo chỉ số đã sắp xếp trong từng khối, không sao chép phần giữ lại vào RAM; có notebook dự phòng 10k (tự chạy nếu bản 20k bị cắt).
7. **Phần C, lưu token:** chia hai notebook (mỗi notebook nửa danh sách học, 10.000 ảnh) vì giới hạn 20 GB đầu ra của một notebook; notebook huấn luyện đọc cả hai.
8. **Phần D, "diện tích lớp":** diện tích của vật lớn nhất (không crowd) của lớp đó trong ảnh; "small hoặc medium" là diện tích < 96². Hộp bao lấy từ chú thích COCO (không crowd), đổi về toạ độ ảnh 448×448 kéo giãn. Ảnh png đổi cỡ bằng PIL bicubic (bản đồ điểm dùng token của đúng đường tiền xử lý của backbone).
9. **Phần C, DINOv2-B, thời gian:** chạy bản 20k (không cần bản dự phòng 10k), số ảnh khớp thực tế 16.000. Huấn luyện AP mất 40.301 s (DINOv3-B: 2.249 s), vì token 20k ảnh của DINOv2-B (khoảng 31,5 GB) không vừa bộ nhớ đệm của hệ điều hành nên mỗi epoch đọc lại từ đĩa bằng một luồng; notebook xong sau khoảng 11 giờ 52 phút, sát giới hạn 12 giờ của Kaggle. Mã của phần này không có checkpoint theo epoch.

