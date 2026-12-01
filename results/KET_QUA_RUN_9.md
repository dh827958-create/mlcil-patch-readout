# KẾT QUẢ RUN 9: đầu patch rộng hơn trên toàn bộ dữ liệu

Phần A: COCO 72.081 ảnh học (phần giữ lại cố định), test-C 10.000 ảnh. Phần B: Objects365 theo phần chia của Run 3 (20.000 ảnh học có phần giữ lại cố định, 10.000 ảnh đánh giá). Giao thức của full run, có khớp lại: lượt 1 thống kê, lượt 2 điểm phần giữ lại của mô hình chỉ khớp trên phần học (mọi eps, k ∈ {1, 3}), lượt 3 chấm test bằng mô hình khớp lại trên toàn bộ ảnh học. Chạy lại backbone, không lưu patch. mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần.

Mã: `kaggle/run9/r9_part.py`, `r9_worker.py`, `r9_merge.py`, `r9_o365.py`. Đầu ra: `kaggle/run9/out/`.

## Dự đoán (nhóm all)

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| N1: COCO, L8192 − LP-G ≥ 0 | ĐÚNG (+2,66) | (đang chạy) |
| N2: COCO, L8192 − L[V0] ≥ +4,0 | ĐÚNG (+8,69) | (đang chạy) |
| N3: COCO, S[LP]8192 − S[LP]V0 ≥ +0,5 | ĐÚNG (+1,98) | (đang chạy) |
| N4: COCO, incremental: \|ΔmAP\| < 0,05 và lệch trọng số tương đối < 1e-3, cả B0-C10 và B40-C10 | ĐÚNG (\|ΔmAP\| ≤ 2.3e-05; trọng số ≤ 6.2e-05) | (đang chạy) |
| N5: O365, L8192 − L[V0] ≥ +2,0 | ĐÚNG (+15,20) | ĐÚNG (+10,79) |
| N6: O365, S[LP]8192 − S[LP]V0 ≥ +0,5 | ĐÚNG (+6,70) | ĐÚNG (+4,55) |
| Chỉ báo số: O365, L8192 − LP-G | +8,50 | +6,01 |
| Chỉ báo số: COCO, U4 − S (L8192) | -0,08 | (đang chạy) |
| Chỉ báo số: O365, U4 − S (L8192) | -0,06 | -0,10 |

## Phần A: COCO 72k

### COCO, DINOv2-B

Nhóm all:

| Đầu | L | S | S[LP] | U4 | U4[LP] |
|---|---|---|---|---|---|
| V0 PCA-256 | 78,45 | 84,20 | 86,36 | 83,98 | 85,32 |
| V2 gốc 768 | 84,35 | 85,74 | 87,40 | 85,70 | 86,58 |
| V3 RP 8192 | 87,15 | 87,42 | 88,34 | 87,34 | 87,88 |

G 82,32; LP-G 84,49.

Đủ năm nhóm (small / medium / large / not_largest / all):

| Phương pháp | mAP |
|---|---|
| G | 36,76 / 69,33 / 84,46 / 71,84 / 82,32 |
| LP-G | 41,30 / 73,33 / 88,13 / 75,69 / 84,49 |
| L[V0] | 37,52 / 67,06 / 69,19 / 70,43 / 78,45 |
| S L[V0] | 39,70 / 73,00 / 83,06 / 75,58 / 84,20 |
| S[LP] L[V0] | 45,19 / 76,76 / 87,66 / 78,85 / 86,36 |
| U4 L[V0] | 41,02 / 73,54 / 84,09 / 75,51 / 83,98 |
| U4[LP] L[V0] | 43,51 / 75,81 / 87,92 / 77,23 / 85,32 |
| L[V2] | 41,31 / 75,04 / 80,40 / 76,94 / 84,35 |
| S L[V2] | 42,02 / 76,26 / 84,84 / 78,01 / 85,74 |
| S[LP] L[V2] | 45,41 / 78,81 / 88,66 / 80,34 / 87,40 |
| U4 L[V2] | 42,33 / 76,76 / 85,18 / 78,02 / 85,70 |
| U4[LP] L[V2] | 43,78 / 78,23 / 88,24 / 79,14 / 86,58 |
| L[V3-8192] | 45,17 / 79,33 / 84,71 / 80,26 / 87,15 |
| S L[V3-8192] | 44,98 / 79,23 / 86,44 / 80,38 / 87,42 |
| S[LP] L[V3-8192] | 47,20 / 80,46 / 89,24 / 81,58 / 88,34 |
| U4 L[V3-8192] | 45,29 / 79,45 / 86,96 / 80,34 / 87,34 |
| U4[LP] L[V3-8192] | 46,28 / 80,24 / 88,81 / 80,93 / 87,88 |
| L[V3-8192] incremental B0-C10 | 45,17 / 79,33 / 84,71 / 80,26 / 87,15 |
| L[V3-8192] incremental B40-C10 | 45,17 / 79,33 / 84,71 / 80,26 / 87,15 |

KTC:

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| L[V3-8192] - LP-G | +3,86 [+2,21; +5,36] | +6,00 [+5,20; +6,85] | -3,42 [-4,61; -1,84] | +4,57 [+3,80; +5,35] | +2,66 [+2,17; +3,09] |
| L[V3-8192] - L[V0] | +7,65 [+6,79; +9,62] | +12,27 [+11,23; +13,11] | +15,52 [+14,13; +16,86] | +9,83 [+9,14; +10,35] | +8,69 [+8,18; +9,10] |
| S[LP] L[V3-8192] - S[LP] L[V0] | +2,01 [+1,36; +3,60] | +3,69 [+3,31; +4,09] | +1,58 [+0,94; +2,17] | +2,73 [+2,40; +3,07] | +1,98 [+1,76; +2,25] |
| U4 L[V3-8192] - S L[V3-8192] | +0,31 [-0,21; +0,88] | +0,22 [-0,01; +0,46] | +0,52 [-0,19; +1,30] | -0,04 [-0,24; +0,16] | -0,08 [-0,18; +0,05] |

mAP theo số lớp trong ảnh (số ảnh: 1: 2085, 2: 3012, 3-4: 3279, 5+: 1624):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 79,21 | 75,75 | 75,45 | 63,97 |
| L[V3-8192] | 70,06 | 73,73 | 78,71 | 68,00 |
| S[LP] L[V3-8192] | 75,81 | 77,95 | 80,32 | 70,03 |

Chọn trên phần giữ lại:

| Đầu | eps | k | mAP holdout | eps ở biên lưới | α (S) | α (S[LP]) | b (U4) | b (U4[LP]) |
|---|---|---|---|---|---|---|---|---|
| L[V0] | 1e-06 | 1 | 78,57 | không | 0.75 | 0.5 | -0.5 | -1.25 |
| L[V2] | 1e-06 | 1 | 84,80 | không | 2 | 1 | 0.25 | -0.5 |
| L[V3-8192] | 1e-06 | 1 | 87,89 | không | 5 | 1.5 | 1 | 0 |

G: λ 1e-07 (chọn trên phần giữ lại như full run). LP-G: cấu hình Run 5 (lr 0.0003, wd 0, lịch 300 epoch, dừng ở epoch 100), huấn luyện lại.

Kiểm tra: L[V0] − L của full run: lệch tối đa 0.0006 (5 nhóm); LP-G − Run 5 (all): 0.0e+00; G − G full run: 0.0e+00; phủ đủ 72081 ảnh học (trùng 0, thiếu 0); cos nhỏ nhất CLS chạy lại / đã lưu: 0.9999999.

Incremental (bỏ đếm lặp, V3) so với mô hình batch:

| Giao thức | lệch trọng số tương đối lớn nhất | lệch tuyệt đối lớn nhất | ΔmAP small / medium / large / not_largest / all |
|---|---|---|---|
| B0-C10 | 6.20e-05 | 2.95e-06 | +2.4e-04 / -1.4e-04 / -7.6e-06 / +2.3e-05 / +2.3e-05 |
| B40-C10 | 6.20e-05 | 2.95e-06 | +2.4e-04 / -1.4e-04 / -7.6e-06 / +2.3e-05 / +2.3e-05 |

Thời gian và bộ nhớ (T4):

- Lượt 1 (8 phần, mỗi phần một GPU): p0 798 s (8960 ảnh; backbone 479, V2 8, RP 8192 304); p1 809 s (8942 ảnh; backbone 476, V2 8, RP 8192 319); p2 791 s (8935 ảnh; backbone 468, V2 8, RP 8192 308); p3 822 s (9165 ảnh; backbone 474, V2 9, RP 8192 332); p4 1227 s (8969 ảnh; backbone 885, V2 9, RP 8192 325); p5 1228 s (9106 ảnh; backbone 890, V2 8, RP 8192 322); p6 820 s (9042 ảnh; backbone 464, V2 9, RP 8192 340); p7 812 s (8962 ảnh; backbone 458, V2 9, RP 8192 338). GPU tối đa 5.41 GB; accumulator 2.74 GB mỗi phần.
- Giải đầu: chỉ khớp trên phần học V0+V2 0.5 s, V3 13.6 s (8 eps); khớp lại V3 13.6 s; incremental V3 B0-C10 15.2 s, B40-C10 15.4 s.
- Lượt 2 + 3 (một lượt backbone qua phần giữ lại + test-C, 2 GPU): score:g0: 907 s (12208 ảnh; backbone 646, V0 16, V2 16, RP 8192 228), GPU tối đa 2.65 GB; score:g1: 869 s (12208 ảnh; backbone 616, V0 13, V2 14, RP 8192 224), GPU tối đa 2.65 GB.
- Notebook merge: 1601 s (nạp thống kê 116 s); RAM CPU tối đa 11.1 GB.

### COCO, DINOv3-B

(đang chạy)

## Phần B: Objects365

### Objects365, DINOv2-B

Nhóm all:

| Đầu | L | S | S[LP] | U4 | U4[LP] |
|---|---|---|---|---|---|
| V0 PCA-256 | 44,45 | 52,28 | 53,24 | 51,77 | 52,40 |
| V2 gốc 768 | 55,69 | 56,35 | 56,99 | 56,13 | 56,51 |
| V3 RP 8192 | 59,65 | 59,71 | 59,94 | 59,65 | 59,74 |

G 50,34; LP-G 51,15.

Đủ năm nhóm (small / medium / large / not_largest / all):

| Phương pháp | mAP |
|---|---|
| G | 14,99 / 31,34 / 47,76 / 43,22 / 50,34 |
| LP-G | 15,41 / 32,44 / 48,97 / 44,26 / 51,15 |
| L[V0] | 13,99 / 27,73 / 34,72 / 39,27 / 44,45 |
| S L[V0] | 15,94 / 33,24 / 47,41 / 45,59 / 52,28 |
| S[LP] L[V0] | 16,39 / 34,29 / 48,95 / 46,59 / 53,24 |
| U4 L[V0] | 15,27 / 32,78 / 48,04 / 44,90 / 51,77 |
| U4[LP] L[V0] | 15,51 / 33,54 / 48,91 / 45,65 / 52,40 |
| L[V2] | 16,72 / 38,03 / 49,38 / 49,82 / 55,69 |
| S L[V2] | 17,04 / 37,89 / 51,25 / 50,08 / 56,35 |
| S[LP] L[V2] | 17,43 / 38,67 / 52,09 / 50,79 / 56,99 |
| U4 L[V2] | 16,81 / 38,04 / 51,20 / 49,93 / 56,13 |
| U4[LP] L[V2] | 16,90 / 38,47 / 51,80 / 50,27 / 56,51 |
| L[V3-8192] | 18,59 / 42,50 / 53,93 / 53,97 / 59,65 |
| S L[V3-8192] | 18,55 / 42,56 / 54,21 / 53,93 / 59,71 |
| S[LP] L[V3-8192] | 18,55 / 42,43 / 54,92 / 54,00 / 59,94 |
| U4 L[V3-8192] | 18,48 / 42,44 / 54,30 / 53,84 / 59,65 |
| U4[LP] L[V3-8192] | 18,42 / 42,54 / 54,67 / 53,87 / 59,74 |
| L[V0] k=1 (check) | 14,15 / 27,78 / 34,49 / 39,29 / 44,45 |

KTC:

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| L[V3-8192] - LP-G | +3,18 [+2,58; +4,06] | +10,07 [+9,36; +10,90] | +4,96 [+4,17; +5,96] | +9,71 [+9,11; +10,17] | +8,50 [+8,07; +8,87] |
| L[V3-8192] - L[V0] | +4,60 [+4,11; +5,46] | +14,77 [+14,08; +15,60] | +19,21 [+18,56; +20,46] | +14,70 [+14,07; +15,23] | +15,20 [+14,64; +15,59] |
| S[LP] L[V3-8192] - S[LP] L[V0] | +2,16 [+1,70; +2,89] | +8,14 [+7,55; +8,74] | +5,96 [+5,37; +6,75] | +7,41 [+6,97; +7,78] | +6,70 [+6,36; +7,00] |
| U4 L[V3-8192] - S L[V3-8192] | -0,07 [-0,23; +0,08] | -0,12 [-0,30; +0,12] | +0,10 [-0,19; +0,52] | -0,09 [-0,18; +0,06] | -0,06 [-0,15; +0,04] |

mAP theo số lớp trong ảnh (số ảnh: 1: 848, 2: 835, 3-4: 2068, 5+: 6249):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 47,21 | 32,87 | 33,97 | 43,48 |
| L[V3-8192] | 43,79 | 29,50 | 36,97 | 52,61 |
| S[LP] L[V3-8192] | 46,66 | 31,69 | 37,95 | 52,70 |

Chọn trên phần giữ lại:

| Đầu | eps | k | mAP holdout | eps ở biên lưới | α (S) | α (S[LP]) | b (U4) | b (U4[LP]) |
|---|---|---|---|---|---|---|---|---|
| L[V0] | 0.001 | 3 | 42,97 | không | 1 | 0.75 | -0.25 | -0.5 |
| L[V2] | 1e-05 | 1 | 55,37 | không | 3 | 3 | 1.5 | 0.75 |
| L[V3-8192] | 1e-05 | 1 | 59,12 | không | 20 | 5 | 2.25 | 1.5 |

G: λ 0.01 (Run 3). LP-G: cấu hình P3 (lr 0.0003, 260 epoch), huấn luyện lại.

Kiểm tra: L[V0] k = 1 (eps 1e-05) − L Run 3: lệch tối đa 0.0048 (5 nhóm); G − G Run 3: 0.0e+00; LP-G − P3: 0.0e+00; Run 3 dựng lại: 7.1e-15; cos nhỏ nhất CLS chạy lại / Run 3: 0.9999999. Số lớp được đánh giá: 305.

Thời gian và bộ nhớ (T4):

- Lượt 1 (2 GPU): p1:g0: 1270 s (10000 ảnh; backbone 917, V2 10, RP 8192 341), GPU tối đa 3.80 GB, accumulator 0.87 GB; p1:g1: 1322 s (10000 ảnh; backbone 957, V2 10, RP 8192 353), GPU tối đa 3.80 GB, accumulator 0.87 GB.
- Giải đầu: fit|V0+V2 0.3 s; fit|V3 15.2 s; all|V0+V2 0.1 s; all|V3 15.5 s.
- Lượt 2 + 3 (một lượt backbone qua phần giữ lại + tập đánh giá): sc:g0: 641 s (7000 ảnh; backbone 340, V0 30, V2 45, RP 8192 226), GPU tối đa 2.78 GB; sc:g1: 927 s (7000 ảnh; backbone 642, V0 29, V2 42, RP 8192 214), GPU tối đa 2.78 GB.
- Cả notebook: 3191 s; RAM CPU tối đa 14.0 GB.

### Objects365, DINOv3-B

Nhóm all:

| Đầu | L | S | S[LP] | U4 | U4[LP] |
|---|---|---|---|---|---|
| V0 PCA-256 | 46,03 | 51,70 | 52,61 | 51,33 | 52,02 |
| V2 gốc 768 | 52,68 | 53,63 | 54,47 | 53,61 | 54,13 |
| V3 RP 8192 | 56,82 | 56,88 | 57,16 | 56,78 | 57,02 |

G 49,85; LP-G 50,82.

Đủ năm nhóm (small / medium / large / not_largest / all):

| Phương pháp | mAP |
|---|---|
| G | 14,65 / 30,62 / 46,31 / 42,59 / 49,85 |
| LP-G | 15,28 / 31,87 / 47,70 / 43,80 / 50,82 |
| L[V0] | 13,60 / 28,64 / 37,82 / 40,39 / 46,03 |
| S L[V0] | 15,22 / 32,42 / 46,70 / 44,82 / 51,70 |
| S[LP] L[V0] | 15,87 / 33,44 / 48,33 / 45,81 / 52,61 |
| U4 L[V0] | 14,73 / 32,21 / 46,94 / 44,39 / 51,33 |
| U4[LP] L[V0] | 15,07 / 33,01 / 48,00 / 45,17 / 52,02 |
| L[V2] | 14,90 / 34,58 / 47,82 / 46,42 / 52,68 |
| S L[V2] | 15,48 / 34,61 / 49,33 / 46,95 / 53,63 |
| S[LP] L[V2] | 15,98 / 35,59 / 50,46 / 47,85 / 54,47 |
| U4 L[V2] | 15,25 / 34,87 / 49,51 / 46,94 / 53,61 |
| U4[LP] L[V2] | 15,61 / 35,52 / 50,28 / 47,53 / 54,13 |
| L[V3-8192] | 16,60 / 39,13 / 52,61 / 50,66 / 56,82 |
| S L[V3-8192] | 16,50 / 38,88 / 52,88 / 50,58 / 56,88 |
| S[LP] L[V3-8192] | 16,78 / 38,90 / 53,50 / 50,77 / 57,16 |
| U4 L[V3-8192] | 16,38 / 38,91 / 52,91 / 50,44 / 56,78 |
| U4[LP] L[V3-8192] | 16,70 / 39,21 / 53,34 / 50,71 / 57,02 |
| L[V0] k=1 (check) | 13,60 / 28,64 / 37,82 / 40,39 / 46,03 |

KTC:

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| L[V3-8192] - LP-G | +1,32 [+0,64; +1,84] | +7,26 [+6,52; +7,92] | +4,91 [+4,28; +5,88] | +6,86 [+6,33; +7,29] | +6,01 [+5,62; +6,33] |
| L[V3-8192] - L[V0] | +3,01 [+2,50; +3,61] | +10,50 [+9,77; +11,08] | +14,78 [+14,07; +15,78] | +10,27 [+9,81; +10,67] | +10,79 [+10,35; +11,11] |
| S[LP] L[V3-8192] - S[LP] L[V0] | +0,91 [+0,61; +1,36] | +5,46 [+5,02; +5,95] | +5,17 [+4,60; +5,82] | +4,97 [+4,64; +5,28] | +4,55 [+4,29; +4,78] |
| U4 L[V3-8192] - S L[V3-8192] | -0,12 [-0,33; +0,11] | +0,03 [-0,24; +0,31] | +0,03 [-0,33; +0,32] | -0,14 [-0,28; -0,00] | -0,10 [-0,21; -0,00] |

mAP theo số lớp trong ảnh (số ảnh: 1: 848, 2: 835, 3-4: 2068, 5+: 6249):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 45,83 | 30,94 | 32,29 | 43,24 |
| L[V3-8192] | 38,14 | 28,45 | 34,17 | 49,78 |
| S[LP] L[V3-8192] | 41,32 | 29,88 | 35,06 | 49,89 |

Chọn trên phần giữ lại:

| Đầu | eps | k | mAP holdout | eps ở biên lưới | α (S) | α (S[LP]) | b (U4) | b (U4[LP]) |
|---|---|---|---|---|---|---|---|---|
| L[V0] | 1e-07 | 1 | 45,07 | có | 1 | 0.5 | -0.25 | -0.5 |
| L[V2] | 0.0001 | 1 | 52,30 | không | 2 | 1.5 | 0.25 | 0 |
| L[V3-8192] | 1e-07 | 1 | 56,23 | có | 10 | 3 | 0.75 | 0.5 |

G: λ 0.01 (Run 3). LP-G: cấu hình P3 (lr 0.0003, 210 epoch), huấn luyện lại.

Kiểm tra: L[V0] k = 1 (eps 1e-07) − L Run 3: lệch tối đa 0.0014 (5 nhóm); G − G Run 3: 0.0e+00; LP-G − P3: 0.0e+00; Run 3 dựng lại: 7.1e-15; cos nhỏ nhất CLS chạy lại / Run 3: 0.9999999. Số lớp được đánh giá: 305.

Thời gian và bộ nhớ (T4):

- Lượt 1 (2 GPU): p1:g0: 1457 s (10000 ảnh; backbone 1184, V2 7, RP 8192 264), GPU tối đa 3.40 GB, accumulator 0.87 GB; p1:g1: 1507 s (10000 ảnh; backbone 1236, V2 7, RP 8192 263), GPU tối đa 3.40 GB, accumulator 0.87 GB.
- Giải đầu: fit|V0+V2 0.3 s; fit|V3 15.1 s; all|V0+V2 0.1 s; all|V3 15.2 s.
- Lượt 2 + 3 (một lượt backbone qua phần giữ lại + tập đánh giá): sc:g0: 791 s (7000 ảnh; backbone 579, V0 23, V2 29, RP 8192 159), GPU tối đa 2.46 GB; sc:g1: 1060 s (7000 ảnh; backbone 845, V0 22, V2 29, RP 8192 163), GPU tối đa 2.46 GB.
- Cả notebook: 3506 s; RAM CPU tối đa 12.4 GB.

## Sai lệch so với prompt

1. **L[V0] ở COCO** không tích luỹ riêng: đầu được dựng từ thống kê 768 chiều qua cơ sở PCA-256 của full run (Pᵀ S P, Pᵀ μ). Về toán học là một; dòng kiểm tra V0 − full run ở trên cho thấy trùng.
2. **Incremental B0-C10 và B40-C10 cho cùng một mô hình:** cả hai cộng thống kê của 8 nhóm xuất hiện lần đầu (nhóm theo task của B0-C10) theo cùng thứ tự; task đầu của B40-C10 là nhóm 0–3. Phép so với mô hình batch (tích luỹ theo batch trên mọi ảnh) vì vậy chỉ đo sai số do thứ tự cộng.
3. **LP-G được huấn luyện lại** với cấu hình đã chọn (Run 5 cho COCO, P3 cho O365) chứ không nạp lại điểm. Kết quả trùng điểm đã lưu (dòng kiểm tra).
4. **Hợp S, U4, S[LP], U4[LP]:** z chuẩn hoá và α, b chọn trên điểm phần giữ lại của các mô hình chỉ khớp trên phần học; chấm test bằng các mô hình khớp lại.
5. **Account:** phần A chạy trên emmdua (DINOv2-B) và pmaiiiii (DINOv3-B), lượt 1 chia thành notebook theo phần rồi một notebook merge; phần B chạy trên nlnk1607 (DINOv2-B) và dyhngg (DINOv3-B).
6. **O365 DINOv2-B, L[V0]:** phần giữ lại chọn k = 3 (eps 0.001); phép kiểm tra tái tạo Run 3 dùng k = 1 vì L của Run 3 dùng k = 1.
7. **eps ở biên lưới (O365, DINOv3-B):** L[V0] (eps 1e-07), L[V3-8192] (eps 1e-07); giữ nguyên lựa chọn trên phần giữ lại.
