# KẾT QUẢ RUN 12: probe có huấn luyện khi học tuần tự (mức 18k)

**Đây là mốc học tuần tự thô, không phải phương pháp học liên tục:** không bộ nhớ đệm, không chưng cất, không nhãn giả.

Mức 18k của Run 10, hai backbone, giao thức không khớp lại như Run 10. Học từ feature và patch đã lưu của Run 10 (không chạy lại backbone cho phần học); test-C chấm bằng một lượt backbone như Run 10. mAP (%) trên test-C; khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần.

Notebook: `kaggle/run10/r12.py`, `r12_worker.py`. Đầu ra: `kaggle/run10/out/mlcil-run12-{dino,dinov3b}/`.

## Dự đoán (nhóm all, sau task cuối)

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| S1: \|L[RP 8192]-dedup − L gộp\| ≤ 0,05, cả hai giao thức | ĐÚNG (B40-C10 +0.0e+00; B0-C10 +0.0e+00) | ĐÚNG (B40-C10 +0.0e+00; B0-C10 +7.6e-05) |
| S2: B0-C10, AP Seq-B − AP gộp ≤ −5,0 | ĐÚNG (-61,82) | ĐÚNG (-60,53) |
| S3: B0-C10, LP-G Seq-B − LP-G gộp ≤ −3,0 | ĐÚNG (-73,48) | ĐÚNG (-72,53) |
| S4: B0-C10, L-dedup − AP tuần tự tốt hơn (Seq-A, Seq-B) ≥ +2,0 | ĐÚNG (+33,92; AP tuần tự tốt hơn = 52,90) | ĐÚNG (+33,92; AP tuần tự tốt hơn = 50,49) |
| B40-C10 (chỉ báo số): LP-G Seq-A / AP Seq-A / L naive, nhóm all | 47,33 / 53,71 / 85,91 | 45,73 / 56,08 / 83,32 |

## DINOv2-B

Cấu hình học gộp của Run 10 được dùng (không dò lại): LP-G lr 0.001, wd 0, 90 epoch; AP lr 0.0003, 6 epoch; L eps 1e-05, k = 1; G λ 0.001.

Số ảnh mỗi task (đếm lặp / bỏ đếm lặp):

- B40-C10: 10626/10626, 8924/2391, 3321/430, 2988/189, 3804/689
- B0-C10: 3250/3250, 4935/3932, 4874/2210, 3072/1234, 8924/2391, 3321/430, 2988/189, 3804/689

### Sau task cuối

test-C, theo thứ tự small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| LP-G (gộp) | 35,51 / 68,13 / 84,58 / 70,30 / 81,12 |
| AP (gộp) | 48,46 / 79,80 / 86,92 / 80,09 / 87,45 |
| L (gộp) | 44,34 / 78,86 / 84,69 / 79,79 / 86,82 |
| G (gộp) | 35,35 / 67,83 / 83,36 / 70,10 / 80,96 |
| LP-G B40-C10 Seq-A | 16,27 / 35,45 / 48,34 / 37,89 / 47,33 |
| LP-G B40-C10 Seq-B | 1,49 / 2,22 / 4,50 / 3,48 / 6,39 |
| AP B40-C10 Seq-A | 22,61 / 41,71 / 52,86 / 40,74 / 53,71 |
| AP B40-C10 Seq-B | 11,66 / 20,39 / 23,90 / 22,32 / 27,39 |
| L B40-C10 dedup | 44,34 / 78,86 / 84,69 / 79,79 / 86,82 |
| L B40-C10 naive | 39,89 / 76,60 / 87,03 / 77,65 / 85,91 |
| G B40-C10 dedup | 35,35 / 67,83 / 83,36 / 70,10 / 80,96 |
| G B40-C10 naive | 32,10 / 64,69 / 85,01 / 67,41 / 79,53 |
| LP-G B0-C10 Seq-A | 7,64 / 14,52 / 24,75 / 19,06 / 28,71 |
| LP-G B0-C10 Seq-B | 2,23 / 2,94 / 4,81 / 4,48 / 7,64 |
| AP B0-C10 Seq-A | 22,41 / 41,52 / 54,02 / 40,63 / 52,90 |
| AP B0-C10 Seq-B | 11,28 / 19,01 / 22,78 / 21,11 / 25,63 |
| L B0-C10 dedup | 44,34 / 78,86 / 84,69 / 79,79 / 86,82 |
| L B0-C10 naive | 38,73 / 75,40 / 86,11 / 76,68 / 85,32 |
| G B0-C10 dedup | 35,35 / 67,83 / 83,36 / 70,10 / 80,96 |
| G B0-C10 naive | 31,39 / 63,58 / 84,25 / 66,50 / 78,97 |

Hiệu so với bản học gộp của chính nó (KTC 95 %):

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| LP-G B40-C10 Seq-A − LP-G (gộp) | -19,24 [-21,24; -18,30] | -32,68 [-33,47; -31,84] | -36,24 [-37,40; -35,09] | -32,41 [-33,12; -31,74] | -33,80 [-34,22; -33,36] |
| LP-G B40-C10 Seq-B − LP-G (gộp) | -34,02 [-36,98; -32,93] | -65,90 [-67,20; -64,61] | -80,08 [-81,50; -78,68] | -66,82 [-67,95; -65,79] | -74,74 [-75,36; -74,09] |
| AP B40-C10 Seq-A − AP (gộp) | -25,86 [-28,23; -24,59] | -38,09 [-39,34; -36,80] | -34,06 [-35,36; -32,32] | -39,35 [-40,27; -38,23] | -33,75 [-34,32; -33,12] |
| AP B40-C10 Seq-B − AP (gộp) | -36,80 [-39,57; -35,37] | -59,41 [-60,52; -58,18] | -63,02 [-64,35; -61,48] | -57,77 [-58,72; -56,72] | -60,07 [-60,60; -59,40] |
| L B40-C10 dedup − L (gộp) | -0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] |
| L B40-C10 naive − L (gộp) | -4,44 [-5,59; -3,64] | -2,25 [-2,62; -1,87] | +2,34 [1,81; 2,91] | -2,14 [-2,40; -1,87] | -0,91 [-1,02; -0,79] |
| G B40-C10 dedup − G (gộp) | +0,00 [-0,00; 0,00] | +0,00 [0,00; 0,00] | +0,00 [0,00; 0,00] | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] |
| G B40-C10 naive − G (gộp) | -3,25 [-4,05; -2,81] | -3,13 [-3,51; -2,72] | +1,65 [1,15; 2,12] | -2,69 [-3,02; -2,38] | -1,44 [-1,59; -1,29] |
| LP-G B0-C10 Seq-A − LP-G (gộp) | -27,87 [-30,61; -26,79] | -53,61 [-54,83; -52,28] | -59,83 [-61,00; -58,41] | -51,24 [-52,23; -50,23] | -52,41 [-53,18; -51,42] |
| LP-G B0-C10 Seq-B − LP-G (gộp) | -33,27 [-36,31; -32,21] | -65,19 [-66,51; -63,89] | -79,77 [-81,22; -78,36] | -65,83 [-66,93; -64,75] | -73,48 [-74,13; -72,81] |
| AP B0-C10 Seq-A − AP (gộp) | -26,05 [-28,43; -24,62] | -38,28 [-39,46; -37,00] | -32,90 [-34,52; -31,12] | -39,47 [-40,45; -38,36] | -34,55 [-35,06; -33,90] |
| AP B0-C10 Seq-B − AP (gộp) | -37,18 [-39,89; -36,00] | -60,80 [-61,91; -59,77] | -64,14 [-65,45; -62,60] | -58,98 [-59,98; -57,99] | -61,82 [-62,35; -61,19] |
| L B0-C10 dedup − L (gộp) | -0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] |
| L B0-C10 naive − L (gộp) | -5,60 [-6,83; -4,73] | -3,46 [-3,85; -3,00] | +1,42 [0,79; 1,95] | -3,11 [-3,42; -2,81] | -1,51 [-1,64; -1,36] |
| G B0-C10 dedup − G (gộp) | +0,00 [-0,00; 0,00] | +0,00 [0,00; 0,00] | +0,00 [0,00; 0,00] | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] |
| G B0-C10 naive − G (gộp) | -3,95 [-4,83; -3,44] | -4,25 [-4,67; -3,76] | +0,89 [0,42; 1,33] | -3,60 [-3,98; -3,25] | -1,99 [-2,16; -1,83] |

### Tách theo lớp (nhóm all, sau task cuối)

Lớp task đầu: B40-C10 là lớp 0–39, B0-C10 là lớp 0–9. Lớp task cuối: lớp 70–79.

| Phương pháp | lớp task đầu | lớp task cuối |
|---|---|---|
| LP-G (gộp) [B40-C10] | 81,27 | 83,19 |
| AP (gộp) [B40-C10] | 87,50 | 90,54 |
| L (gộp) [B40-C10] | 87,48 | 89,53 |
| G (gộp) [B40-C10] | 81,27 | 83,28 |
| LP-G B40-C10 Seq-A | 79,59 | 14,31 |
| LP-G B40-C10 Seq-B | 5,70 | 14,31 |
| AP B40-C10 Seq-A | 42,63 | 84,70 |
| AP B40-C10 Seq-B | 8,62 | 84,53 |
| L B40-C10 dedup | 87,48 | 89,53 |
| L B40-C10 naive | 86,57 | 88,28 |
| G B40-C10 dedup | 81,27 | 83,28 |
| G B40-C10 naive | 79,45 | 81,96 |
| LP-G (gộp) [B0-C10] | 83,09 | 83,19 |
| AP (gộp) [B0-C10] | 89,78 | 90,54 |
| L (gộp) [B0-C10] | 89,71 | 89,53 |
| G (gộp) [B0-C10] | 82,84 | 83,28 |
| LP-G B0-C10 Seq-A | 75,04 | 21,07 |
| LP-G B0-C10 Seq-B | 13,78 | 21,07 |
| AP B0-C10 Seq-A | 32,06 | 85,05 |
| AP B0-C10 Seq-B | 5,47 | 84,19 |
| L B0-C10 dedup | 89,71 | 89,53 |
| L B0-C10 naive | 88,41 | 87,87 |
| G B0-C10 dedup | 82,84 | 83,28 |
| G B0-C10 naive | 81,55 | 81,36 |

### Đường cong (mAP trên các lớp đã gặp, sau mỗi task, nhóm all)

B40-C10:

| Phương pháp | t1 | t2 | t3 | t4 | t5 |
|---|---|---|---|---|---|
| LP-G B40-C10 Seq-A | 79,59 | 68,81 | 58,91 | 52,04 | 47,33 |
| LP-G B40-C10 Seq-B | 79,59 | 9,44 | 7,97 | 6,19 | 6,39 |
| AP B40-C10 Seq-A | 86,55 | 69,98 | 65,73 | 57,22 | 53,71 |
| AP B40-C10 Seq-B | 86,77 | 44,13 | 38,96 | 30,85 | 27,39 |
| L B40-C10 dedup | 85,80 | 87,55 | 87,81 | 86,42 | 86,82 |
| L B40-C10 naive | 85,80 | 86,19 | 86,55 | 85,15 | 85,91 |
| G B40-C10 dedup | 79,81 | 81,44 | 81,84 | 80,58 | 80,96 |
| G B40-C10 naive | 79,81 | 80,06 | 80,39 | 79,07 | 79,53 |

B0-C10:

| Phương pháp | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 |
|---|---|---|---|---|---|---|---|---|
| LP-G B0-C10 Seq-A | 75,04 | 51,06 | 42,40 | 35,67 | 34,47 | 31,49 | 29,81 | 28,71 |
| LP-G B0-C10 Seq-B | 75,04 | 20,41 | 14,74 | 9,11 | 10,69 | 9,26 | 7,83 | 7,64 |
| AP B0-C10 Seq-A | 84,72 | 77,72 | 67,82 | 59,40 | 53,15 | 54,99 | 51,23 | 52,90 |
| AP B0-C10 Seq-B | 84,43 | 58,31 | 39,03 | 35,10 | 26,44 | 29,08 | 27,71 | 25,63 |
| L B0-C10 dedup | 77,73 | 82,77 | 85,34 | 85,80 | 87,55 | 87,81 | 86,42 | 86,82 |
| L B0-C10 naive | 77,73 | 79,98 | 81,72 | 82,04 | 84,65 | 85,62 | 84,38 | 85,32 |
| G B0-C10 dedup | 64,54 | 76,05 | 79,28 | 79,81 | 81,44 | 81,84 | 80,58 | 80,96 |
| G B0-C10 naive | 64,54 | 73,67 | 75,81 | 76,45 | 78,66 | 79,40 | 78,25 | 78,97 |

### L-dedup: lệch trọng số so với bản học gộp

| Giao thức | lệch tương đối lớn nhất | lệch tuyệt đối lớn nhất |
|---|---|---|
| B40-C10 | 3.31e-05 | 1.45e-06 |
| B0-C10 | 2.68e-05 | 1.17e-06 |

Kiểm tra: L gộp dựng lại trong notebook − số test-C của Run 10 = 0.0e+00 (cả năm nhóm); L-dedup sau task cuối − L gộp dựng lại, nhóm all: B40-C10 0.0e+00, B0-C10 0.0e+00; cos nhỏ nhất giữa CLS test-C chạy lại và CLS đã lưu = 0.9999999.

Thời gian (giây, T4): G 8; LP-G 58; L 4221; AP 670; chấm test-C 491; báo cáo và bootstrap 1087.

## DINOv3-B

Cấu hình học gộp của Run 10 được dùng (không dò lại): LP-G lr 0.001, wd 0, 80 epoch; AP lr 0.0001, 12 epoch; L eps 0.01, k = 1; G λ 0.001.

Số ảnh mỗi task (đếm lặp / bỏ đếm lặp):

- B40-C10: 10572/10572, 8841/2413, 3367/445, 2983/195, 3780/701
- B0-C10: 3293/3293, 4906/3859, 4927/2219, 3050/1201, 8841/2413, 3367/445, 2983/195, 3780/701

### Sau task cuối

test-C, theo thứ tự small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| LP-G (gộp) | 33,85 / 65,55 / 82,87 / 68,43 / 80,26 |
| AP (gộp) | 45,47 / 77,21 / 84,79 / 77,76 / 85,98 |
| L (gộp) | 39,06 / 75,39 / 82,74 / 76,24 / 84,41 |
| G (gộp) | 34,67 / 65,32 / 81,60 / 68,35 / 80,02 |
| LP-G B40-C10 Seq-A | 15,41 / 33,26 / 47,55 / 35,60 / 45,73 |
| LP-G B40-C10 Seq-B | 1,18 / 2,19 / 5,44 / 3,18 / 6,47 |
| AP B40-C10 Seq-A | 21,01 / 43,99 / 58,51 / 42,66 / 56,08 |
| AP B40-C10 Seq-B | 10,73 / 21,19 / 25,84 / 22,85 / 29,81 |
| L B40-C10 dedup | 39,06 / 75,39 / 82,74 / 76,24 / 84,41 |
| L B40-C10 naive | 35,55 / 72,54 / 85,23 / 73,79 / 83,32 |
| G B40-C10 dedup | 34,67 / 65,32 / 81,60 / 68,35 / 80,02 |
| G B40-C10 naive | 30,97 / 61,72 / 83,45 / 64,84 / 78,40 |
| LP-G B0-C10 Seq-A | 7,24 / 13,19 / 24,01 / 17,81 / 28,03 |
| LP-G B0-C10 Seq-B | 1,75 / 2,52 / 5,30 / 4,30 / 7,73 |
| AP B0-C10 Seq-A | 18,75 / 38,07 / 51,46 / 37,23 / 50,49 |
| AP B0-C10 Seq-B | 9,90 / 18,48 / 21,90 / 19,94 / 25,45 |
| L B0-C10 dedup | 39,06 / 75,39 / 82,74 / 76,24 / 84,41 |
| L B0-C10 naive | 34,76 / 71,08 / 84,61 / 72,69 / 82,69 |
| G B0-C10 dedup | 34,67 / 65,32 / 81,60 / 68,35 / 80,02 |
| G B0-C10 naive | 30,30 / 60,41 / 82,79 / 63,66 / 77,74 |

Hiệu so với bản học gộp của chính nó (KTC 95 %):

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| LP-G B40-C10 Seq-A − LP-G (gộp) | -18,44 [-20,77; -17,78] | -32,29 [-33,16; -31,43] | -35,32 [-36,64; -34,28] | -32,83 [-33,52; -32,13] | -34,53 [-34,94; -34,06] |
| LP-G B40-C10 Seq-B − LP-G (gộp) | -32,67 [-35,50; -31,70] | -63,35 [-64,81; -62,15] | -77,43 [-78,95; -76,11] | -65,25 [-66,40; -64,14] | -73,79 [-74,37; -73,12] |
| AP B40-C10 Seq-A − AP (gộp) | -24,46 [-26,39; -22,53] | -33,22 [-34,40; -31,97] | -26,28 [-27,80; -24,68] | -35,10 [-36,04; -34,10] | -29,90 [-30,44; -29,28] |
| AP B40-C10 Seq-B − AP (gộp) | -34,75 [-37,04; -32,92] | -56,01 [-57,02; -54,65] | -58,95 [-60,30; -57,24] | -54,91 [-55,86; -53,83] | -56,17 [-56,68; -55,38] |
| L B40-C10 dedup − L (gộp) | +0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] |
| L B40-C10 naive − L (gộp) | -3,51 [-4,18; -2,90] | -2,84 [-3,25; -2,45] | +2,49 [2,02; 2,97] | -2,45 [-2,72; -2,12] | -1,09 [-1,23; -0,95] |
| G B40-C10 dedup − G (gộp) | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] |
| G B40-C10 naive − G (gộp) | -3,70 [-4,56; -2,53] | -3,60 [-3,97; -3,20] | +1,85 [1,35; 2,36] | -3,51 [-3,91; -3,13] | -1,62 [-1,77; -1,48] |
| LP-G B0-C10 Seq-A − LP-G (gộp) | -26,60 [-29,26; -25,57] | -52,36 [-53,61; -51,06] | -58,86 [-60,29; -57,44] | -50,62 [-51,62; -49,58] | -52,23 [-53,02; -51,25] |
| LP-G B0-C10 Seq-B − LP-G (gộp) | -32,10 [-34,94; -31,09] | -63,03 [-64,44; -61,84] | -77,57 [-78,99; -76,25] | -64,12 [-65,26; -63,03] | -72,53 [-73,14; -71,88] |
| AP B0-C10 Seq-A − AP (gộp) | -26,72 [-28,68; -24,74] | -39,14 [-40,22; -37,85] | -33,33 [-34,84; -31,84] | -40,53 [-41,54; -39,42] | -35,49 [-35,99; -34,86] |
| AP B0-C10 Seq-B − AP (gộp) | -35,57 [-37,99; -33,73] | -58,72 [-59,82; -57,48] | -62,89 [-64,41; -61,20] | -57,82 [-58,82; -56,65] | -60,53 [-61,06; -59,79] |
| L B0-C10 dedup − L (gộp) | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,01] | -0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] |
| L B0-C10 naive − L (gộp) | -4,30 [-5,13; -3,68] | -4,31 [-4,82; -3,79] | +1,87 [1,37; 2,36] | -3,55 [-3,88; -3,17] | -1,72 [-1,88; -1,56] |
| G B0-C10 dedup − G (gộp) | +0,00 [-0,00; 0,00] | +0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] | -0,00 [-0,00; 0,00] |
| G B0-C10 naive − G (gộp) | -4,37 [-5,30; -3,16] | -4,92 [-5,32; -4,41] | +1,18 [0,68; 1,78] | -4,69 [-5,16; -4,23] | -2,28 [-2,45; -2,11] |

### Tách theo lớp (nhóm all, sau task cuối)

Lớp task đầu: B40-C10 là lớp 0–39, B0-C10 là lớp 0–9. Lớp task cuối: lớp 70–79.

| Phương pháp | lớp task đầu | lớp task cuối |
|---|---|---|
| LP-G (gộp) [B40-C10] | 80,37 | 82,72 |
| AP (gộp) [B40-C10] | 86,17 | 88,66 |
| L (gộp) [B40-C10] | 84,76 | 87,38 |
| G (gộp) [B40-C10] | 80,16 | 82,66 |
| LP-G B40-C10 Seq-A | 78,57 | 16,00 |
| LP-G B40-C10 Seq-B | 5,61 | 16,00 |
| AP B40-C10 Seq-A | 48,38 | 83,00 |
| AP B40-C10 Seq-B | 13,41 | 83,26 |
| L B40-C10 dedup | 84,76 | 87,38 |
| L B40-C10 naive | 83,62 | 86,11 |
| G B40-C10 dedup | 80,16 | 82,66 |
| G B40-C10 naive | 78,23 | 81,29 |
| LP-G (gộp) [B0-C10] | 81,96 | 82,72 |
| AP (gộp) [B0-C10] | 88,61 | 88,66 |
| L (gộp) [B0-C10] | 86,87 | 87,38 |
| G (gộp) [B0-C10] | 81,47 | 82,66 |
| LP-G B0-C10 Seq-A | 73,13 | 20,70 |
| LP-G B0-C10 Seq-B | 14,29 | 20,70 |
| AP B0-C10 Seq-A | 33,85 | 82,01 |
| AP B0-C10 Seq-B | 6,37 | 82,99 |
| L B0-C10 dedup | 86,87 | 87,38 |
| L B0-C10 naive | 85,82 | 85,66 |
| G B0-C10 dedup | 81,47 | 82,66 |
| G B0-C10 naive | 80,15 | 80,57 |

### Đường cong (mAP trên các lớp đã gặp, sau mỗi task, nhóm all)

B40-C10:

| Phương pháp | t1 | t2 | t3 | t4 | t5 |
|---|---|---|---|---|---|
| LP-G B40-C10 Seq-A | 78,57 | 66,50 | 56,78 | 49,98 | 45,73 |
| LP-G B40-C10 Seq-B | 78,57 | 7,95 | 7,73 | 5,98 | 6,47 |
| AP B40-C10 Seq-A | 85,48 | 66,21 | 64,75 | 56,81 | 56,08 |
| AP B40-C10 Seq-B | 86,10 | 45,97 | 46,14 | 35,15 | 29,81 |
| L B40-C10 dedup | 83,30 | 84,97 | 85,20 | 83,89 | 84,41 |
| L B40-C10 naive | 83,30 | 83,26 | 83,76 | 82,46 | 83,32 |
| G B40-C10 dedup | 78,94 | 80,13 | 80,58 | 79,53 | 80,02 |
| G B40-C10 naive | 78,94 | 78,61 | 78,93 | 77,82 | 78,40 |

B0-C10:

| Phương pháp | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 |
|---|---|---|---|---|---|---|---|---|
| LP-G B0-C10 Seq-A | 73,13 | 49,32 | 40,79 | 35,39 | 33,50 | 30,58 | 29,08 | 28,03 |
| LP-G B0-C10 Seq-B | 73,13 | 21,27 | 14,30 | 10,65 | 10,30 | 9,29 | 7,77 | 7,73 |
| AP B0-C10 Seq-A | 80,97 | 73,81 | 65,89 | 61,02 | 53,57 | 52,91 | 49,39 | 50,49 |
| AP B0-C10 Seq-B | 80,67 | 55,93 | 38,68 | 36,94 | 26,34 | 30,43 | 26,79 | 25,45 |
| L B0-C10 dedup | 75,89 | 81,24 | 83,76 | 83,30 | 84,97 | 85,20 | 83,89 | 84,41 |
| L B0-C10 naive | 75,89 | 78,55 | 80,09 | 79,39 | 81,53 | 82,72 | 81,62 | 82,69 |
| G B0-C10 dedup | 64,87 | 75,83 | 78,76 | 78,94 | 80,13 | 80,58 | 79,53 | 80,02 |
| G B0-C10 naive | 64,87 | 73,25 | 74,94 | 75,21 | 77,02 | 77,81 | 76,92 | 77,74 |

### L-dedup: lệch trọng số so với bản học gộp

| Giao thức | lệch tương đối lớn nhất | lệch tuyệt đối lớn nhất |
|---|---|---|
| B40-C10 | 2.98e-04 | 5.28e-05 |
| B0-C10 | 2.50e-04 | 4.42e-05 |

Kiểm tra: L gộp dựng lại trong notebook − số test-C của Run 10 = 0.0e+00 (cả năm nhóm); L-dedup sau task cuối − L gộp dựng lại, nhóm all: B40-C10 0.0e+00, B0-C10 7.6e-05; cos nhỏ nhất giữa CLS test-C chạy lại và CLS đã lưu = 0.9999999.

Thời gian (giây, T4): G 8; LP-G 56; L 4624; AP 794; chấm test-C 852; báo cáo và bootstrap 1087.

## Sai lệch so với prompt

1. **Ảnh của task** là ảnh trong phần học (không thuộc phần giữ lại) của mức 18k có chứa ít nhất một lớp của task, vì giao thức không khớp lại của Run 10 chỉ học trên phần này. Bản học gộp dùng đúng tập ảnh này.
2. **Mỗi task** huấn luyện đúng số epoch đã chọn ở bản gộp, với optimiser mới (AdamW) và lịch lr của bản gộp chạy lại từ đầu: LP-G dùng cosine trên ngân sách 300 epoch, dừng ở epoch đã chọn; AP dùng warmup 2 epoch rồi cosine trên 30 epoch, dừng ở epoch đã chọn; trọng số tiếp tục từ task trước. Prompt không nói rõ optimiser và lịch lr có đặt lại theo task hay không.
3. **Seq-B ở task đầu** có cùng mất mát với Seq-A (chưa có lớp nào gặp trước). LP-G cho cùng một điểm t1. AP Seq-A và Seq-B được huấn luyện song song trên cùng các batch, cùng seed, nhưng điểm t1 vẫn khác nhau do tính toán GPU (AMP) không tất định: DINOv2-B B40-C10: Seq-A 86,55, Seq-B 86,77; DINOv2-B B0-C10: Seq-A 84,72, Seq-B 84,43; DINOv3-B B40-C10: Seq-A 85,48, Seq-B 86,10; DINOv3-B B0-C10: Seq-A 80,97, Seq-B 80,67.
4. **Bỏ đếm lặp (dedup) và đếm lặp (naive)** chỉ khác ở thống kê không nhãn (trung bình và Gram của feature/patch): dedup tính mỗi ảnh một lần, ở task đầu tiên nó xuất hiện; naive tính lại ảnh ở mọi task có chứa lớp của task đó. Tổng dương theo lớp (μ_c+ của L, XᵀY của G) học từ ảnh của task chứa lớp đó với nhãn của task, nên mỗi cặp (ảnh, lớp dương) được tính đúng một lần ở cả hai bản. Lớp chưa gặp có trọng số L bằng 0.
5. **Mốc học gộp** của LP-G, AP, L, G là điểm test-C đã lưu của Run 10. L gộp được dựng lại trong notebook và trùng Run 10 (dòng kiểm tra).
6. **DINOv3-B:** lr của AP ở bản gộp Run 10 (1e-4) nằm ở biên lưới; giữ nguyên vì prompt cấm dò lại.
7. **Đường cong** chỉ có cho các bản tuần tự; mốc gộp chỉ có một điểm (sau khi học hết).
8. **Tách theo lớp** dùng mAP nhóm all trên các lớp tương ứng.
9. **Chuẩn hoá feature của LP-G tuần tự** dùng trung bình và độ lệch chuẩn của ảnh task 1 (không thấy dữ liệu tương lai), giữ cố định qua các task. Bản LP-G gộp của Run 10 chuẩn hoá bằng toàn bộ phần học.

<!-- r12s:start -->

## Bổ sung: S = z(G tăng dần) + α·z(L[RP 8192] tăng dần)

G và L[RP 8192] tăng dần của Run 12 (sau task cuối, mức 18k, hai giao thức; dedup = bỏ đếm lặp, naive = có đếm lặp) được học lại đúng như Run 12 từ feature và patch đã lưu của Run 10 (không chạy backbone để học), chấm phần giữ lại của mức 18k; test-C chấm bằng một lượt backbone chỉ để kiểm tra với điểm đã lưu của Run 12. S = z(G) + α·z(L), thống kê z (trung bình, độ lệch chuẩn theo lớp) trên phần giữ lại như Run 8 / Run 10 S; (a) α chọn trên phần giữ lại (lưới 0–20 như Run 10 S); (b) α cố định = 5 (α của S học gộp Run 10, cả hai backbone). S trên test-C tính từ điểm đã lưu của Run 12. S học gộp = S của Run 10 (87,09 / 84,72). mAP (%) trên test-C.

Notebook: `kaggle/run12/r12s.py`, `r12s_worker.py`, `make_r12s.py`. Đầu ra: `kaggle/run12/out/mlcil-run12s-{dino,dinov3b}/` (điểm phần giữ lại và test-C của G, L; trọng số sau task cuối; thống kê z; α; điểm S). Báo cáo: `kaggle/run12/r12s_report.py`.

### Dự đoán

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| \|S dedup − S học gộp\| ≤ 0,05 (nhóm all; S dedup bản (a)), cả hai giao thức | ĐÚNG (B40-C10 -7.6e-06; B0-C10 +6.1e-05) | ĐÚNG (B40-C10 +1.9e-04; B0-C10 +7.6e-05) |

### DINOv2-B

Kiểm tra bắt buộc (điểm test-C tính lại − điểm đã lưu của Run 12; ngưỡng: lệch điểm tối đa 1e-3, lệch mAP all tối đa 0,01):

| Đầu | lệch điểm tối đa | lệch mAP all | Đạt |
|---|---|---|---|
| G B40-C10 dedup | 1.1e-07 | +0.0e+00 | có |
| G B40-C10 naive | 5.8e-08 | +0.0e+00 | có |
| G B0-C10 dedup | 1.1e-07 | +0.0e+00 | có |
| G B0-C10 naive | 5.8e-08 | +0.0e+00 | có |
| L B40-C10 dedup | 4.9e-04 | +0.0e+00 | có |
| L B40-C10 naive | 7.3e-04 | -2.3e-05 | có |
| L B0-C10 dedup | 5.0e-04 | +0.0e+00 | có |
| L B0-C10 naive | 7.0e-04 | +1.5e-05 | có |

cos nhỏ nhất giữa CLS test-C chạy lại và CLS đã lưu: 0.9999999. mAP phần giữ lại của bản dedup − bản gộp Run 10: B40-C10: G +5.3e-08, L -3.7e-05; B0-C10: G +5.3e-08, L +2.4e-07. Trạng thái: OK.

S học gộp (Run 10, α = 5): 87,09.

Nhóm all (hiệu so với S học gộp; α):

| Giao thức | Bản | (a) α chọn trên phần giữ lại | α (a) | (b) α = 5 |
|---|---|---|---|---|
| B40-C10 | dedup | 87,09 (−0,00) | 5 (không đổi so với 5) | 87,09 (−0,00) |
| B40-C10 | naive | 86,13 (−0,96) | 5 (không đổi so với 5) | 86,13 (−0,96) |
| B0-C10 | dedup | 87,09 (+0,00) | 5 (không đổi so với 5) | 87,09 (+0,00) |
| B0-C10 | naive | 85,59 (−1,51) | 5 (không đổi so với 5) | 85,59 (−1,51) |

S tính từ điểm test-C của lượt này − S tính từ điểm đã lưu của Run 12 (nhóm all): B40-C10 dedup: (a) +5.3e-05, (b) +5.3e-05; B40-C10 naive: (a) +1.5e-05, (b) +1.5e-05; B0-C10 dedup: (a) -2.3e-05, (b) -2.3e-05; B0-C10 naive: (a) +3.8e-05, (b) +3.8e-05.

Năm nhóm diện tích (small / medium / large / not_largest / all):

| S | mAP |
|---|---|
| S học gộp (Run 10) | 44,17 / 78,88 / 86,11 / 79,88 / 87,09 |
| Sa B40-C10 dedup | 44,17 / 78,88 / 86,11 / 79,88 / 87,09 |
| Sb B40-C10 dedup | 44,17 / 78,88 / 86,11 / 79,88 / 87,09 |
| Sa B40-C10 naive | 39,96 / 76,57 / 88,12 / 77,79 / 86,13 |
| Sb B40-C10 naive | 39,96 / 76,57 / 88,12 / 77,79 / 86,13 |
| Sa B0-C10 dedup | 44,17 / 78,88 / 86,11 / 79,88 / 87,09 |
| Sb B0-C10 dedup | 44,17 / 78,88 / 86,11 / 79,88 / 87,09 |
| Sa B0-C10 naive | 39,00 / 75,50 / 87,13 / 76,85 / 85,59 |
| Sb B0-C10 naive | 39,00 / 75,50 / 87,13 / 76,85 / 85,59 |

Theo số lớp (1 / 2 / 3–4 / 5+), S tăng dần bản dedup:

| S | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| S học gộp (Run 10) | 71,52 | 75,16 | 78,54 | 67,23 |
| Sa B40-C10 dedup | 71,52 (+0,00) | 75,16 (+0,00) | 78,54 (−0,00) | 67,23 (+0,00) |
| Sb B40-C10 dedup | 71,52 (+0,00) | 75,16 (+0,00) | 78,54 (−0,00) | 67,23 (+0,00) |
| Sa B0-C10 dedup | 71,52 (+0,00) | 75,16 (+0,00) | 78,54 (−0,00) | 67,23 (+0,00) |
| Sb B0-C10 dedup | 71,52 (+0,00) | 75,16 (+0,00) | 78,54 (−0,00) | 67,23 (+0,00) |

(Số trong ngoặc: hiệu so với S học gộp. S học gộp theo số lớp tính lại ở đây, lệch so với `results/run10_count_s.json` tối đa 0.0e+00.)

Đường mAP phần giữ lại theo α (bản (a)):

| Giao thức, bản | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B40-C10 dedup | 80,88 | 82,32 | 83,76 | 85,20 | 85,98 | 86,44 | 86,89 | 87,11 | 87,29 | 87,38 | 87,29 | 87,23 |
| B40-C10 naive | 79,22 | 80,77 | 82,34 | 83,89 | 84,77 | 85,24 | 85,73 | 85,97 | 86,17 | 86,24 | 86,19 | 86,14 |
| B0-C10 dedup | 80,88 | 82,32 | 83,76 | 85,20 | 85,98 | 86,44 | 86,89 | 87,11 | 87,29 | 87,38 | 87,29 | 87,23 |
| B0-C10 naive | 78,74 | 80,32 | 81,88 | 83,47 | 84,31 | 84,79 | 85,27 | 85,51 | 85,72 | 85,72 | 85,67 | 85,62 |

Thời gian (giây, T4×2): G 5; L (thống kê, hai giao thức song song) 4456; L chấm phần giữ lại 326; lượt backbone test-C 437; tổng 5240. Ảnh: học 14325, giữ lại 3577, test-C 10000.

### DINOv3-B

Kiểm tra bắt buộc (điểm test-C tính lại − điểm đã lưu của Run 12; ngưỡng: lệch điểm tối đa 1e-3, lệch mAP all tối đa 0,01):

| Đầu | lệch điểm tối đa | lệch mAP all | Đạt |
|---|---|---|---|
| G B40-C10 dedup | 9.4e-08 | +0.0e+00 | có |
| G B40-C10 naive | 5.8e-08 | +0.0e+00 | có |
| G B0-C10 dedup | 9.4e-08 | +0.0e+00 | có |
| G B0-C10 naive | 5.9e-08 | +0.0e+00 | có |
| L B40-C10 dedup | 3.8e-04 | +3.8e-05 | có |
| L B40-C10 naive | 4.4e-04 | +2.3e-05 | có |
| L B0-C10 dedup | 2.8e-04 | -6.1e-05 | có |
| L B0-C10 naive | 4.7e-04 | -1.5e-05 | có |

cos nhỏ nhất giữa CLS test-C chạy lại và CLS đã lưu: 0.9999999. mAP phần giữ lại của bản dedup − bản gộp Run 10: B40-C10: G +0.0e+00, L +4.2e-05; B0-C10: G +0.0e+00, L -5.1e-04. Trạng thái: OK.

S học gộp (Run 10, α = 5): 84,72.

Nhóm all (hiệu so với S học gộp; α):

| Giao thức | Bản | (a) α chọn trên phần giữ lại | α (a) | (b) α = 5 |
|---|---|---|---|---|
| B40-C10 | dedup | 84,72 (+0,00) | 5 (không đổi so với 5) | 84,72 (+0,00) |
| B40-C10 | naive | 83,49 (−1,23) | 10 (đổi so với 5) | 83,56 (−1,16) |
| B0-C10 | dedup | 84,72 (+0,00) | 5 (không đổi so với 5) | 84,72 (+0,00) |
| B0-C10 | naive | 82,86 (−1,86) | 10 (đổi so với 5) | 82,93 (−1,79) |

S tính từ điểm test-C của lượt này − S tính từ điểm đã lưu của Run 12 (nhóm all): B40-C10 dedup: (a) -7.6e-06, (b) -7.6e-06; B40-C10 naive: (a) +1.5e-05, (b) -2.3e-05; B0-C10 dedup: (a) +3.1e-05, (b) +3.1e-05; B0-C10 naive: (a) -3.1e-05, (b) -1.5e-05.

Năm nhóm diện tích (small / medium / large / not_largest / all):

| S | mAP |
|---|---|
| S học gộp (Run 10) | 39,33 / 75,41 / 83,27 / 76,38 / 84,72 |
| Sa B40-C10 dedup | 39,33 / 75,41 / 83,27 / 76,38 / 84,72 |
| Sb B40-C10 dedup | 39,33 / 75,41 / 83,27 / 76,38 / 84,72 |
| Sa B40-C10 naive | 35,83 / 72,54 / 85,47 / 73,84 / 83,49 |
| Sb B40-C10 naive | 35,82 / 72,41 / 85,68 / 73,79 / 83,56 |
| Sa B0-C10 dedup | 39,33 / 75,41 / 83,27 / 76,38 / 84,72 |
| Sb B0-C10 dedup | 39,33 / 75,41 / 83,27 / 76,38 / 84,72 |
| Sa B0-C10 naive | 34,94 / 71,13 / 84,83 / 72,77 / 82,86 |
| Sb B0-C10 naive | 35,09 / 70,98 / 84,97 / 72,71 / 82,93 |

Theo số lớp (1 / 2 / 3–4 / 5+), S tăng dần bản dedup:

| S | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| S học gộp (Run 10) | 70,24 | 72,22 | 74,38 | 64,49 |
| Sa B40-C10 dedup | 70,24 (+0,00) | 72,22 (+0,00) | 74,38 (+0,00) | 64,49 (+0,00) |
| Sb B40-C10 dedup | 70,24 (+0,00) | 72,22 (+0,00) | 74,38 (+0,00) | 64,49 (+0,00) |
| Sa B0-C10 dedup | 70,24 (+0,00) | 72,22 (−0,00) | 74,38 (+0,00) | 64,49 (+0,00) |
| Sb B0-C10 dedup | 70,24 (+0,00) | 72,22 (−0,00) | 74,38 (+0,00) | 64,49 (+0,00) |

(Số trong ngoặc: hiệu so với S học gộp. S học gộp theo số lớp tính lại ở đây, lệch so với `results/run10_count_s.json` tối đa 0.0e+00.)

Đường mAP phần giữ lại theo α (bản (a)):

| Giao thức, bản | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B40-C10 dedup | 80,08 | 81,14 | 82,28 | 83,35 | 83,97 | 84,36 | 84,72 | 84,92 | 85,01 | 85,09 | 85,01 | 84,85 |
| B40-C10 naive | 78,02 | 79,25 | 80,46 | 81,68 | 82,33 | 82,68 | 83,04 | 83,25 | 83,39 | 83,42 | 83,45 | 83,37 |
| B0-C10 dedup | 80,08 | 81,14 | 82,28 | 83,35 | 83,97 | 84,36 | 84,72 | 84,92 | 85,01 | 85,09 | 85,01 | 84,85 |
| B0-C10 naive | 77,26 | 78,51 | 79,79 | 80,98 | 81,64 | 81,97 | 82,36 | 82,54 | 82,69 | 82,72 | 82,74 | 82,65 |

Thời gian (giây, T4×2): G 5; L (thống kê, hai giao thức song song) 5464; L chấm phần giữ lại 320; lượt backbone test-C 583; tổng 6390. Ảnh: học 14326, giữ lại 3603, test-C 10000.

### Sai lệch so với prompt (phần bổ sung)

1. **Có chạy backbone trên test-C** (theo quyết định của người dùng): Run 10 và Run 12 không lưu patch của test-C, nên kiểm tra điểm test-C của L cần một lượt backbone trên 10.000 ảnh test-C. Phần học và phần giữ lại không chạy backbone (patch đã lưu của Run 10). S báo cáo tính từ điểm test-C đã lưu của Run 12; S từ điểm của lượt này chỉ để so (báo cả hai nếu lệch quá 0,01 mAP).
2. **Ngưỡng kiểm tra** (lệch điểm tối đa 1e-3, lệch mAP all tối đa 0,01) áp cho cả G lẫn L; người dùng nêu ngưỡng cho L.
3. **Chỉ học lại G và L.** LP-G, AP và bản L gộp dựng lại trong notebook (so trọng số) của Run 12 không chạy lại. G và L chỉ giải hệ sau task cuối (Run 12 giải sau mỗi task); thống kê cộng dồn và công thức giữ nguyên, nên trọng số sau task cuối là cùng một phép tính.
4. **α của S học gộp** (= 5, cả hai backbone) lấy từ `results_run10_s_*.json` (Run 10 S) và ghi cứng trong notebook cho bản (b).
5. **Nhóm số lớp** tính trên CPU (`r12s_report.py`, cùng quy ước với `kaggle/analysis/r10_count.py`) từ điểm S đã lưu, không tính trong notebook.
6. **Dự đoán** chấm trên S dedup bản (a) (α chọn trên phần giữ lại); hiệu của bản (b) ghi kèm trong bảng.
7. **DINOv3-B chạy lại một lần.** Lần 1 (pmaiiiii, 16:02–17:16 UTC) dừng ở cuối bước L: hai luồng (mỗi giao thức một luồng) gọi `torch.linalg.solve` lần đầu gần như cùng lúc, PyTorch báo `RuntimeError: lazy wrapper should be called at most once` (khởi tạo trễ của torch.linalg không an toàn đa luồng; Run 12 giải hệ sau mỗi task nên hai lần gọi đầu cách xa nhau). Sửa: gọi `torch.linalg.solve` một lần trên mỗi GPU ở luồng chính trước khi chia luồng, và giải hệ lần lượt (khoá); phép tính giữ nguyên. Lần 2 chạy bằng mã đã sửa. Log lần 1: `kaggle/run12/out/mlcil-run12s-dinov3b-loi1/`. DINOv2-B chạy bằng mã trước khi sửa (commit c17a949).

<!-- r12s:end -->
