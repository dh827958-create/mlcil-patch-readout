# KẾT QUẢ RUN 16: ghép theo từng ảnh và kiểm giả thiết của Mệnh đề 2

mAP (%); khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1.000 lần. Mọi lựa chọn trên phần giữ lại. Mã: `kaggle/run16/`. Đầu ra: `kaggle/run16/out/`, `results/run16a_gate.json`, `results/run16b_count.json`.

## Dự đoán

| Dự đoán | Kết quả |
|---|---|
| G1: oracle − nhánh thứ nhất ≥ −1,0 ở nhóm 1 lớp, ít nhất 8/10 thiết lập | SAI (0/10) |
| G2: quy tắc tốt nhất chung (R1-g1) − S ≥ +1,0 ở nhóm 1 lớp, ít nhất 7/10 | SAI (2/10) |
| G3: quy tắc tốt nhất chung − S ≥ −0,10 ở nhóm all, cả 10/10 | SAI (6/10) |
| G4: quy tắc tốt nhất chung ≥ nhánh thứ nhất ở cả bốn nhóm số lớp, ít nhất 5/10 | SAI (2/10) |
| P1: trung vị cosine (theo S) ≥ 0,70 | DINOv2-B: SAI (0,59); DINOv3-B: SAI (0,59) |
| P2: Spearman(π_c, cosine) > 0 | DINOv2-B: ĐÚNG (ρ = 0,94); DINOv3-B: ĐÚNG (ρ = 0,94) |
| P3: mAP all, w^obj − w trong [−1,0; +2,0] | DINOv2-B: ĐÚNG (+1,25); DINOv3-B: ĐÚNG (+0,82) |
| P4: nhóm small, w^obj − w ≥ +1,0 | DINOv2-B: SAI (-3,69); DINOv3-B: SAI (-6,43) |

**G1 sai: ở nhóm 1 lớp, ngay cả oracle (biết số lớp thật) cũng không đưa được bản ghép về gần nhánh thứ nhất ở ít nhất 8/10 thiết lập; theo prompt, khi đó không quy tắc ghép theo ảnh nào cứu được nhóm 1 lớp.**

## Phần A: ghép theo từng ảnh

Quy tắc tốt nhất chung (trung bình mAP phần giữ lại cao nhất trên 10 thiết lập): **R1-g1**. Trung bình mAP phần giữ lại: R1-g1 87,67; R1-g2 87,65; R1-g3 87,51; R2-g2 87,50; R1-g4 87,49; R2-g1 87,49. Chỉ quy tắc này là kết quả; các quy tắc khác là bảng phụ.

### 18k, DINOv2-B, nhánh thứ nhất AP (phần giữ lại 3577 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 79,20 | 79,07 | 79,08 | 67,65 | 87,45 | – |
| S (cộng) | 79,06 | 80,02 | 81,97 | 71,28 | 89,39 | 89,63 |
| R1-g1 **(tốt nhất chung)** | 78,11 | 79,85 | 81,50 | 71,17 | 89,51 | 89,66 |
| R1-g2 | 78,03 | 80,10 | 81,73 | 70,95 | 89,34 | 89,64 |
| R1-g3 | 77,45 | 79,40 | 81,92 | 71,41 | 89,34 | 89,59 |
| R1-g4 | 77,45 | 79,40 | 81,92 | 71,41 | 89,34 | 89,59 |
| R2-g1 | 77,45 | 79,40 | 81,91 | 71,41 | 89,34 | 89,59 |
| R2-g2 | 77,30 | 79,33 | 81,93 | 71,43 | 89,33 | 89,59 |
| oracle (chẩn đoán) | 68,34 | 81,01 | 82,61 | 72,78 | 89,54 | 89,66 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | -0,95 [-1,81; +0,66] | +0,12 [-0,12; +0,38] |
| R1-g1 − nhánh thứ nhất | -1,10 [-2,63; +1,29] | +2,05 [+1,67; +2,42] |
| R1-g2 − S (cộng) | -1,03 [-1,80; +0,92] | -0,04 [-0,14; +0,13] |
| R1-g2 − nhánh thứ nhất | -1,17 [-2,62; +1,52] | +1,89 [+1,61; +2,20] |
| R1-g3 − S (cộng) | -1,61 [-2,52; -0,05] | -0,04 [-0,11; +0,08] |
| R1-g3 − nhánh thứ nhất | -1,75 [-3,32; +0,91] | +1,89 [+1,52; +2,24] |
| R1-g4 − S (cộng) | -1,61 [-2,52; -0,05] | -0,04 [-0,11; +0,08] |
| R1-g4 − nhánh thứ nhất | -1,75 [-3,32; +0,91] | +1,89 [+1,52; +2,24] |
| R2-g1 − S (cộng) | -1,61 [-2,52; -0,05] | -0,04 [-0,11; +0,08] |
| R2-g1 − nhánh thứ nhất | -1,75 [-3,32; +0,91] | +1,89 [+1,52; +2,24] |
| R2-g2 − S (cộng) | -1,76 [-2,70; -0,22] | -0,06 [-0,13; +0,07] |
| R2-g2 − nhánh thứ nhất | -1,90 [-3,50; +0,70] | +1,88 [+1,51; +2,23] |
| oracle (chẩn đoán) − S (cộng) | -10,72 [-12,06; -7,30] | +0,15 [+0,04; +0,30] |
| oracle (chẩn đoán) − nhánh thứ nhất | -10,86 [-12,44; -7,13] | +2,08 [+1,78; +2,39] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 0.75
- R1-g1: tau = 4, theta = 5, alpha_lo = 0.5, alpha_hi = 1 (ở biên: tau)
- R1-g2: tau = 4, theta = 4, alpha_lo = 0.5, alpha_hi = 1 (ở biên: tau)
- R1-g3: tau = None, theta = 0.337154, alpha_lo = 1, alpha_hi = 1
- R1-g4: tau = None, theta = 0.387495, alpha_lo = 1, alpha_hi = 1
- R2-g1: tau = 0, g0 = 4, alpha_hi = 1 (ở biên: tau)
- R2-g2: tau = 0, g0 = 6, alpha_hi = 1 (ở biên: tau)
- oracle (chẩn đoán): alpha_lo = 0.25, alpha_hi = 0.5

### 18k, DINOv2-B, nhánh thứ nhất LP-G (phần giữ lại 3577 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 75,80 | 72,81 | 71,39 | 57,32 | 81,12 | – |
| S (cộng) | 72,19 | 76,20 | 78,76 | 67,60 | 87,36 | 87,68 |
| R1-g1 **(tốt nhất chung)** | 71,41 | 75,27 | 78,13 | 67,70 | 87,40 | 87,73 |
| R1-g2 | 71,57 | 75,47 | 78,47 | 67,46 | 87,26 | 87,68 |
| R1-g3 | 72,19 | 76,20 | 78,76 | 67,60 | 87,36 | 87,68 |
| R1-g4 | 72,19 | 76,20 | 78,76 | 67,60 | 87,36 | 87,68 |
| R2-g1 | 72,19 | 76,20 | 78,76 | 67,60 | 87,36 | 87,68 |
| R2-g2 | 72,19 | 76,20 | 78,77 | 67,60 | 87,36 | 87,68 |
| oracle (chẩn đoán) | 63,43 | 77,28 | 79,74 | 69,35 | 87,65 | 87,87 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | -0,78 [-1,36; -0,31] | +0,04 [-0,20; +0,28] |
| R1-g1 − nhánh thứ nhất | -4,38 [-6,09; -0,90] | +6,28 [+5,77; +6,77] |
| R1-g2 − S (cộng) | -0,63 [-1,59; -0,02] | -0,10 [-0,19; -0,04] |
| R1-g2 − nhánh thứ nhất | -4,23 [-5,79; -0,86] | +6,13 [+5,73; +6,57] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | -3,60 [-5,34; -0,16] | +6,24 [+5,83; +6,67] |
| R1-g4 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g4 − nhánh thứ nhất | -3,60 [-5,34; -0,16] | +6,24 [+5,83; +6,67] |
| R2-g1 − S (cộng) | -0,00 [-0,00; +0,00] | -0,00 [-0,00; -0,00] |
| R2-g1 − nhánh thứ nhất | -3,60 [-5,34; -0,16] | +6,24 [+5,83; +6,67] |
| R2-g2 − S (cộng) | -0,00 [-0,00; +0,00] | +0,00 [-0,00; +0,00] |
| R2-g2 − nhánh thứ nhất | -3,60 [-5,34; -0,16] | +6,24 [+5,83; +6,67] |
| oracle (chẩn đoán) − S (cộng) | -8,76 [-10,98; -6,90] | +0,29 [+0,20; +0,43] |
| oracle (chẩn đoán) − nhánh thứ nhất | -12,36 [-14,58; -8,63] | +6,53 [+6,09; +6,98] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 3
- R1-g1: tau = 4, theta = 5, alpha_lo = 3, alpha_hi = 5 (ở biên: alpha_hi, tau)
- R1-g2: tau = 4, theta = 4, alpha_lo = 3, alpha_hi = 5 (ở biên: alpha_hi, tau)
- R1-g3: tau = None, theta = 0.402046, alpha_lo = 3, alpha_hi = 3
- R1-g4: tau = None, theta = 0.387495, alpha_lo = 3, alpha_hi = 3
- R2-g1: tau = 0, g0 = 3, alpha_hi = 3 (ở biên: tau)
- R2-g2: tau = 0.5, g0 = 2, alpha_hi = 3
- oracle (chẩn đoán): alpha_lo = 2, alpha_hi = 3

### 18k, DINOv3-B, nhánh thứ nhất AP (phần giữ lại 3603 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 75,30 | 75,75 | 75,97 | 66,65 | 85,98 | – |
| S (cộng) | 76,46 | 77,41 | 78,24 | 69,40 | 87,46 | 88,68 |
| R1-g1 **(tốt nhất chung)** | 76,52 | 77,48 | 78,20 | 69,01 | 87,44 | 88,71 |
| R1-g2 | 77,90 | 78,15 | 78,26 | 68,93 | 87,53 | 88,71 |
| R1-g3 | 76,46 | 77,41 | 78,24 | 69,40 | 87,46 | 88,68 |
| R1-g4 | 76,46 | 77,41 | 78,24 | 69,40 | 87,46 | 88,68 |
| R2-g1 | 74,58 | 76,60 | 78,13 | 70,40 | 87,36 | 88,69 |
| R2-g2 | 75,23 | 76,97 | 78,28 | 69,83 | 87,41 | 88,72 |
| oracle (chẩn đoán) | 63,67 | 77,89 | 78,86 | 70,38 | 87,61 | 88,88 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | +0,06 [-0,65; +1,15] | -0,02 [-0,05; +0,02] |
| R1-g1 − nhánh thứ nhất | +1,22 [-0,80; +3,12] | +1,47 [+1,22; +1,75] |
| R1-g2 − S (cộng) | +1,44 [-0,49; +2,28] | +0,07 [-0,05; +0,19] |
| R1-g2 − nhánh thứ nhất | +2,60 [-0,31; +4,10] | +1,55 [+1,27; +1,82] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | +1,16 [-0,71; +2,82] | +1,48 [+1,23; +1,76] |
| R1-g4 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g4 − nhánh thứ nhất | +1,16 [-0,71; +2,82] | +1,48 [+1,23; +1,76] |
| R2-g1 − S (cộng) | -1,89 [-3,13; -1,03] | -0,10 [-0,19; -0,04] |
| R2-g1 − nhánh thứ nhất | -0,73 [-2,82; +0,83] | +1,38 [+1,13; +1,68] |
| R2-g2 − S (cộng) | -1,23 [-2,32; -0,59] | -0,05 [-0,08; -0,01] |
| R2-g2 − nhánh thứ nhất | -0,07 [-2,17; +1,49] | +1,43 [+1,18; +1,72] |
| oracle (chẩn đoán) − S (cộng) | -12,79 [-13,68; -8,21] | +0,15 [+0,11; +0,19] |
| oracle (chẩn đoán) − nhánh thứ nhất | -11,63 [-12,74; -7,53] | +1,63 [+1,38; +1,92] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 0.5
- R1-g1: tau = 2, theta = 0, alpha_lo = 2, alpha_hi = 0.5
- R1-g2: tau = 3, theta = 0, alpha_lo = 1, alpha_hi = 0.5
- R1-g3: tau = None, theta = 0.314927, alpha_lo = 0.5, alpha_hi = 0.5
- R1-g4: tau = None, theta = 0.322991, alpha_lo = 0.5, alpha_hi = 0.5
- R2-g1: tau = 0.5, g0 = 8, alpha_hi = 0.5 (ở biên: g0)
- R2-g2: tau = 0.5, g0 = 6, alpha_hi = 0.5
- oracle (chẩn đoán): alpha_lo = 0.25, alpha_hi = 0.5

### 18k, DINOv3-B, nhánh thứ nhất LP-G (phần giữ lại 3603 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 72,95 | 71,26 | 69,29 | 56,18 | 80,26 | – |
| S (cộng) | 71,93 | 73,32 | 74,89 | 64,88 | 85,13 | 85,39 |
| R1-g1 **(tốt nhất chung)** | 69,13 | 71,08 | 73,55 | 64,64 | 84,79 | 85,82 |
| R1-g2 | 70,60 | 71,87 | 73,97 | 64,80 | 84,91 | 85,59 |
| R1-g3 | 71,93 | 73,32 | 74,89 | 64,88 | 85,13 | 85,39 |
| R1-g4 | 73,30 | 74,03 | 75,05 | 64,27 | 85,17 | 85,40 |
| R2-g1 | 71,98 | 73,35 | 74,88 | 65,02 | 85,13 | 85,39 |
| R2-g2 | 71,94 | 73,23 | 74,92 | 64,99 | 85,12 | 85,39 |
| oracle (chẩn đoán) | 60,25 | 73,68 | 75,90 | 66,18 | 85,37 | 85,64 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | -2,80 [-4,38; -1,54] | -0,34 [-0,48; -0,17] |
| R1-g1 − nhánh thứ nhất | -3,82 [-6,36; -1,51] | +4,53 [+4,21; +4,88] |
| R1-g2 − S (cộng) | -1,33 [-2,38; -0,45] | -0,21 [-0,31; -0,10] |
| R1-g2 − nhánh thứ nhất | -2,35 [-4,73; -0,02] | +4,65 [+4,36; +4,99] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | -1,02 [-3,39; +1,17] | +4,87 [+4,58; +5,19] |
| R1-g4 − S (cộng) | +1,37 [+0,43; +2,55] | +0,05 [-0,02; +0,12] |
| R1-g4 − nhánh thứ nhất | +0,35 [-1,82; +2,51] | +4,91 [+4,62; +5,25] |
| R2-g1 − S (cộng) | +0,05 [-0,01; +0,17] | +0,01 [-0,02; +0,05] |
| R2-g1 − nhánh thứ nhất | -0,97 [-3,36; +1,16] | +4,88 [+4,59; +5,21] |
| R2-g2 − S (cộng) | +0,01 [-0,02; +0,04] | -0,01 [-0,02; +0,01] |
| R2-g2 − nhánh thứ nhất | -1,01 [-3,40; +1,16] | +4,86 [+4,58; +5,19] |
| oracle (chẩn đoán) − S (cộng) | -11,68 [-13,72; -8,38] | +0,24 [+0,16; +0,36] |
| oracle (chẩn đoán) − nhánh thứ nhất | -12,70 [-15,15; -9,07] | +5,11 [+4,78; +5,48] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 2
- R1-g1: tau = 4, theta = 4, alpha_lo = 2, alpha_hi = 3 (ở biên: tau)
- R1-g2: tau = 3, theta = 5, alpha_lo = 2, alpha_hi = 3
- R1-g3: tau = None, theta = 0.368284, alpha_lo = 2, alpha_hi = 2
- R1-g4: tau = None, theta = 3.2265, alpha_lo = 2, alpha_hi = 3
- R2-g1: tau = 0, g0 = 8, alpha_hi = 2 (ở biên: g0, tau)
- R2-g2: tau = 0.5, g0 = 4, alpha_hi = 2
- oracle (chẩn đoán): alpha_lo = 2, alpha_hi = 3

### 72k, DINOv2-B, nhánh thứ nhất LP-G (phần giữ lại 14416 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 79,21 | 75,75 | 75,45 | 63,97 | 84,49 | – |
| S (cộng) | 75,81 | 77,95 | 80,32 | 70,03 | 88,34 | 88,90 |
| R1-g1 **(tốt nhất chung)** | 75,56 | 78,03 | 80,38 | 70,03 | 88,35 | 88,91 |
| R1-g2 | 75,51 | 77,74 | 80,28 | 70,06 | 88,31 | 88,88 |
| R1-g3 | 75,44 | 77,69 | 80,28 | 70,13 | 88,30 | 88,88 |
| R1-g4 | 75,44 | 77,69 | 80,28 | 70,13 | 88,30 | 88,88 |
| R2-g1 | 75,44 | 77,69 | 80,28 | 70,13 | 88,30 | 88,88 |
| R2-g2 | 75,44 | 77,69 | 80,28 | 70,13 | 88,30 | 88,88 |
| oracle (chẩn đoán) | 60,61 | 78,43 | 81,31 | 71,64 | 88,49 | 89,04 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | -0,25 [-0,99; +0,16] | +0,01 [-0,07; +0,07] |
| R1-g1 − nhánh thứ nhất | -3,65 [-5,21; -0,45] | +3,86 [+3,56; +4,20] |
| R1-g2 − S (cộng) | -0,30 [-1,00; +0,01] | -0,03 [-0,11; +0,03] |
| R1-g2 − nhánh thứ nhất | -3,70 [-5,33; -0,49] | +3,82 [+3,51; +4,17] |
| R1-g3 − S (cộng) | -0,37 [-1,06; -0,06] | -0,03 [-0,11; +0,02] |
| R1-g3 − nhánh thứ nhất | -3,77 [-5,39; -0,61] | +3,82 [+3,51; +4,17] |
| R1-g4 − S (cộng) | -0,37 [-1,06; -0,06] | -0,03 [-0,11; +0,02] |
| R1-g4 − nhánh thứ nhất | -3,77 [-5,39; -0,61] | +3,82 [+3,51; +4,17] |
| R2-g1 − S (cộng) | -0,37 [-1,06; -0,06] | -0,03 [-0,11; +0,02] |
| R2-g1 − nhánh thứ nhất | -3,77 [-5,39; -0,61] | +3,82 [+3,51; +4,17] |
| R2-g2 − S (cộng) | -0,37 [-1,06; -0,06] | -0,03 [-0,11; +0,02] |
| R2-g2 − nhánh thứ nhất | -3,77 [-5,39; -0,61] | +3,82 [+3,51; +4,17] |
| oracle (chẩn đoán) − S (cộng) | -15,20 [-17,84; -12,41] | +0,15 [+0,06; +0,24] |
| oracle (chẩn đoán) − nhánh thứ nhất | -18,60 [-21,11; -14,22] | +4,00 [+3,69; +4,34] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 1.5
- R1-g1: tau = 3, theta = 0, alpha_lo = 3, alpha_hi = 2
- R1-g2: tau = 1.5, theta = 0, alpha_lo = 3, alpha_hi = 2
- R1-g3: tau = None, theta = 0.406558, alpha_lo = 2, alpha_hi = 2
- R1-g4: tau = None, theta = 0.388877, alpha_lo = 2, alpha_hi = 2
- R2-g1: tau = 0, g0 = 3, alpha_hi = 2 (ở biên: tau)
- R2-g2: tau = 0, g0 = 1, alpha_hi = 2 (ở biên: g0, tau)
- oracle (chẩn đoán): alpha_lo = 1, alpha_hi = 2

### 72k, DINOv3-B, nhánh thứ nhất LP-G (phần giữ lại 14416 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 78,13 | 74,50 | 74,11 | 62,56 | 83,95 | – |
| S (cộng) | 76,58 | 76,01 | 77,83 | 67,81 | 87,01 | 86,70 |
| R1-g1 **(tốt nhất chung)** | 76,82 | 76,27 | 77,86 | 67,51 | 87,04 | 86,73 |
| R1-g2 | 76,61 | 76,03 | 77,82 | 67,78 | 87,02 | 86,71 |
| R1-g3 | 76,58 | 76,01 | 77,83 | 67,81 | 87,01 | 86,70 |
| R1-g4 | 76,58 | 76,01 | 77,83 | 67,81 | 87,01 | 86,70 |
| R2-g1 | 76,58 | 76,01 | 77,83 | 67,81 | 87,01 | 86,70 |
| R2-g2 | 76,45 | 75,71 | 77,88 | 68,06 | 86,98 | 86,71 |
| oracle (chẩn đoán) | 66,30 | 76,62 | 78,69 | 69,03 | 87,22 | 86,90 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | +0,25 [-0,15; +0,67] | +0,02 [-0,00; +0,05] |
| R1-g1 − nhánh thứ nhất | -1,30 [-2,79; +1,23] | +3,09 [+2,86; +3,33] |
| R1-g2 − S (cộng) | +0,03 [+0,00; +0,09] | +0,00 [-0,01; +0,02] |
| R1-g2 − nhánh thứ nhất | -1,52 [-2,95; +0,93] | +3,07 [+2,84; +3,30] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | -1,55 [-2,99; +0,89] | +3,07 [+2,83; +3,29] |
| R1-g4 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g4 − nhánh thứ nhất | -1,55 [-2,99; +0,89] | +3,07 [+2,83; +3,29] |
| R2-g1 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [-0,00; +0,00] |
| R2-g1 − nhánh thứ nhất | -1,55 [-2,99; +0,89] | +3,07 [+2,83; +3,29] |
| R2-g2 − S (cộng) | -0,12 [-0,86; +0,67] | -0,03 [-0,06; -0,01] |
| R2-g2 − nhánh thứ nhất | -1,67 [-3,31; +0,74] | +3,03 [+2,80; +3,27] |
| oracle (chẩn đoán) − S (cộng) | -10,28 [-12,65; -8,00] | +0,21 [+0,16; +0,26] |
| oracle (chẩn đoán) − nhánh thứ nhất | -11,83 [-14,04; -8,81] | +3,28 [+3,04; +3,52] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 1
- R1-g1: tau = 2.5, theta = 0, alpha_lo = 2, alpha_hi = 1
- R1-g2: tau = 1.5, theta = 0, alpha_lo = 2, alpha_hi = 1
- R1-g3: tau = None, theta = 0.362674, alpha_lo = 1, alpha_hi = 1
- R1-g4: tau = None, theta = 0.312009, alpha_lo = 1, alpha_hi = 1
- R2-g1: tau = 1, g0 = 1, alpha_hi = 1 (ở biên: g0)
- R2-g2: tau = 0.5, g0 = 4, alpha_hi = 1
- oracle (chẩn đoán): alpha_lo = 0.5, alpha_hi = 1

### 9k, DINOv2-B, nhánh thứ nhất AP (phần giữ lại 1793 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 74,90 | 74,73 | 76,25 | 65,27 | 85,50 | – |
| S (cộng) | 75,60 | 78,19 | 80,09 | 70,17 | 88,27 | 89,08 |
| R1-g1 **(tốt nhất chung)** | 77,87 | 78,77 | 79,77 | 69,00 | 88,06 | 89,14 |
| R1-g2 | 71,60 | 72,59 | 77,41 | 69,17 | 87,40 | 89,42 |
| R1-g3 | 76,44 | 77,81 | 79,15 | 68,73 | 87,71 | 89,29 |
| R1-g4 | 76,38 | 78,06 | 79,78 | 69,77 | 88,06 | 89,07 |
| R2-g1 | 76,36 | 78,05 | 79,77 | 69,77 | 88,06 | 89,07 |
| R2-g2 | 76,38 | 78,06 | 79,78 | 69,77 | 88,06 | 89,07 |
| oracle (chẩn đoán) | 67,26 | 78,64 | 80,50 | 71,01 | 88,24 | 89,15 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | +2,27 [+0,48; +3,54] | -0,21 [-0,31; -0,12] |
| R1-g1 − nhánh thứ nhất | +2,98 [+1,21; +5,15] | +2,56 [+2,27; +2,84] |
| R1-g2 − S (cộng) | -4,00 [-6,17; -2,15] | -0,87 [-1,08; -0,62] |
| R1-g2 − nhánh thứ nhất | -3,30 [-4,95; -0,94] | +1,90 [+1,60; +2,24] |
| R1-g3 − S (cộng) | +0,84 [-0,68; +1,91] | -0,55 [-0,68; -0,42] |
| R1-g3 − nhánh thứ nhất | +1,54 [-0,10; +3,46] | +2,22 [+1,94; +2,52] |
| R1-g4 − S (cộng) | +0,78 [-0,65; +1,79] | -0,21 [-0,27; -0,14] |
| R1-g4 − nhánh thứ nhất | +1,49 [-0,13; +3,42] | +2,56 [+2,27; +2,86] |
| R2-g1 − S (cộng) | +0,76 [-0,68; +1,77] | -0,21 [-0,27; -0,15] |
| R2-g1 − nhánh thứ nhất | +1,46 [-0,17; +3,39] | +2,56 [+2,27; +2,85] |
| R2-g2 − S (cộng) | +0,78 [-0,65; +1,79] | -0,21 [-0,27; -0,14] |
| R2-g2 − nhánh thứ nhất | +1,49 [-0,13; +3,42] | +2,56 [+2,27; +2,86] |
| oracle (chẩn đoán) − S (cộng) | -8,34 [-10,46; -6,43] | -0,03 [-0,13; +0,10] |
| oracle (chẩn đoán) − nhánh thứ nhất | -7,63 [-9,37; -5,05] | +2,74 [+2,45; +3,04] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 0.75
- R1-g1: tau = 2, theta = 1, alpha_lo = 1, alpha_hi = 0.5
- R1-g2: tau = 4, theta = 2, alpha_lo = 0.5, alpha_hi = 1 (ở biên: tau)
- R1-g3: tau = None, theta = 0.335004, alpha_lo = 0.5, alpha_hi = 0.25
- R1-g4: tau = None, theta = 0.407827, alpha_lo = 0.5, alpha_hi = 0.5
- R2-g1: tau = 0.5, g0 = 3, alpha_hi = 0.5
- R2-g2: tau = 0, g0 = 1, alpha_hi = 0.5 (ở biên: g0, tau)
- oracle (chẩn đoán): alpha_lo = 0.25, alpha_hi = 0.5

### 9k, DINOv2-B, nhánh thứ nhất LP-G (phần giữ lại 1793 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 75,54 | 70,57 | 68,13 | 54,19 | 78,60 | – |
| S (cộng) | 71,08 | 74,54 | 77,17 | 66,38 | 86,22 | 87,00 |
| R1-g1 **(tốt nhất chung)** | 72,11 | 75,17 | 76,98 | 65,80 | 86,26 | 87,04 |
| R1-g2 | 71,34 | 74,01 | 76,63 | 66,11 | 86,13 | 87,02 |
| R1-g3 | 71,08 | 74,54 | 77,17 | 66,38 | 86,22 | 87,00 |
| R1-g4 | 71,08 | 74,54 | 77,17 | 66,38 | 86,22 | 87,00 |
| R2-g1 | 71,08 | 74,54 | 77,17 | 66,38 | 86,22 | 87,00 |
| R2-g2 | 71,08 | 74,54 | 77,17 | 66,38 | 86,22 | 87,00 |
| oracle (chẩn đoán) | 63,13 | 75,72 | 78,04 | 67,44 | 86,50 | 87,21 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | +1,03 [-0,24; +2,34] | +0,05 [-0,04; +0,12] |
| R1-g1 − nhánh thứ nhất | -3,44 [-5,06; +0,27] | +7,67 [+7,33; +8,04] |
| R1-g2 − S (cộng) | +0,27 [-0,64; +1,36] | -0,09 [-0,19; -0,02] |
| R1-g2 − nhánh thứ nhất | -4,20 [-5,78; -0,61] | +7,53 [+7,18; +7,91] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | -4,47 [-6,22; -0,55] | +7,62 [+7,25; +8,03] |
| R1-g4 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g4 − nhánh thứ nhất | -4,47 [-6,22; -0,55] | +7,62 [+7,25; +8,03] |
| R2-g1 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R2-g1 − nhánh thứ nhất | -4,47 [-6,22; -0,55] | +7,62 [+7,25; +8,03] |
| R2-g2 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R2-g2 − nhánh thứ nhất | -4,47 [-6,22; -0,55] | +7,62 [+7,25; +8,03] |
| oracle (chẩn đoán) − S (cộng) | -7,95 [-10,36; -6,37] | +0,28 [+0,21; +0,37] |
| oracle (chẩn đoán) − nhánh thứ nhất | -12,42 [-14,65; -8,59] | +7,90 [+7,55; +8,31] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 5
- R1-g1: tau = 3, theta = 0, alpha_lo = 5, alpha_hi = 3 (ở biên: alpha_lo)
- R1-g2: tau = 4, theta = 4, alpha_lo = 3, alpha_hi = 5 (ở biên: alpha_hi, tau)
- R1-g3: tau = None, theta = 0.383994, alpha_lo = 5, alpha_hi = 5 (ở biên: alpha_lo, alpha_hi)
- R1-g4: tau = None, theta = 0.407827, alpha_lo = 5, alpha_hi = 5 (ở biên: alpha_lo, alpha_hi)
- R2-g1: tau = 0, g0 = 1, alpha_hi = 5 (ở biên: g0, alpha_hi, tau)
- R2-g2: tau = 0, g0 = 1, alpha_hi = 5 (ở biên: g0, alpha_hi, tau)
- oracle (chẩn đoán): alpha_lo = 2, alpha_hi = 3

### 9k, DINOv3-B, nhánh thứ nhất AP (phần giữ lại 1783 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 78,13 | 74,81 | 74,58 | 61,29 | 84,02 | – |
| S (cộng) | 75,70 | 75,73 | 77,43 | 67,50 | 86,42 | 87,20 |
| R1-g1 **(tốt nhất chung)** | 76,21 | 73,79 | 75,98 | 66,70 | 85,95 | 87,57 |
| R1-g2 | 71,99 | 73,00 | 75,68 | 66,80 | 85,80 | 87,58 |
| R1-g3 | 75,70 | 75,73 | 77,43 | 67,50 | 86,42 | 87,20 |
| R1-g4 | 75,70 | 75,73 | 77,43 | 67,50 | 86,42 | 87,20 |
| R2-g1 | 73,87 | 75,13 | 77,37 | 67,67 | 86,31 | 87,26 |
| R2-g2 | 75,67 | 75,66 | 77,43 | 67,57 | 86,41 | 87,21 |
| oracle (chẩn đoán) | 58,27 | 76,35 | 78,34 | 68,91 | 86,62 | 87,41 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | +0,51 [-2,48; +2,23] | -0,48 [-0,59; -0,35] |
| R1-g1 − nhánh thứ nhất | -1,92 [-3,85; +0,54] | +1,92 [+1,71; +2,17] |
| R1-g2 − S (cộng) | -3,71 [-5,64; -2,23] | -0,63 [-0,74; -0,48] |
| R1-g2 − nhánh thứ nhất | -6,14 [-8,68; -2,02] | +1,77 [+1,49; +2,09] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | -2,43 [-4,54; +1,17] | +2,40 [+2,17; +2,64] |
| R1-g4 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g4 − nhánh thứ nhất | -2,43 [-4,54; +1,17] | +2,40 [+2,17; +2,64] |
| R2-g1 − S (cộng) | -1,83 [-2,96; -1,16] | -0,11 [-0,14; -0,09] |
| R2-g1 − nhánh thứ nhất | -4,26 [-6,51; -0,68] | +2,29 [+2,06; +2,53] |
| R2-g2 − S (cộng) | -0,03 [-0,06; -0,01] | -0,02 [-0,03; -0,00] |
| R2-g2 − nhánh thứ nhất | -2,46 [-4,56; +1,13] | +2,38 [+2,16; +2,63] |
| oracle (chẩn đoán) − S (cộng) | -17,42 [-19,22; -13,16] | +0,19 [+0,14; +0,25] |
| oracle (chẩn đoán) − nhánh thứ nhất | -19,86 [-21,17; -14,54] | +2,59 [+2,35; +2,84] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 1
- R1-g1: tau = 4, theta = 4, alpha_lo = 0.5, alpha_hi = 1 (ở biên: tau)
- R1-g2: tau = 4, theta = 3, alpha_lo = 2, alpha_hi = 3 (ở biên: tau)
- R1-g3: tau = None, theta = 0.343371, alpha_lo = 1, alpha_hi = 1
- R1-g4: tau = None, theta = 0.314738, alpha_lo = 1, alpha_hi = 1
- R2-g1: tau = 1.5, g0 = 2, alpha_hi = 1
- R2-g2: tau = 0, g0 = 8, alpha_hi = 1 (ở biên: g0, tau)
- oracle (chẩn đoán): alpha_lo = 0.5, alpha_hi = 1

### 9k, DINOv3-B, nhánh thứ nhất LP-G (phần giữ lại 1783 ảnh)

test-C, theo số lớp (1 / 2 / 3–4 / 5+) và all:

| Phương pháp | 1 | 2 | 3–4 | 5+ | all | mAP phần giữ lại |
|---|---|---|---|---|---|---|
| nhánh thứ nhất | 72,83 | 69,27 | 66,58 | 52,70 | 77,88 | – |
| S (cộng) | 70,32 | 71,30 | 73,15 | 63,30 | 83,86 | 84,64 |
| R1-g1 **(tốt nhất chung)** | 68,49 | 69,31 | 71,77 | 63,16 | 83,50 | 85,35 |
| R1-g2 | 69,29 | 69,99 | 72,26 | 63,33 | 83,66 | 85,28 |
| R1-g3 | 70,32 | 71,30 | 73,15 | 63,30 | 83,86 | 84,64 |
| R1-g4 | 70,78 | 72,08 | 73,26 | 62,67 | 83,94 | 84,72 |
| R2-g1 | 70,32 | 71,30 | 73,15 | 63,30 | 83,86 | 84,64 |
| R2-g2 | 69,67 | 71,05 | 73,09 | 63,71 | 83,85 | 84,73 |
| oracle (chẩn đoán) | 55,37 | 72,12 | 74,34 | 64,67 | 84,09 | 84,95 |

| Hiệu [KTC] | nhóm 1 lớp | all |
|---|---|---|
| R1-g1 − S (cộng) | -1,83 [-3,10; -1,13] | -0,36 [-0,47; -0,24] |
| R1-g1 − nhánh thứ nhất | -4,33 [-5,89; -1,30] | +5,62 [+5,33; +5,94] |
| R1-g2 − S (cộng) | -1,04 [-1,98; -0,45] | -0,20 [-0,29; -0,07] |
| R1-g2 − nhánh thứ nhất | -3,54 [-4,96; -0,38] | +5,79 [+5,50; +6,11] |
| R1-g3 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R1-g3 − nhánh thứ nhất | -2,50 [-3,86; +0,53] | +5,98 [+5,70; +6,28] |
| R1-g4 − S (cộng) | +0,45 [-0,36; +2,24] | +0,08 [+0,01; +0,14] |
| R1-g4 − nhánh thứ nhất | -2,05 [-3,09; +1,73] | +6,06 [+5,78; +6,34] |
| R2-g1 − S (cộng) | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] |
| R2-g1 − nhánh thứ nhất | -2,50 [-3,86; +0,53] | +5,98 [+5,70; +6,28] |
| R2-g2 − S (cộng) | -0,65 [-1,55; +0,01] | -0,01 [-0,06; +0,05] |
| R2-g2 − nhánh thứ nhất | -3,15 [-4,72; +0,14] | +5,97 [+5,67; +6,29] |
| oracle (chẩn đoán) − S (cộng) | -14,95 [-17,78; -12,15] | +0,23 [+0,16; +0,30] |
| oracle (chẩn đoán) − nhánh thứ nhất | -17,46 [-19,84; -13,19] | +6,21 [+5,92; +6,51] |

Siêu tham số chọn trên phần giữ lại (biên lưới ghi trong ngoặc):

- S (cộng): alpha = 2
- R1-g1: tau = 4, theta = 4, alpha_lo = 2, alpha_hi = 3 (ở biên: tau)
- R1-g2: tau = 3, theta = 5, alpha_lo = 2, alpha_hi = 3
- R1-g3: tau = None, theta = 0.371679, alpha_lo = 2, alpha_hi = 2
- R1-g4: tau = None, theta = 3.31344, alpha_lo = 2, alpha_hi = 3
- R2-g1: tau = 0, g0 = 1, alpha_hi = 2 (ở biên: g0, tau)
- R2-g2: tau = 0.5, g0 = 6, alpha_hi = 3
- oracle (chẩn đoán): alpha_lo = 1, alpha_hi = 2

Kiểm tra bản dựng lại điểm phần giữ lại và test-C (so với Run 9/10):

- DINOv2-B: mAP phần giữ lại − Run 10: 9k L 0.0e+00, LP-G 0.0e+00, AP 4.7e-04; 18k L 0.0e+00, LP-G 0.0e+00, AP 2.0e-03. Điểm test-C − Run 10 (lệch tối đa): 9k L 4.9e-04, LP-G 0.0e+00, AP 7.8e-03; 18k L 4.3e-04, LP-G 0.0e+00, AP 7.8e-03; mAP all test-C − Run 10: 9k L 1.5e-05, LP-G 0.0e+00, AP 0.0e+00, 18k L -2.3e-05, LP-G 0.0e+00, AP 0.0e+00. 72k: L chỉ khớp, mAP phần giữ lại − Run 9 3.6e-06; L khớp lại test-C lệch tối đa 7.0e-04 (mAP all -2.3e-05); LP-G test-C lệch tối đa 0.0e+00.
- DINOv3-B: mAP phần giữ lại − Run 10: 9k L 1.8e-03, LP-G 0.0e+00, AP 3.5e-03; 18k L 5.6e-05, LP-G 0.0e+00, AP -4.5e-04. Điểm test-C − Run 10 (lệch tối đa): 9k L 1.1e-03, LP-G 4.1e-04, AP 1.6e-02; 18k L 1.8e-03, LP-G 3.3e-04, AP 7.8e-03; mAP all test-C − Run 10: 9k L 0.0e+00, LP-G 0.0e+00, AP 0.0e+00, 18k L 0.0e+00, LP-G 0.0e+00, AP 0.0e+00. 72k: L chỉ khớp, mAP phần giữ lại − Run 9 3.5e-04; L khớp lại test-C lệch tối đa 1.4e-02 (mAP all -1.8e-04); LP-G test-C lệch tối đa 0.0e+00.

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

