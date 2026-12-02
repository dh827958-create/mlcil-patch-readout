# KẾT QUẢ RUN 18: tinh chỉnh tập patch dương không dùng hộp (COCO 9k)

Đầu L[RP 8192] (seed 0, D = 8192, ε và k của Run 10), không huấn luyện. Vòng 0: w^(0) = (S_T + ε)^-1 (μ_c⁺ − μ) (= w của Run 10). Vòng r ≥ 1: với mỗi lớp c và mỗi ảnh dương, chấm patch bằng hướng của vòng trước, giữ ρ phần patch điểm cao nhất của ảnh, μ_c⁺(ρ) = trung bình φ trên các patch giữ lại (gộp mọi ảnh dương), giải lại với cùng S_T, μ, ε. G: hướng chấm toàn cục (vòng 2 dùng w^(1)). L: hướng chấm cục bộ theo task B0-C10, (S_t + ε_t)^-1 (μ_c⁺(·) − μ_t), S_t, μ_t trên mọi ảnh khớp có ≥ 1 lớp của task t (ε_t = ε·tr(S_t)/d; vòng 2 dùng hướng cục bộ của μ_c⁺ vòng 1); lời giải cuối dùng S_T, μ toàn cục. Lưới ρ ∈ {5, 10, 25, 50} % × số vòng {1, 2}; chọn theo mAP phần giữ lại của nhánh patch riêng (k của Run 10), cho từng backbone và từng bản. Phần giữ lại 9k (1.793 / 1.783 ảnh), test-C 10.000 ảnh. Ghép: z(nhánh nền) + α·z(nhánh patch), thống kê z và α chọn trên phần giữ lại (lưới α của Run 10 S); α = 1 cho AP. Ridge G tính lại (λ của Run 10); LP-G, AP: điểm 9k đã lưu của Run 16. KTC: bootstrap ghép cặp có trọng số, 1.000 lần, RandomState(0). mAP (%).

Mã: `kaggle/run18/` (`r18.py`, `make_r18.py`, `r18_combine.py`, `make_r18c.py`, `r18_report.py`). Đầu ra: `kaggle/run18/out/`. Số liệu đầy đủ (kể cả KTC): `results/run18.json`.

## Dự đoán (test-C, biến thể được chọn của mỗi bản)

| Dự đoán | Bản | DINOv2-B | DINOv3-B |
|---|---|---|---|
| P1: trung vị cos-S(w tinh chỉnh, w^obj) ≥ 0,70 | G | (đang chạy) | ĐÚNG (0,82; w: 0,59) |
| P1: trung vị cos-S(w tinh chỉnh, w^obj) ≥ 0,70 | L | (đang chạy) | ĐÚNG (0,79; w: 0,59) |
| P2: R = (ref − w)/(w^obj − w), nhánh patch, nhóm 1 lớp, trong 30–60 % | G | (đang chạy) | SAI (−11,6 %) |
| P2: R = (ref − w)/(w^obj − w), nhánh patch, nhóm 1 lớp, trong 30–60 % | L | (đang chạy) | SAI (−36,2 %) |
| P3: small giảm, nhưng ít hơn bản hộp (−3,69 / −6,43) | G | (đang chạy) | SAI (+2,84; hộp −6,43) |
| P3: small giảm, nhưng ít hơn bản hộp (−3,69 / −6,43) | L | (đang chạy) | SAI (+5,23; hộp −6,43) |
| P4: nhánh patch, all: ref − w trong [−0,3; +1,0] | G | (đang chạy) | SAI (+1,86) |
| P4: nhánh patch, all: ref − w trong [−0,3; +1,0] | L | (đang chạy) | SAI (+2,25) |
| P5: Ridge+PB, all: giảm không quá 0,1 | G | (đang chạy) | ĐÚNG (+2,69) |
| P5: Ridge+PB, all: giảm không quá 0,1 | L | (đang chạy) | ĐÚNG (+2,88) |
| P6: \|L − G\| ≤ 0,3 (nhánh patch, all) | – | (đang chạy) | SAI (+0,38) |
| P7: vòng 2 thêm < 0,3 so với vòng 1 (ρ được chọn; test-C, all) | G | (đang chạy) | ĐÚNG (−0,46; phần giữ lại −0,54) |
| P7: vòng 2 thêm < 0,3 so với vòng 1 (ρ được chọn; test-C, all) | L | (đang chạy) | ĐÚNG (+0,00; phần giữ lại −0,30) |
| P8: L tăng dần = giải một lần, \|hiệu mAP\| < 1e-3 (test-C, all) | L | (đang chạy) | ĐÚNG (-9.9e-05) |

## Ngưỡng dừng

ĐẠT nếu ở cả hai backbone: R ≥ 50 %, và Δall ≥ 0 cho cả nhánh patch riêng và Ridge+PB.

| Bản | DINOv2-B | DINOv3-B | Kết luận |
|---|---|---|---|
| G | (đang chạy) | R −11,6 %; patch +1,86; Ridge+PB +2,69 → không đạt | – |
| L | (đang chạy) | R −36,2 %; patch +2,25; Ridge+PB +2,88 → không đạt | – |

Theo yêu cầu: dừng ở đây, không chạy 18k, không thử thêm quy tắc hay lưới khác.

## DINOv2-B

(đang chạy)

## DINOv3-B

- Biến thể được chọn: **G**: ρ = 5 %, 1 vòng (mAP phần giữ lại 85,56); **L**: ρ = 5 %, 1 vòng (85,78). Ở biên lưới: G ρ có, số vòng không; L ρ có, số vòng không.
- ε = 0,1, k = 1 (Run 10, dùng cho w và mọi biến thể tinh chỉnh). w^obj: ε chọn lại trên phần giữ lại = 0,01 (k = 1; Run 16 B: 0,01); cos-S dùng ε = 0,1.
- Số ảnh: khớp 7.182, giữ lại 1.783, test-C 10.000; 784 patch/ảnh. Số ảnh dương trung bình mỗi lớp 265,3.
- Số patch giữ lại trung bình mỗi lớp (trên mọi ảnh dương): ρ 5 %: 10.345 (39 patch/ảnh); ρ 10 %: 20.690 (78 patch/ảnh); ρ 25 %: 51.991 (196 patch/ảnh); ρ 50 %: 103.983 (392 patch/ảnh) (như nhau cho G, L và hai vòng).
- Thời gian (T4×2): thống kê 45 phút; vòng 0 31 s; vòng 1 1,7 phút; vòng 1+2 2,4 phút; phần giữ lại 3,6 phút; test-C 13,4 phút; tổng 1,09 giờ. Trạng thái: OK.

Kiểm tra:

| Kiểm tra | Giá trị |
|---|---|
| mAP phần giữ lại của w − Run 10 | +0.0e+00 |
| điểm test-C của w − Run 10 (lệch tối đa) | 0.0e+00 |
| Ridge G: mAP phần giữ lại − Run 10 | +0.0e+00 |
| Ridge G: điểm test-C − Run 10 (lệch tối đa) | 0.0e+00 |
| cos nhỏ nhất CLS test-C chạy lại / đã lưu | 0.9999999 |
| thống kê tăng dần (dedup theo task) − một lần: S (tương đối), μ (tương đối), số patch | 2.4e-06, 4.2e-17, 0 |
| số patch giữ lại = k_ρ × số ảnh dương (lệch tối đa) | 0 |
| w^obj test-C, Run 18 − Run 16 B: lệch tối đa ≤ 1e-3 × độ lệch chuẩn (5.0e-02) và \|hiệu mAP all\| ≤ 0,01 (ngưỡng đã đổi, xem dưới) | 5.2e-03; +1.6e-05 (đạt) |
| điểm phần giữ lại của w − Run 16 (hold_L, lệch tối đa) | 2.6e-04 |

**Ngưỡng kiểm w^obj đã đổi.** Ngưỡng ban đầu (lệch tuyệt đối tối đa ≤ 1e-3 so với điểm test-C đã lưu của Run 16 B) không đạt ở DINOv3-B (5,2e-3), phần ghép dừng (`out/mlcil-run18c-dinov3b-loi1/`). Lý do đổi: lệch tương đối chỉ ~3e-6, cùng cỡ với đầu w; lệch tuyệt đối lớn hơn vì thang điểm của w^obj lớn hơn; mAP all trùng; chính hai bản đã lưu của đầu w (Run 16 B và bản dựng lại Run 16) cũng lệch nhau ~1,1e-3. Theo quyết định của người dùng, ngưỡng mới: lệch tối đa ≤ 1e-3 × độ lệch chuẩn của điểm w^obj Run 18 và |hiệu mAP all| ≤ 0,01, áp dụng cho cả hai backbone; phần ghép dùng điểm w^obj của Run 18 (không trộn điểm của Run 16 B).

Độ lớn chênh lệch (test-C):

| So sánh | lệch tuyệt đối tối đa | phân vị 99,9 % | lệch tương đối tối đa | độ lệch chuẩn điểm | mAP all (hai bên) | hiệu mAP |
|---|---|---|---|---|---|---|
| w^obj: Run 18 − Run 16 B | 5.2e-03 | 6.1e-04 | 3.0e-06 | 49,94 | 83.9361 / 83.9361 | +1.6e-05 |
| w: Run 18 − Run 16 B | 4.7e-04 | 8.4e-05 | 2.4e-06 | 7,59 | 83.1129 / 83.1129 | +1.2e-05 |
| w: Run 16 B − Run 16 (bản dựng lại) | 1.1e-03 | 5.7e-05 | 5.5e-06 | 7,59 | 83.1129 / 83.1129 | -1.4e-05 |

### 6. Bảng phần giữ lại (mAP nhánh patch riêng, k của Run 10)

w: 83,74; w^obj (ε 0,01, k = 1): 85,34.

| Bản | Vòng | ρ 5 % | ρ 10 % | ρ 25 % | ρ 50 % |
|---|---|---|---|---|---|
| G | 1 | **85,56** | 85,40 | 85,08 | 84,63 |
| G | 2 | 85,02 | 85,01 | 84,74 | 84,32 |
| L | 1 | **85,78** | 85,54 | 85,48 | 84,64 |
| L | 2 | 85,49 | 85,54 | 85,29 | 84,40 |
| L tăng dần | 1 | 85,78 | 85,54 | 85,48 | 84,64 |
| L tăng dần | 2 | 85,49 | 85,54 | 85,29 | 84,40 |

(In đậm: biến thể được chọn.)

### 1. Nhánh patch riêng (test-C)

| Đầu | all | 1 | 2 | 3–4 | 5+ | small | medium | large |
|---|---|---|---|---|---|---|---|---|
| w (Run 10) | 83,11 | 68,49 | 69,43 | 72,19 | 63,36 | 37,90 | 73,44 | 80,32 |
| tinh chỉnh G | 84,98 | 67,35 | 71,71 | 75,54 | 67,94 | 40,75 | 79,29 | 82,73 |
| tinh chỉnh L | 85,36 | 64,96 | 71,43 | 75,32 | 68,79 | 43,13 | 79,64 | 82,49 |
| w^obj (hộp, tính lại như Run 16 B) | 83,94 | 78,26 | 77,63 | 75,94 | 65,46 | 31,47 | 78,12 | 92,16 |

### 2. Ghép với nhánh nền (test-C; α chọn trên phần giữ lại, AP: α = 1)

| Ghép | Nhánh patch | all | 1 lớp | α |
|---|---|---|---|---|
| Ridge+PB | w (Run 10) | 83,49 | 69,43 | 2 |
| Ridge+PB | tinh chỉnh G | 86,17 | 72,80 | 2 |
| Ridge+PB | tinh chỉnh L | 86,37 | 73,35 | 2 |
| Ridge+PB | w^obj (hộp, tính lại như Run 16 B) | 85,42 | 78,47 | 1,5 |
| LP+PB | w (Run 10) | 83,86 | 70,32 | 2 |
| LP+PB | tinh chỉnh G | 86,32 | 73,94 | 2 |
| LP+PB | tinh chỉnh L | 86,51 | 74,75 | 1,5 |
| LP+PB | w^obj (hộp, tính lại như Run 16 B) | 85,46 | 79,56 | 1,5 |
| AP+PB | w (Run 10) | 86,42 | 75,70 | 1 |
| AP+PB | tinh chỉnh G | 87,43 | 75,74 | 1 |
| AP+PB | tinh chỉnh L | 87,54 | 76,74 | 1 |
| AP+PB | w^obj (hộp, tính lại như Run 16 B) | 86,98 | 82,71 | 1 |

### 3. KTC 95 % của tinh chỉnh − w

| Ô | Nhóm | G − w | L − w |
|---|---|---|---|
| nhánh patch | all | +1,86 [+1,53; +2,15] | +2,25 [+1,84; +2,56] |
| nhánh patch | 1 | −1,14 [−4,84; +1,06] | −3,53 [−6,74; −0,83] |
| nhánh patch | 2 | +2,27 [+1,36; +3,37] | +2,00 [+1,00; +3,12] |
| nhánh patch | 3–4 | +3,35 [+2,63; +4,01] | +3,13 [+2,45; +3,78] |
| nhánh patch | 5+ | +4,58 [+3,62; +5,46] | +5,43 [+4,29; +6,42] |
| nhánh patch | small | +2,84 [+1,99; +4,96] | +5,23 [+4,17; +6,37] |
| nhánh patch | medium | +5,85 [+5,17; +6,40] | +6,20 [+5,43; +6,79] |
| nhánh patch | large | +2,41 [+1,17; +3,61] | +2,17 [+0,85; +3,43] |
| Ridge+PB | all | +2,69 [+2,45; +2,92] | +2,88 [+2,64; +3,14] |
| Ridge+PB | 1 | +3,37 [+0,15; +4,84] | +3,92 [+0,53; +5,65] |
| LP+PB | all | +2,46 [+2,21; +2,69] | +2,65 [+2,43; +2,89] |
| LP+PB | 1 | +3,61 [−0,11; +4,65] | +4,42 [+1,18; +5,94] |
| AP+PB | all | +1,00 [+0,84; +1,18] | +1,11 [+0,94; +1,28] |
| AP+PB | 1 | +0,04 [−3,04; +1,93] | +1,04 [−1,96; +3,05] |

### 4. R = (ref − w) / (w^obj − w), nhánh patch, nhóm 1 lớp

w^obj − w (nhóm 1 lớp) = +9,77 (Run 16 B: +14,03 / +9,77).

| Bản | ref − w | R |
|---|---|---|
| G | −1,14 | −11,6 % |
| L | −3,53 | −36,2 % |

### 5. cos-S với hướng chỉ-vật (w^obj, ε = 0,1), trung vị trên 80 lớp

| Đầu | trung vị | tứ phân vị 25 / 75 % |
|---|---|---|
| w (Run 16 B: 0,59) | 0,59 | 0,44 / 0,72 |
| tinh chỉnh G (G r1 rho0.05) | 0,82 | 0,74 / 0,85 |
| tinh chỉnh L (L r1 rho0.05) | 0,79 | 0,67 / 0,85 |

Trung vị cos-S của mọi biến thể (vòng 1 / vòng 2):

| Bản | ρ 5 % | ρ 10 % | ρ 25 % | ρ 50 % |
|---|---|---|---|---|
| G | 0,82 / 0,78 | 0,83 / 0,82 | 0,80 / 0,81 | 0,72 / 0,72 |
| L | 0,79 / 0,78 | 0,79 / 0,81 | 0,76 / 0,77 | 0,69 / 0,71 |

### Chi tiết P7, P8

| Bản | ρ | vòng 1 (test-C, all) | vòng 2 | hiệu |
|---|---|---|---|---|
| G | 5 % | 84,98 | 84,52 | −0,46 |
| L | 5 % | 85,36 | 85,36 | +0,00 |

L tăng dần − giải một lần: mAP test-C (biến thể được chọn) -9.9e-05; mAP phần giữ lại, mọi biến thể: tối đa 1.5e-04; lệch trọng số tương đối tối đa 8.3e-05.

## Sai lệch so với prompt

1. **Test-C chấm bằng một lượt backbone.** Patch của test-C không được lưu, nên điểm test-C của mọi đầu (w, w^obj, 16 biến thể G / L, 8 biến thể L tăng dần) và Ridge G lấy từ một lượt backbone trong notebook (như Run 16 B). Điểm của w và Ridge G được đối chiếu với điểm đã lưu của Run 10 (bảng kiểm tra).
2. **Kiểm tra "L tăng dần = giải một lần".** Thống kê S, μ của bản tăng dần được cộng theo task (khối dedup của từng task B0-C10, theo thứ tự task) rồi giải với μ_c⁺(ρ) của bản L. Vì giới hạn bộ nhớ GPU, phần S·S^T của các task được cộng dồn vào một bộ tích luỹ chung (từng khối task cộng lần lượt), không giữ riêng từng task; số patch và tổng φ giữ riêng từng task.
3. **Giải hệ tuyến tính** bằng một lần phân rã LU của S_T + ε rồi giải cho mọi vế phải (cùng thuật toán với `torch.linalg.solve` của Run 10); kiểm tra: mAP phần giữ lại và điểm test-C của w khớp Run 10.
4. **Ghép, nhóm, KTC chạy trên CPU Kaggle** (`r18_combine.py`, notebook `mlcil-run18c-*`) từ điểm đã lưu của notebook GPU; LP-G và AP lấy từ `run16_9k_<backbone>_scores.npz` (Run 16, cùng ảnh phần giữ lại / test-C, đã kiểm id).
5. **Dự đoán và ngưỡng dừng báo riêng cho từng bản (G, L).** P1–P5, P7 và ngưỡng dừng tính cho cả hai bản; P6 và P8 là một ô mỗi backbone. P3 so với số của Run 16 B ghi trong prompt (−3,69 / −6,43); hiệu w^obj − w tính lại ở đây cũng được lưu.
6. **P7** chấm trên test-C ở ρ được chọn của mỗi bản (vòng 2 − vòng 1, nhóm all); hiệu trên phần giữ lại ghi kèm.
7. **Tài khoản chạy:** do hai tài khoản giữ đầu ra Run 10 gần hết quota GPU, notebook chạy trên tài khoản khác với bản sao dữ liệu Run 10 9k ở dạng dataset riêng tư (cùng tệp, đã kiểm qua các phép đối chiếu với Run 10 ở trên).
8. **Ngưỡng kiểm w^obj đã đổi (theo quyết định của người dùng sau lần chạy ghép đầu tiên của DINOv3-B).** Ngưỡng ban đầu: điểm test-C của w^obj tính lại lệch điểm đã lưu của Run 16 B tối đa 1e-3; DINOv3-B lệch 5,2e-3 nên phần ghép dừng. Ngưỡng mới cho cả hai backbone: lệch tối đa ≤ 1e-3 × độ lệch chuẩn của điểm w^obj (Run 18) và |hiệu mAP all| ≤ 0,01. Lý do và bảng độ lớn chênh lệch: mục "Kiểm tra" của từng backbone. Phần ghép dùng điểm w^obj của Run 18, không trộn với điểm của Run 16 B.
9. **ρ được chọn nằm ở biên lưới** khi xảy ra (ghi trong mục từng backbone). Không mở rộng lưới, theo yêu cầu.
10. **DINOv2-B chạy ba lần.** Lần 1 và lần 2 lỗi CUDA "unspecified launch failure" ở cùng một chỗ: bước gộp tổng của hai GPU ngay sau lượt thống kê (log: `out/mlcil-run18-dino-loi1/`, `out/mlcil-run18-dino-loi2/`). Lần 2 đã thêm đồng bộ GPU ở cuối mỗi luồng (không có lỗi trong luồng), nên lỗi nằm ở bước gộp (sao chép chéo GPU / giải phóng bộ nhớ đệm). Lần 3: mỗi luồng tự chép tổng của mình về CPU, gộp trên CPU rồi mới đưa lên GPU 0; không đổi phép tính. DINOv3-B chạy bằng mã trước sửa đổi (lần 1, không lỗi).
