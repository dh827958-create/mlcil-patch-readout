# KẾT QUẢ RUN 11: so ở cùng dung lượng (mức 18k)

Mức 18k của Run 10 (DINOv2-B: phần {0, 1}; DINOv3-B: phần {0}), cùng giao thức không khớp lại như Run 10. Học từ patch đã lưu của Run 10, không chạy lại backbone cho phần học; test-C chấm bằng một lượt backbone như Run 10. mAP (%) trên test-C; khoảng tin cậy (KTC): bootstrap ghép cặp có trọng số, 1000 lần.

Notebook: `kaggle/run10/r11.py`, `r11_ap.py`, `r11_worker.py`. Đầu ra: `kaggle/run10/out/mlcil-run11-{dino,dinov3b}/`.

## Dự đoán (nhóm all)

| | DINOv2-B | DINOv3-B |
|---|---|---|
| C1: L[RP 8192] − AP-S ≥ 0 | ĐÚNG (+0,32) | SAI (-0,55) |
| AP-S − AP-L (chỉ báo số) | -0,95 | -1,02 |
| L[RP 8192] − AP-M (chỉ báo số) | -0,36 | -1,15 |

## Số tham số

| Phương pháp | Tham số học | Cấu hình |
|---|---|---|
| L[V0 PCA-256] | 20.480 | 256 × 80; cơ sở PCA 768 × 256 cố định (196.608). không học |
| L[V2 gốc 768] | 61.440 | 768 × 80 |
| L[RP 8192] | 655.360 | 8192 × 80; ma trận chiếu ngẫu nhiên 768 × 8192 cố định (6.291.456). không học |
| AP-S | 679.632 | chiếu tuyến tính 768 → 256 (áp cho CLS và patch). 4 head (64 chiều/head). MLP ×1.5 |
| AP-M | 1.511.120 | chiếu tuyến tính 768 → 384. 6 head. MLP ×2 |
| AP-L | 7.151.696 | bản Run 10: 768 chiều. 12 head. MLP ×4. không chiếu |

## DINOv2-B

test-C, theo thứ tự small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| L[V0] | 37,22 / 67,13 / 69,30 / 70,44 / 78,51 |
| L[V2] | 41,27 / 75,21 / 80,72 / 77,12 / 84,59 |
| L[V3-8192] | 44,34 / 78,86 / 84,69 / 79,79 / 86,82 |
| AP-S | 47,49 / 78,08 / 86,05 / 78,67 / 86,51 |
| AP-M | 48,86 / 78,84 / 87,13 / 79,53 / 87,18 |
| AP-L | 48,46 / 79,80 / 86,92 / 80,09 / 87,45 |

KTC:

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| L[V3-8192] - AP-S | [-4,71; -1,65] | [-0,29; 1,64] | [-2,76; 0,40] | [0,32; 1,82] | [-0,16; 0,78] |
| L[V3-8192] - AP-M | [-6,22; -2,83] | [-0,98; 0,84] | [-3,69; -0,88] | [-0,56; 1,00] | [-0,82; 0,11] |
| L[V3-8192] - AP-L | [-5,80; -2,52] | [-1,89; -0,14] | [-3,58; -0,69] | [-1,09; 0,36] | [-1,11; -0,20] |
| AP-S - AP-L | [-2,38; 0,40] | [-2,52; -0,95] | [-1,68; -0,09] | [-1,98; -0,92] | [-1,30; -0,61] |

Cấu hình AP được chọn trên phần giữ lại (lưới lr {1e-4, 3e-4, 1e-3}, 30 epoch):

| Bản | lr | epoch | mAP holdout | lr ở biên lưới | epoch ở biên |
|---|---|---|---|---|---|
| AP-S | 0.001 | 8 | 87,16 | có | không |
| AP-M | 0.0003 | 12 | 87,51 | không | không |
| AP-L | 0.0003 | 6 | 87,76 | không | không |

AP-L huấn luyện lại ở đây (chỉ để đo thời gian) chọn lr 0.0003, epoch 6, holdout 87,76; Run 10 chọn lr 0.0003, epoch 6, holdout 87,76. mAP của AP-L trong bảng là số của Run 10.

Thời gian học (giây-GPU, T4):

| Phương pháp | Cả lưới | Cấu hình chọn, 30 epoch | Cấu hình chọn, đến epoch chọn |
|---|---|---|---|
| AP-S | 484,10 | 173,60 | 46,30 |
| AP-M | 696,40 | 247,30 | 98,90 |
| AP-L | 1232,80 | 473,70 | 94,70 |
| L[RP 8192] (1 GPU) | cộng dồn 512,20 + giải 8 eps 14,39 | — | — |
| L[V2] (1 GPU) | cộng dồn 9,50 + giải 8 eps 0,08 | — | — |

Đọc patch từ đĩa cho phần đo L: 49,20 s (không tính vào trên), Tổng notebook: 4585 s. CLS test-C chạy lại so với CLS đã lưu: cosine tối thiểu 0.9999999.

## DINOv3-B

test-C, theo thứ tự small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| L[V0] | 33,25 / 66,27 / 71,46 / 68,97 / 78,36 |
| L[V2] | 35,88 / 71,84 / 79,66 / 73,52 / 82,38 |
| L[V3-8192] | 39,06 / 75,39 / 82,74 / 76,24 / 84,41 |
| AP-S | 44,80 / 75,83 / 82,40 / 76,31 / 84,96 |
| AP-M | 46,69 / 76,68 / 83,93 / 77,29 / 85,56 |
| AP-L | 45,47 / 77,21 / 84,79 / 77,76 / 85,98 |

KTC:

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| L[V3-8192] - AP-S | [-7,48; -4,41] | [-1,44; 0,55] | [-1,53; 1,40] | [-0,82; 0,70] | [-1,04; -0,05] |
| L[V3-8192] - AP-M | [-9,38; -6,27] | [-2,29; -0,23] | [-2,79; 0,35] | [-1,84; -0,25] | [-1,61; -0,66] |
| L[V3-8192] - AP-L | [-8,19; -5,07] | [-2,60; -0,89] | [-3,48; -0,71] | [-2,24; -0,78] | [-2,00; -1,11] |
| AP-S - AP-L | [-1,79; 0,30] | [-2,17; -0,58] | [-3,35; -1,10] | [-1,94; -0,91] | [-1,39; -0,67] |

Cấu hình AP được chọn trên phần giữ lại (lưới lr {1e-4, 3e-4, 1e-3}, 30 epoch):

| Bản | lr | epoch | mAP holdout | lr ở biên lưới | epoch ở biên |
|---|---|---|---|---|---|
| AP-S | 0.0003 | 12 | 85,15 | không | không |
| AP-M | 0.0003 | 12 | 86,37 | không | không |
| AP-L | 0.0001 | 12 | 87,23 | có | không |

AP-L huấn luyện lại ở đây (chỉ để đo thời gian) chọn lr 0.0001, epoch 12, holdout 87,23; Run 10 chọn lr 0.0001, epoch 12, holdout 87,23. mAP của AP-L trong bảng là số của Run 10.

Thời gian học (giây-GPU, T4):

| Phương pháp | Cả lưới | Cấu hình chọn, 30 epoch | Cấu hình chọn, đến epoch chọn |
|---|---|---|---|
| AP-S | 350,70 | 115,90 | 46,40 |
| AP-M | 520,20 | 181,30 | 72,50 |
| AP-L | 881,20 | 275,90 | 110,40 |
| L[RP 8192] (1 GPU) | cộng dồn 373,10 + giải 8 eps 14,10 | — | — |
| L[V2] (1 GPU) | cộng dồn 6,60 + giải 8 eps 0,08 | — | — |

Đọc patch từ đĩa cho phần đo L: 39,40 s (không tính vào trên), Tổng notebook: 3344 s. CLS test-C chạy lại so với CLS đã lưu: cosine tối thiểu 0.9999999.

## Sai lệch so với prompt

1. **Biến thể L.** Theo tin nhắn sửa của người dùng ("sửa Run 9: bỏ mục tùy chọn V3 RP 16384; biến thể đầu L chỉ còn V0, V2, V3 RP 8192"), mình hiểu là sửa Run 11 vì không có Run 9 trong phiên. Báo L[V0], L[V2], L[RP 8192]; bỏ L[RP 4096] và ablation RP 16384.
2. **Điểm L** lấy từ điểm test-C đã lưu của Run 10 (mức 18k, cùng giao thức); thời gian cộng dồn và giải của L đo lại ở đây trên 1 GPU, trên ảnh fit của mức 18k.
3. **AP-L** (7,15 triệu) dùng lại số của Run 10. Bản này được huấn luyện lại trong notebook chỉ để đo thời gian; cấu hình chọn được ghi ở trên để đối chiếu.
4. **Kiến trúc AP-S, AP-M:** lớp chiếu tuyến tính 768 → d áp cho cả CLS và patch, trước LayerNorm của khối cross-attention; số head giữ 64 chiều/head; MLP giảm tỉ lệ (×1,5 và ×2), không bỏ MLP.
5. **Đo thời gian AP:** chín mô hình (3 bản × 3 lr) học cùng một luồng dữ liệu trên hai GPU. Thời gian từng mô hình đo bằng CUDA event quanh bước học của chính nó: chỉ phần tính toán GPU, không gồm đọc đĩa và chuyển dữ liệu dùng chung. Thời gian "đến epoch chọn" = thời gian 30 epoch × epoch chọn / 30.
