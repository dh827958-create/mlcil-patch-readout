# Run 4: mốc linear probe trên feature đóng băng

## Thiết lập

- **Dữ liệu:** feature [CLS + trung bình patch] đã lưu của tập con 20.000 ảnh học và val chưa dùng (30.137 ảnh). Không trích feature mới.
- **Phần giữ lại:** 20% cố định của NB4 seed 0 (RandomState(1000)).
- **LP-G** (1536 → 80) và **LP-CLS** (768 → 80):
  - Hàm mất mát BCE theo từng lớp; AdamW; batch 256; seed 0.
  - 100 epoch, lịch cosine theo từng bước, không warm-up.
  - Chuẩn hóa từng chiều feature.
  - Lưới lr {1e-4, 3e-4, 1e-3, 3e-3} × wd {0, 1e-4, 1e-2}. Chọn cấu hình và epoch (chấm mỗi 5 epoch) theo mAP trên phần giữ lại, rồi huấn luyện lại trên toàn bộ 20.000 ảnh.
- **U4[LP]** = max(z_LP, z_L + b), với đầu L của NB4. z_LP lấy theo thống kê trên phần giữ lại của mô hình khớp trên 80%. b chọn trên phần giữ lại theo lưới của NB4.
- **(1), (2) G, (4) L, U4:** mô hình NB4 seed 0, giống hệt NB7.
- **Chạy trên:** notebook CPU của Kaggle (4 vCPU), không dùng GPU.

## DINOv2-B/14 reg

**Cấu hình đã chọn:**

- LP-G: lr 0.001, wd 0.0, 100 epoch (mAP trên phần giữ lại 81.53).
- LP-CLS: lr 0.001, wd 0.0, 95 epoch (77.63).
- b của U4[LP]: -0.75.

**Kiểm tra:**

- Đầu NB4 tái tạo NB7: chênh mAP lớn nhất 6.9e-06.
- Đầu L khớp lại trên 80%: thống kê z trên phần giữ lại khớp NB4 (sai số tương đối của độ lệch chuẩn 6.1e-06).
- Bootstrap theo trọng số khớp chính xác: sai số 4e-16.

**Thời gian chạy:** 139 phút. Trong đó khớp lại L mất 64 phút, bootstrap 65 phút, chọn và huấn luyện lại hai LP 10 phút.

**mAP trên val chưa dùng:**

| Phương pháp | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| (1) CLS ridge | 31.41 | 62.73 | 74.80 | 64.25 | 76.88 |
| LP-CLS | 31.87 | 63.90 | 76.80 | 65.06 | 77.61 |
| (2) G | 33.23 | 67.13 | 81.58 | 69.67 | 81.14 |
| LP-G | 32.49 | 67.90 | 83.53 | 70.08 | 81.62 |
| (4) L | 32.92 | 65.47 | 67.50 | 68.71 | 77.50 |
| U4 | 36.02 | 71.72 | 81.15 | 73.69 | 83.15 |
| U4[LP] | 35.73 | 72.01 | 81.93 | 73.83 | 83.27 |

**Khoảng tin cậy 95% (bootstrap ghép cặp, 1.000 lần):**

| Hiệu | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| LP-G - G | -0.74 [-1.37, -0.24] | +0.77 [+0.54, +0.96] | +1.94 [+1.61, +2.25] | +0.41 [+0.18, +0.66] | +0.48 [+0.41, +0.56] |
| U4 - LP-G | +3.53 [+2.71, +4.42] | +3.82 [+3.46, +4.23] | -2.37 [-2.73, -1.98] | +3.61 [+3.22, +3.99] | +1.53 [+1.39, +1.70] |
| U4[LP] - LP-G | +3.24 [+2.12, +4.22] | +4.11 [+3.74, +4.49] | -1.59 [-1.95, -1.30] | +3.74 [+3.34, +4.11] | +1.65 [+1.51, +1.80] |

**Dự đoán:**

| Dự đoán | Kết quả |
|---|---|
| L1: U4 − LP-G, vừa ≥ +3,0 | ĐÚNG (+3.82) |
| L2: U4 − LP-G, tất cả ≥ +1,0 | ĐÚNG (+1.53) |
| L3: U4[LP] − LP-G, vừa ≥ +3,0 | ĐÚNG (+4.11) |
| L4: U4[LP] − LP-G, tất cả ≥ +1,0 | ĐÚNG (+1.65) |
| L5: U4[LP] − LP-G, lớn ≥ −0,7 | SAI (-1.59) |

## DINOv3-B/16

**Cấu hình đã chọn:**

- LP-G: lr 0.001, wd 0.0, 100 epoch (mAP trên phần giữ lại 80.88).
- LP-CLS: lr 0.001, wd 0.0, 100 epoch (79.41).
- b của U4[LP]: -0.5.

**Kiểm tra:**

- Đầu NB4 tái tạo NB7: chênh mAP lớn nhất 1.4e-05.
- Đầu L khớp lại trên 80%: thống kê z trên phần giữ lại khớp NB4 (sai số tương đối của độ lệch chuẩn 6.3e-06).
- Bootstrap theo trọng số khớp chính xác: sai số 3e-16.

**Thời gian chạy:** 125 phút. Trong đó khớp lại L mất 48 phút, bootstrap 67 phút, chọn và huấn luyện lại hai LP 10 phút.

**mAP trên val chưa dùng:**

| Phương pháp | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| (1) CLS ridge | 30.09 | 62.68 | 74.76 | 65.36 | 77.78 |
| LP-CLS | 31.35 | 64.79 | 77.06 | 66.83 | 78.93 |
| (2) G | 30.65 | 64.73 | 79.18 | 67.75 | 79.96 |
| LP-G | 30.67 | 65.83 | 81.38 | 68.55 | 80.78 |
| (4) L | 30.28 | 65.40 | 69.42 | 67.90 | 77.86 |
| U4 | 32.96 | 69.69 | 78.65 | 71.42 | 81.97 |
| U4[LP] | 32.99 | 70.31 | 80.15 | 71.84 | 82.34 |

**Khoảng tin cậy 95% (bootstrap ghép cặp, 1.000 lần):**

| Hiệu | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| LP-G - G | +0.02 [-0.37, +0.36] | +1.11 [+0.89, +1.29] | +2.20 [+1.82, +2.45] | +0.81 [+0.61, +1.03] | +0.82 [+0.73, +0.89] |
| U4 - LP-G | +2.29 [+1.62, +3.05] | +3.86 [+3.50, +4.25] | -2.73 [-3.15, -2.28] | +2.86 [+2.52, +3.19] | +1.18 [+1.04, +1.33] |
| U4[LP] - LP-G | +2.32 [+1.63, +3.09] | +4.47 [+4.08, +4.84] | -1.24 [-1.57, -0.96] | +3.29 [+2.95, +3.61] | +1.56 [+1.40, +1.70] |

**Dự đoán:**

| Dự đoán | Kết quả |
|---|---|
| L1: U4 − LP-G, vừa ≥ +3,0 | ĐÚNG (+3.86) |
| L2: U4 − LP-G, tất cả ≥ +1,0 | ĐÚNG (+1.18) |
| L3: U4[LP] − LP-G, vừa ≥ +3,0 | ĐÚNG (+4.47) |
| L4: U4[LP] − LP-G, tất cả ≥ +1,0 | ĐÚNG (+1.56) |
| L5: U4[LP] − LP-G, lớn ≥ −0,7 | SAI (-1.24) |

## Ghi chú / chỗ prompt chưa nói rõ

- **Chuẩn hóa feature khi chọn cấu hình:** dùng trung bình và độ lệch chuẩn của phần 80% đang khớp. Khi huấn luyện lại thì dùng của cả 20.000 ảnh.
- **Huấn luyện lại với số epoch đã chọn:** giữ lịch cosine 100 epoch và dừng ở epoch đã chọn, giống hệt điểm đã chấm trên phần giữ lại.
- **Số epoch chọn được nằm ở biên lưới:** LP-G chọn 100 epoch ở cả hai backbone, tức epoch cuối cùng của lưới. lr chọn được là 1e-3, không ở biên lưới lr.
- **Điểm đã lưu:** LP-G và LP-CLS theo từng ảnh, từng lớp trên val chưa dùng, ở `kaggle/run4/out/mlcil-run4-lp-<bk>/lp_<bk>_unused_val_scores.npz`.
