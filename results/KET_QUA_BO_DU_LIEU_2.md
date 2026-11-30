# Run 3: bộ dữ liệu thứ hai (Objects365 v2, phần val), không học liên tục

## Thiết lập

- **Dữ liệu:** Kaggle `jacoubreacher/obj365val`, gồm 80.000 ảnh và file chú thích `zhiyuan_objv2_val.json` (1,24 triệu khung, 365 lớp). File chú thích tải từ nguồn chính thức cũng giống hệt (đã kiểm). Không cần chuyển sang VOC.
- **Ảnh đủ điều kiện:** 79.578 ảnh có ít nhất một khung không phải crowd.
- **Chia tập:** ngẫu nhiên theo mã ảnh, seed 0. 20.000 ảnh học và 10.000 ảnh chấm, không trùng nhau. Phần giữ lại cố định theo ảnh là 4.000 ảnh (20% tập học, seed 0).
- **Danh sách chia tập:** `data/o365_run3_lists.npz` (sha256 b75a9dd1…) và bản chỉ chứa mã ảnh `data/o365_run3_lists_ids.npz` (bản này được nhúng vào notebook).
- **Checksum danh sách:** tập học bec0680f…, tập chấm da2ce9d2…, phần giữ lại e6636529…. Notebook in lại các checksum này khi chạy và đều khớp.
- **Lớp được chấm:** 305 trên 365 lớp (lớp có ít nhất 20 ảnh dương trong tập chấm).
- **Kích cỡ:** theo diện tích khung lớn nhất của lớp chia cho diện tích ảnh: nhỏ < 0,33%, vừa 0,33–3%, lớn ≥ 3%. Đây là **khung, không phải mask**.
- **Thuật toán:** như NB4. Ảnh kéo về 448×448, PCA-256 khớp trên patch của 2.000 ảnh học. Lưới λ/eps/b/α như NB4, chọn trên phần giữ lại rồi khớp lại trên 20.000 ảnh. Riêng L dùng k = 1 cố định, theo đúng prompt.

## DINOv2-B/14 reg (fp16)

**Siêu tham số chọn trên phần giữ lại:**

- λ của (1) CLS ridge: 0.001
- λ của G: 0.01
- eps của L: 1e-07 (k = 1)
- b của U4: -0.25
- α của S: 1.0

**Thời gian chạy:** 23 phút (2 GPU T4). **Dung lượng output:** 7.55 GB. **Phương sai PCA giữ lại:** 0.759.

**mAP / AUROC trên tập chấm (10.000 ảnh):**

| Phương pháp | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| (1) CLS ridge | 14.63 / 84.79 | 29.17 / 91.04 | 43.07 / 93.29 | 40.10 / 90.88 | 46.90 / 91.79 |
| (1) 1_rp2048 | 14.44 / 83.90 | 28.85 / 90.05 | 42.08 / 91.98 | 39.59 / 89.80 | 46.26 / 90.76 |
| (1) 1_rp10000 | 14.95 / 85.07 | 29.99 / 91.23 | 43.14 / 93.36 | 40.96 / 91.10 | 47.69 / 91.96 |
| (2) G | 14.99 / 85.58 | 31.34 / 92.25 | 47.76 / 95.14 | 43.22 / 92.24 | 50.34 / 93.02 |
| (4) L | 14.15 / 91.65 | 27.78 / 95.46 | 34.48 / 95.27 | 39.29 / 95.48 | 44.45 / 95.82 |
| S | 16.01 / 91.24 | 33.29 / 95.70 | 47.41 / 96.27 | 45.66 / 95.63 | 52.34 / 96.07 |
| U4 | 15.34 / 90.68 | 32.83 / 95.36 | 48.02 / 96.08 | 44.97 / 95.31 | 51.83 / 95.77 |

Số lớp được chấm theo nhóm: 295 / 305 / 297 / 305 / 305.

**Khoảng tin cậy 95% (bootstrap ghép cặp, 1.000 lần):**

| Hiệu | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| U4 - G | +0.36 [+0.05, +0.68] | +1.49 [+1.22, +1.75] | +0.25 [+0.10, +0.40] | +1.75 [+1.50, +1.98] | +1.49 [+1.33, +1.64] |
| U4 - S | -0.67 [-1.01, -0.35] | -0.46 [-0.74, -0.14] | +0.61 [+0.24, +1.06] | -0.68 [-0.87, -0.46] | -0.51 [-0.66, -0.35] |

**Dự đoán:**

| Dự đoán | Kết quả |
|---|---|
| O1: U4 − G, vừa ≥ +2,0 | SAI (+1.49) |
| O2: U4 − G, không lớn nhất ≥ +1,5 | ĐÚNG (+1.75) |
| O3: U4 − G, tất cả ≥ +1,0 | ĐÚNG (+1.49) |
| O4: U4 − G, lớn ≥ −0,7 | ĐÚNG (+0.25) |
| O5: U4 ≥ S, tất cả | SAI (-0.51) |

## DINOv3-B/16 (fp32)

**Siêu tham số chọn trên phần giữ lại:**

- λ của (1) CLS ridge: 0.01
- λ của G: 0.01
- eps của L: 1e-06 (k = 1)
- b của U4: -0.25
- α của S: 1.0

**Thời gian chạy:** 34 phút (2 GPU T4). **Dung lượng output:** 5.83 GB. **Phương sai PCA giữ lại:** 0.828.

**mAP / AUROC trên tập chấm (10.000 ảnh):**

| Phương pháp | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| (1) CLS ridge | 14.74 / 86.86 | 29.93 / 92.25 | 43.66 / 94.41 | 41.44 / 92.18 | 48.40 / 92.99 |
| (1) 1_rp2048 | 14.32 / 85.01 | 29.75 / 90.98 | 42.58 / 93.19 | 40.55 / 90.93 | 47.37 / 91.84 |
| (1) 1_rp10000 | 15.08 / 86.76 | 31.01 / 92.31 | 43.73 / 94.45 | 42.24 / 92.27 | 49.09 / 92.99 |
| (2) G | 14.65 / 86.95 | 30.62 / 92.80 | 46.31 / 95.39 | 42.59 / 92.65 | 49.85 / 93.39 |
| (4) L | 13.59 / 90.88 | 28.64 / 95.71 | 37.82 / 95.77 | 40.39 / 95.40 | 46.03 / 95.78 |
| S | 15.22 / 90.97 | 32.42 / 95.80 | 46.70 / 96.51 | 44.82 / 95.47 | 51.70 / 95.90 |
| U4 | 14.73 / 90.01 | 32.21 / 95.45 | 46.94 / 96.35 | 44.39 / 95.10 | 51.33 / 95.56 |

Số lớp được chấm theo nhóm: 295 / 305 / 297 / 305 / 305.

**Khoảng tin cậy 95% (bootstrap ghép cặp, 1.000 lần):**

| Hiệu | nhỏ | vừa | lớn | không lớn nhất | tất cả |
|---|---|---|---|---|---|
| U4 - G | +0.07 [-0.24, +0.36] | +1.59 [+1.36, +1.82] | +0.63 [+0.46, +0.79] | +1.80 [+1.57, +2.01] | +1.48 [+1.33, +1.62] |
| U4 - S | -0.50 [-0.87, -0.11] | -0.21 [-0.50, +0.10] | +0.24 [-0.12, +0.69] | -0.43 [-0.62, -0.22] | -0.37 [-0.52, -0.23] |

**Dự đoán:**

| Dự đoán | Kết quả |
|---|---|
| O1: U4 − G, vừa ≥ +2,0 | SAI (+1.59) |
| O2: U4 − G, không lớn nhất ≥ +1,5 | ĐÚNG (+1.80) |
| O3: U4 − G, tất cả ≥ +1,0 | ĐÚNG (+1.48) |
| O4: U4 − G, lớn ≥ −0,7 | ĐÚNG (+0.63) |
| O5: U4 ≥ S, tất cả | SAI (-0.37) |

## Thống kê tập dữ liệu

- **Số vật trung bình mỗi ảnh:** 13.40 ở tập chấm, 13.32 ở tập học.
- **Tỉ lệ cặp (ảnh, lớp) dương theo nhóm:** nhỏ 22.6%, vừa 37.0%, lớn 40.3%, không phải vật lớn nhất 84.3%.

## Sai lệch so với prompt / ghi chú

- (1) ngoài CLS ridge còn báo hai biến thể RanPAC của NB4 (RP 2048, RP 10000). Bảng dự đoán không dùng hai biến thể này.
- Lần đẩy notebook đầu bị Kaggle từ chối (400 Bad Request) vì notebook nặng 2 MB, do nhúng cả nhãn và tỉ lệ khung. Đã đổi sang chỉ nhúng danh sách mã ảnh. Nhãn, tỉ lệ khung, lớp lớn nhất và tên file được dựng lại trong notebook từ file JSON của dataset, bằng đúng code của `make_lists_o365.py`.
- Mỗi ảnh chỉ đi qua backbone một lần. Có tự kiểm và pilot 300 ảnh như NB1; không có giá trị tràn số hay NaN.
