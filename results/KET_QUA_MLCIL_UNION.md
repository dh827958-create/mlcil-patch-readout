# Kết quả: phép thử "mỗi head tự quyết" (phép hợp G ∪ L) và xác nhận trên val chưa dùng (448x448)

## Thiết lập

- **Hai head:**
  - G = (2): ridge trên CLS ghép trung bình patch.
  - L = (4): readout patch chỉ dùng mẫu dương, gộp top-k.
- **Phần A (NB4):** tập con cũ, 20k ảnh train và 10k ảnh val, feature 448 của NB1-448.
  - Mọi bước chuẩn hoá và chọn tham số chỉ dùng **20 % train giữ lại**. Điểm trên phần giữ lại đến từ mô hình khớp trên 80 % còn lại.
  - Sau đó khớp lại G, L và các biến thể (1) trên toàn bộ train.
  - z-score theo lớp và Platt theo lớp đều khớp trên phần giữ lại. Platt khớp bằng Newton trên 2 tham số mỗi lớp.
  - Biến thể được chọn là biến thể có mAP trung bình qua 3 seed cao nhất **trên phần giữ lại**.
- **Phần B (NB5):** 30.137 ảnh val2014 có nhãn, nằm ngoài tập con 10k. Đã kiểm: không trùng ảnh nào với val cũ, và 30.137 + 10.000 = 40.137 ảnh đủ điều kiện.
  - Trích ở 448 với PCA cũ của NB1-448; không lưu patch. Head L đóng băng chấm điểm ngay trong lúc trích.
  - Áp nguyên mô hình, phép chuẩn hoá và tham số đóng băng từ Phần A; chấm đúng một lần.
  - Kiểm tra trước khi chấm: mô hình đóng băng tái tạo điểm NB4 trên 500 ảnh val cũ, sai số tương đối ≤ 2·10⁻⁶.
- **Cách tính nhóm cỡ vật:** như trước. 3 seed, báo trung bình ± độ lệch chuẩn.
- **Dữ liệu gốc:** `kaggle/nb4/out/`, `kaggle/nb5/out/` (CSV, JSON, log).

## Tóm tắt

| | DINOv2-reg | ViT-B/16 in21k |
|---|---|---|
| Biến thể được chọn trên phần giữ lại | U4 = max(z_G, z_L + b), b ≈ −0,5 đến −0,75 | U4, b ≈ −0,5 đến −0,75 |
| U4 − (2), vật lớn (cần ≥ −0,5): val cũ / val chưa dùng | −0,31 / −0,39: **ĐẠT / ĐẠT** | −0,18 / −0,11: **ĐẠT / ĐẠT** |
| U4 − (2), vật nhỏ (cần ≥ +3) | +3,95 / +3,05: **ĐẠT / ĐẠT** | −0,34 / −0,17: **KHÔNG / KHÔNG** |
| U4 − (2), vật vừa (cần ≥ +2) | +4,65 / +4,52: **ĐẠT / ĐẠT** | +1,00 / +0,96: **KHÔNG / KHÔNG** |
| U4 − (2), toàn bộ (cần ≥ +2) | +2,23 / +2,05: **ĐẠT / ĐẠT** | +0,51 / +0,55: **KHÔNG / KHÔNG** |
| "L quyết" > 50 % ở vật nhỏ, < 50 % ở vật lớn | **SAI**: 37 % / 33 % / 15 % (nhỏ / vừa / lớn) | **SAI**: 23 % / 25 % / 13 % |
| Precision tại recall 50 % / 80 % (val chưa dùng): G → U4 | 89,3 / 66,8 → 90,4 / 71,6 | 84,4 / 58,2 → 84,9 / 59,3 |

**Nhận xét:**
- **Với DINOv2, U4 đạt cả 4 kỳ vọng đặt trước, trên val cũ lẫn val chưa dùng.**
  - Mức hơn giữ được trên 30k ảnh mới: toàn bộ +2,05, vật vừa +4,52, vật lớn chỉ −0,39.
  - Vật nhỏ +3,05, sát ngưỡng 3.
  - Phép hợp không cộng dồn báo nhầm: precision tại recall 80 % còn tăng 4,8 điểm.
- **Với ViT-sup, phép hợp hầu như không giúp:** toàn bộ +0,5 và vật nhỏ không hơn. Patch của ViT supervised đọc tuyến tính kém hơn; riêng (4) đã thua (2) 3 điểm.
- **U2 (max Platt) và U3 (noisy-OR) kém hẳn trên cả hai backbone:** thua (2) từ 3 đến 6 điểm. Max trên z-score có độ lệch b hoạt động tốt hơn max trên xác suất đã hiệu chỉnh.
- **Dự đoán "L quyết ở vật nhỏ" SAI theo ngưỡng 50 %**, dù đúng chiều: L quyết ở vật nhỏ nhiều gấp khoảng 2,4 lần so với vật lớn. Phần lớn lợi ích đến từ việc L kéo lên một phần nhỏ các cặp mà G bỏ sót, không phải từ việc L thay G ở đa số cặp.
- **Đánh giá lại đối chứng S:** S = (2) + α·z(L) đạt toàn bộ gần bằng U4, thậm chí cao hơn ở DINOv2 (83,35 so với 83,19 trên val chưa dùng). Nhưng S kém hơn ở vật lớn (−1,8 so với −0,4). Vì vậy U4 là lựa chọn cân bằng hơn, dù không vượt S ở mọi nhóm.

## Bảng chi tiết

## DINOv2-reg, 448x448

**Biến thể được chọn trên phần giữ lại: U4 max(z_G, z_L + b)** (mAP trên phần giữ lại, trung bình 3 seed: U1 max z 83.39, U2 max Platt 81.54, U3 noisy-OR 82.97, U4 max(z_G, z_L + b) 83.57)

Tham số chọn trên phần giữ lại (seed 0/1/2): k của L [3, 1, 1], ε của L [1e-07, 1e-07, 1e-07], λ của G [0.001, 0.001, 0.0001], b của U4 [-0.5, -0.5, -0.75], α của S [1.0, 0.75, 0.75], α của (6) [1.5, 1.5, 1.5], CLS của (6) ['1_rp10000', '1_rp10000', '1_rp10000'].


**Phần A, val cũ (10k ảnh): mAP** (số lớp: Vật nhỏ 79, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (2) G: CLS + trung bình patch | 34.61 ± 0.00 | 67.33 ± 0.01 | 81.14 ± 0.04 | 70.18 ± 0.01 | 81.17 ± 0.00 |
| (4) L: patch top-k | 35.00 ± 0.30 | 66.12 ± 0.04 | 66.67 ± 0.27 | 70.04 ± 0.03 | 77.84 ± 0.01 |
| (6) CLS + α·z(L) | 39.44 ± 0.23 | 70.71 ± 0.04 | 74.47 ± 0.05 | 73.87 ± 0.08 | 82.24 ± 0.07 |
| S = (2) + α·z(L) | 38.79 ± 0.07 | 71.60 ± 0.06 | 79.17 ± 0.39 | 74.83 ± 0.04 | 83.46 ± 0.10 |
| U1 max z | 38.22 ± 0.26 | 71.95 ± 0.04 | 79.79 ± 0.10 | 74.70 ± 0.09 | 83.25 ± 0.05 |
| U2 max Platt | 33.44 ± 0.32 | 64.38 ± 0.64 | 69.90 ± 1.27 | 69.08 ± 0.49 | 78.31 ± 0.59 |
| U3 noisy-OR | 33.92 ± 0.53 | 61.55 ± 0.73 | 68.43 ± 0.46 | 67.26 ± 0.50 | 76.53 ± 0.38 |
| U4 max(z_G, z_L + b) **[chọn]** | 38.57 ± 0.18 | 71.98 ± 0.16 | 80.83 ± 0.18 | 74.75 ± 0.11 | 83.40 ± 0.06 |

**Phần A, val cũ (10k ảnh): AUROC** (số lớp: Vật nhỏ 79, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (2) G: CLS + trung bình patch | 90.32 ± 0.01 | 97.12 ± 0.01 | 99.10 ± 0.00 | 95.98 ± 0.01 | 97.12 ± 0.01 |
| (4) L: patch top-k | 95.68 ± 0.08 | 98.42 ± 0.00 | 98.62 ± 0.01 | 97.77 ± 0.02 | 98.25 ± 0.01 |
| (6) CLS + α·z(L) | 95.77 ± 0.04 | 98.57 ± 0.00 | 99.07 ± 0.04 | 97.97 ± 0.01 | 98.46 ± 0.01 |
| S = (2) + α·z(L) | 95.48 ± 0.05 | 98.56 ± 0.02 | 99.39 ± 0.01 | 97.95 ± 0.01 | 98.48 ± 0.01 |
| U1 max z | 95.63 ± 0.07 | 98.57 ± 0.01 | 99.31 ± 0.01 | 97.92 ± 0.02 | 98.44 ± 0.01 |
| U2 max Platt | 95.41 ± 0.09 | 98.41 ± 0.05 | 99.06 ± 0.04 | 97.79 ± 0.02 | 98.30 ± 0.02 |
| U3 noisy-OR | 95.56 ± 0.09 | 98.45 ± 0.03 | 99.15 ± 0.03 | 97.85 ± 0.03 | 98.35 ± 0.02 |
| U4 max(z_G, z_L + b) **[chọn]** | 94.70 ± 0.30 | 98.34 ± 0.07 | 99.34 ± 0.00 | 97.66 ± 0.08 | 98.24 ± 0.06 |

**Head nào quyết** (biến thể được chọn, cặp (ảnh, lớp) dương trên val cũ): L quyết ở vật nhỏ 36.9 ± 4.7 %, vật vừa 33.1 ± 4.7 %, vật lớn 15.4 ± 3.4 %. Kỳ vọng (L > 50 % ở vật nhỏ, < 50 % ở vật lớn): **SAI**.

**Precision tại recall 50 % / 80 %** (trung bình qua lớp): G 89.10 / 66.87; L 83.32 / 66.85; selected 90.11 / 72.11.

**Kỳ vọng đặt trước cho biến thể được chọn so với (2)** (val cũ):

| Nhóm | Mức hơn | Ngưỡng | Kết quả |
|---|---|---|---|
| Vật lớn | -0.31 ± 0.14 | >= -0.5 | **ĐẠT** |
| Vật nhỏ | +3.95 ± 0.18 | >= +3 | **ĐẠT** |
| Vật vừa | +4.65 ± 0.17 | >= +2 | **ĐẠT** |
| Toàn bộ | +2.23 ± 0.07 | >= +2 | **ĐẠT** |

### Phần B: val chưa dùng (30137 ảnh; không trùng ảnh nào với val cũ; mô hình đóng băng, chấm đúng một lần)

Kiểm tra mô hình đóng băng tái tạo điểm của NB4 (sai số tương đối lớn nhất): {'0': {'G': 8.634715413791128e-07, 'L': 0.0}, '1': {'G': 8.634715413791128e-07, 'L': 0.0}, '2': {'G': 1.1472947107904474e-06, 'L': 0.0}}.


**Phần B, val chưa dùng: mAP** (số lớp: Vật nhỏ 80, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 31.41 ± 0.00 | 62.76 ± 0.02 | 74.87 ± 0.06 | 64.25 ± 0.01 | 76.89 ± 0.01 |
| (1) CLS + RP-10000 | 32.54 ± 0.02 | 63.60 ± 0.04 | 75.08 ± 0.01 | 65.31 ± 0.04 | 77.53 ± 0.01 |
| (2) G: CLS + trung bình patch | 33.23 ± 0.00 | 67.13 ± 0.00 | 81.59 ± 0.02 | 69.67 ± 0.00 | 81.14 ± 0.00 |
| (4) L: patch top-k | 33.35 ± 0.37 | 65.48 ± 0.00 | 67.29 ± 0.18 | 68.85 ± 0.12 | 77.55 ± 0.04 |
| (6) CLS + α·z(L) | 36.97 ± 0.31 | 70.31 ± 0.03 | 75.00 ± 0.08 | 72.98 ± 0.08 | 82.06 ± 0.05 |
| S = (2) + α·z(L) | 36.44 ± 0.05 | 71.24 ± 0.07 | 79.77 ± 0.31 | 73.96 ± 0.01 | 83.35 ± 0.07 |
| U1 max z | 36.12 ± 0.26 | 71.65 ± 0.08 | 80.11 ± 0.19 | 73.68 ± 0.11 | 83.00 ± 0.04 |
| U2 max Platt | 31.41 ± 0.19 | 63.55 ± 0.61 | 69.72 ± 1.24 | 67.82 ± 0.40 | 77.95 ± 0.67 |
| U3 noisy-OR | 30.54 ± 0.20 | 60.71 ± 0.21 | 67.86 ± 0.03 | 65.49 ± 0.16 | 76.00 ± 0.03 |
| U4 max(z_G, z_L + b) **[chọn]** | 36.28 ± 0.23 | 71.65 ± 0.16 | 81.20 ± 0.17 | 73.77 ± 0.13 | 83.19 ± 0.06 |

**Phần B, val chưa dùng: AUROC** (số lớp: Vật nhỏ 80, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 89.97 ± 0.04 | 95.52 ± 0.02 | 97.89 ± 0.01 | 94.17 ± 0.02 | 95.98 ± 0.01 |
| (1) CLS + RP-10000 | 90.87 ± 0.06 | 95.82 ± 0.05 | 98.02 ± 0.04 | 94.55 ± 0.08 | 96.25 ± 0.01 |
| (2) G: CLS + trung bình patch | 91.61 ± 0.02 | 97.11 ± 0.00 | 99.12 ± 0.00 | 95.88 ± 0.01 | 97.18 ± 0.01 |
| (4) L: patch top-k | 95.69 ± 0.05 | 98.41 ± 0.00 | 98.64 ± 0.02 | 97.72 ± 0.02 | 98.20 ± 0.01 |
| (6) CLS + α·z(L) | 95.94 ± 0.07 | 98.58 ± 0.01 | 99.12 ± 0.02 | 97.93 ± 0.03 | 98.45 ± 0.02 |
| S = (2) + α·z(L) | 95.52 ± 0.04 | 98.64 ± 0.02 | 99.37 ± 0.00 | 97.89 ± 0.02 | 98.46 ± 0.01 |
| U1 max z | 95.23 ± 0.06 | 98.61 ± 0.01 | 99.32 ± 0.01 | 97.82 ± 0.03 | 98.39 ± 0.02 |
| U2 max Platt | 95.29 ± 0.11 | 98.49 ± 0.04 | 99.08 ± 0.07 | 97.71 ± 0.06 | 98.28 ± 0.03 |
| U3 noisy-OR | 95.46 ± 0.10 | 98.53 ± 0.03 | 99.13 ± 0.05 | 97.79 ± 0.05 | 98.33 ± 0.02 |
| U4 max(z_G, z_L + b) **[chọn]** | 94.41 ± 0.18 | 98.37 ± 0.08 | 99.31 ± 0.01 | 97.42 ± 0.11 | 98.16 ± 0.07 |

**Precision tại recall 50 % / 80 %** (val chưa dùng): G 89.34 / 66.83; L 83.49 / 66.36; selected 90.36 / 71.63.


**Mức hơn so với (2): val cũ và val chưa dùng**

| Phương pháp | Tập | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|---|
| (6) CLS + α·z(L) | val cũ (10k) | +4.83 ± 0.23 | +3.38 ± 0.04 | -6.67 ± 0.09 | +3.69 ± 0.08 | +1.07 ± 0.06 |
| (6) CLS + α·z(L) | val chưa dùng (30137) | +3.74 ± 0.31 | +3.18 ± 0.03 | -6.60 ± 0.09 | +3.31 ± 0.08 | +0.92 ± 0.05 |
| U4 max(z_G, z_L + b) | val cũ (10k) | +3.95 ± 0.18 | +4.65 ± 0.17 | -0.31 ± 0.14 | +4.57 ± 0.12 | +2.23 ± 0.07 |
| U4 max(z_G, z_L + b) | val chưa dùng (30137) | +3.05 ± 0.23 | +4.52 ± 0.16 | -0.39 ± 0.15 | +4.10 ± 0.13 | +2.05 ± 0.06 |

**Kỳ vọng đặt trước, kiểm lại trên val chưa dùng:**

| Nhóm | Mức hơn | Ngưỡng | Kết quả |
|---|---|---|---|
| Vật lớn | -0.39 ± 0.15 | >= -0.5 | **ĐẠT** |
| Vật nhỏ | +3.05 ± 0.23 | >= +3 | **ĐẠT** |
| Vật vừa | +4.52 ± 0.16 | >= +2 | **ĐẠT** |
| Toàn bộ | +2.05 ± 0.06 | >= +2 | **ĐẠT** |

## ViT-B/16 in21k, 448x448

**Biến thể được chọn trên phần giữ lại: U4 max(z_G, z_L + b)** (mAP trên phần giữ lại, trung bình 3 seed: U1 max z 77.18, U2 max Platt 75.94, U3 noisy-OR 76.77, U4 max(z_G, z_L + b) 77.41)

Tham số chọn trên phần giữ lại (seed 0/1/2): k của L [3, 5, 3], ε của L [1e-07, 1e-06, 1e-07], λ của G [0.01, 0.01, 0.01], b của U4 [-0.5, -0.75, -0.75], α của S [0.75, 0.75, 0.75], α của (6) [1.0, 0.75, 1.0], CLS của (6) ['1_rp10000', '1_rp10000', '1_rp10000'].


**Phần A, val cũ (10k ảnh): mAP** (số lớp: Vật nhỏ 79, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (2) G: CLS + trung bình patch | 29.07 ± 0.00 | 57.60 ± 0.00 | 74.36 ± 0.00 | 62.25 ± 0.00 | 76.42 ± 0.00 |
| (4) L: patch top-k | 25.89 ± 0.12 | 54.99 ± 0.04 | 67.05 ± 0.24 | 60.12 ± 0.03 | 73.39 ± 0.02 |
| (6) CLS + α·z(L) | 30.36 ± 0.05 | 59.09 ± 0.12 | 72.32 ± 0.08 | 64.05 ± 0.07 | 76.95 ± 0.04 |
| S = (2) + α·z(L) | 29.99 ± 0.06 | 59.09 ± 0.06 | 73.55 ± 0.01 | 63.98 ± 0.08 | 77.30 ± 0.04 |
| U1 max z | 27.86 ± 0.11 | 58.38 ± 0.04 | 73.49 ± 0.03 | 63.13 ± 0.07 | 76.61 ± 0.06 |
| U2 max Platt | 24.96 ± 0.09 | 52.39 ± 0.36 | 66.29 ± 0.48 | 58.16 ± 0.20 | 72.59 ± 0.24 |
| U3 noisy-OR | 23.79 ± 0.12 | 49.64 ± 0.45 | 64.44 ± 0.25 | 56.00 ± 0.25 | 70.69 ± 0.20 |
| U4 max(z_G, z_L + b) **[chọn]** | 28.73 ± 0.19 | 58.61 ± 0.09 | 74.18 ± 0.08 | 63.37 ± 0.09 | 76.94 ± 0.03 |

**Phần A, val cũ (10k ảnh): AUROC** (số lớp: Vật nhỏ 79, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (2) G: CLS + trung bình patch | 88.69 ± 0.00 | 95.48 ± 0.00 | 98.54 ± 0.00 | 94.51 ± 0.00 | 96.19 ± 0.00 |
| (4) L: patch top-k | 91.68 ± 0.02 | 96.83 ± 0.00 | 98.31 ± 0.02 | 95.93 ± 0.00 | 97.10 ± 0.00 |
| (6) CLS + α·z(L) | 91.98 ± 0.17 | 97.02 ± 0.05 | 98.77 ± 0.03 | 96.11 ± 0.06 | 97.32 ± 0.04 |
| S = (2) + α·z(L) | 91.90 ± 0.05 | 96.96 ± 0.01 | 98.82 ± 0.00 | 96.07 ± 0.02 | 97.28 ± 0.01 |
| U1 max z | 91.45 ± 0.05 | 96.92 ± 0.01 | 98.72 ± 0.00 | 95.96 ± 0.02 | 97.19 ± 0.01 |
| U2 max Platt | 91.48 ± 0.09 | 96.83 ± 0.02 | 98.54 ± 0.06 | 95.85 ± 0.01 | 97.08 ± 0.01 |
| U3 noisy-OR | 91.74 ± 0.08 | 96.90 ± 0.01 | 98.58 ± 0.05 | 95.95 ± 0.01 | 97.15 ± 0.00 |
| U4 max(z_G, z_L + b) **[chọn]** | 90.42 ± 0.25 | 96.46 ± 0.13 | 98.72 ± 0.02 | 95.45 ± 0.13 | 96.86 ± 0.09 |

**Head nào quyết** (biến thể được chọn, cặp (ảnh, lớp) dương trên val cũ): L quyết ở vật nhỏ 22.7 ± 4.8 %, vật vừa 24.5 ± 4.8 %, vật lớn 13.1 ± 3.7 %. Kỳ vọng (L > 50 % ở vật nhỏ, < 50 % ở vật lớn): **SAI**.

**Precision tại recall 50 % / 80 %** (trung bình qua lớp): G 85.04 / 59.06; L 80.52 / 56.17; selected 85.38 / 59.76.

**Kỳ vọng đặt trước cho biến thể được chọn so với (2)** (val cũ):

| Nhóm | Mức hơn | Ngưỡng | Kết quả |
|---|---|---|---|
| Vật lớn | -0.18 ± 0.08 | >= -0.5 | **ĐẠT** |
| Vật nhỏ | -0.34 ± 0.19 | >= +3 | **KHÔNG ĐẠT** |
| Vật vừa | +1.00 ± 0.09 | >= +2 | **KHÔNG ĐẠT** |
| Toàn bộ | +0.51 ± 0.03 | >= +2 | **KHÔNG ĐẠT** |

### Phần B: val chưa dùng (30137 ảnh; không trùng ảnh nào với val cũ; mô hình đóng băng, chấm đúng một lần)

Kiểm tra mô hình đóng băng tái tạo điểm của NB4 (sai số tương đối lớn nhất): {'0': {'G': 1.7209935094797402e-06, 'L': 0.0}, '1': {'G': 1.7209935094797402e-06, 'L': 0.0}, '2': {'G': 1.7209935094797402e-06, 'L': 0.0}}.


**Phần B, val chưa dùng: mAP** (số lớp: Vật nhỏ 80, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 25.99 ± 0.00 | 57.22 ± 0.00 | 72.96 ± 0.00 | 60.29 ± 0.00 | 75.00 ± 0.00 |
| (1) CLS + RP-10000 | 26.81 ± 0.08 | 57.97 ± 0.00 | 72.70 ± 0.04 | 60.99 ± 0.03 | 75.53 ± 0.04 |
| (2) G: CLS + trung bình patch | 26.70 ± 0.00 | 57.91 ± 0.00 | 74.73 ± 0.00 | 61.39 ± 0.00 | 76.06 ± 0.00 |
| (4) L: patch top-k | 23.95 ± 0.07 | 54.94 ± 0.04 | 67.35 ± 0.17 | 59.45 ± 0.04 | 73.09 ± 0.00 |
| (6) CLS + α·z(L) | 27.25 ± 0.03 | 59.43 ± 0.09 | 72.35 ± 0.14 | 63.00 ± 0.10 | 76.64 ± 0.01 |
| S = (2) + α·z(L) | 27.08 ± 0.07 | 59.25 ± 0.08 | 73.76 ± 0.02 | 63.12 ± 0.08 | 76.95 ± 0.05 |
| U1 max z | 25.98 ± 0.10 | 58.50 ± 0.10 | 73.87 ± 0.04 | 62.23 ± 0.11 | 76.22 ± 0.08 |
| U2 max Platt | 22.94 ± 0.06 | 52.17 ± 0.47 | 66.40 ± 0.72 | 57.09 ± 0.29 | 72.18 ± 0.29 |
| U3 noisy-OR | 21.73 ± 0.15 | 49.48 ± 0.33 | 64.18 ± 0.25 | 54.91 ± 0.24 | 70.15 ± 0.22 |
| U4 max(z_G, z_L + b) **[chọn]** | 26.53 ± 0.08 | 58.87 ± 0.08 | 74.61 ± 0.07 | 62.57 ± 0.10 | 76.61 ± 0.04 |

**Phần B, val chưa dùng: AUROC** (số lớp: Vật nhỏ 80, Vật vừa 80, Vật lớn 80, Không phải vật lớn nhất 80, Toàn bộ 80)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 88.75 ± 0.00 | 95.00 ± 0.00 | 98.37 ± 0.00 | 93.46 ± 0.00 | 95.84 ± 0.00 |
| (1) CLS + RP-10000 | 89.46 ± 0.17 | 95.35 ± 0.04 | 98.43 ± 0.01 | 93.89 ± 0.04 | 96.08 ± 0.04 |
| (2) G: CLS + trung bình patch | 89.36 ± 0.00 | 95.41 ± 0.00 | 98.58 ± 0.00 | 94.06 ± 0.00 | 96.17 ± 0.00 |
| (4) L: patch top-k | 91.72 ± 0.00 | 96.87 ± 0.02 | 98.48 ± 0.01 | 95.77 ± 0.01 | 97.06 ± 0.00 |
| (6) CLS + α·z(L) | 92.23 ± 0.08 | 97.01 ± 0.06 | 98.91 ± 0.00 | 95.94 ± 0.08 | 97.30 ± 0.04 |
| S = (2) + α·z(L) | 92.10 ± 0.05 | 96.98 ± 0.03 | 98.93 ± 0.00 | 95.92 ± 0.02 | 97.29 ± 0.01 |
| U1 max z | 91.66 ± 0.04 | 96.94 ± 0.03 | 98.83 ± 0.00 | 95.79 ± 0.01 | 97.16 ± 0.01 |
| U2 max Platt | 91.73 ± 0.02 | 96.87 ± 0.00 | 98.65 ± 0.07 | 95.76 ± 0.01 | 97.07 ± 0.01 |
| U3 noisy-OR | 91.94 ± 0.02 | 96.93 ± 0.01 | 98.70 ± 0.04 | 95.85 ± 0.01 | 97.14 ± 0.00 |
| U4 max(z_G, z_L + b) **[chọn]** | 90.81 ± 0.30 | 96.46 ± 0.15 | 98.79 ± 0.02 | 95.20 ± 0.17 | 96.84 ± 0.10 |

**Precision tại recall 50 % / 80 %** (val chưa dùng): G 84.41 / 58.22; L 80.52 / 55.61; selected 84.89 / 59.30.


**Mức hơn so với (2): val cũ và val chưa dùng**

| Phương pháp | Tập | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|---|
| (6) CLS + α·z(L) | val cũ (10k) | +1.30 ± 0.05 | +1.49 ± 0.12 | -2.04 ± 0.08 | +1.80 ± 0.07 | +0.53 ± 0.04 |
| (6) CLS + α·z(L) | val chưa dùng (30137) | +0.55 ± 0.03 | +1.52 ± 0.09 | -2.38 ± 0.14 | +1.61 ± 0.10 | +0.58 ± 0.01 |
| U4 max(z_G, z_L + b) | val cũ (10k) | -0.34 ± 0.19 | +1.00 ± 0.09 | -0.18 ± 0.08 | +1.12 ± 0.09 | +0.51 ± 0.03 |
| U4 max(z_G, z_L + b) | val chưa dùng (30137) | -0.17 ± 0.08 | +0.96 ± 0.08 | -0.11 ± 0.07 | +1.18 ± 0.10 | +0.55 ± 0.04 |

**Kỳ vọng đặt trước, kiểm lại trên val chưa dùng:**

| Nhóm | Mức hơn | Ngưỡng | Kết quả |
|---|---|---|---|
| Vật lớn | -0.11 ± 0.07 | >= -0.5 | **ĐẠT** |
| Vật nhỏ | -0.17 ± 0.08 | >= +3 | **KHÔNG ĐẠT** |
| Vật vừa | +0.96 ± 0.08 | >= +2 | **KHÔNG ĐẠT** |
| Toàn bộ | +0.55 ± 0.04 | >= +2 | **KHÔNG ĐẠT** |
