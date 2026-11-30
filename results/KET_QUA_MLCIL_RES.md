# Kết quả: phép thử độ phân giải 224 so với 448 (DINOv2-reg, ViT-B/16 in21k)

## Thiết lập

- **Dữ liệu:** cùng tập con như trước, 20k ảnh train và 10k ảnh val, seed 0.
- **Ảnh:** kéo thẳng về 224 hoặc 448, không crop.
- **Patch ở 448:**
  - 1024 patch với DINOv2 và 784 với ViT-sup. timm nội suy position embedding lúc nạp checkpoint; phần tự kiểm đã xác nhận số token.
  - PCA-256 fit lại trên patch ở 448, cùng 2.000 ảnh train như trước. Tỉ lệ phương sai giữ lại: 75,6 % với DINOv2, 76,2 % với ViT-sup.
  - Dung lượng: 15,9 GB và 12,2 GB, vừa giới hạn 20 GB, nên vẫn lưu patch.
- **Phương pháp:** (1), (2), (4), (6) và (8a), cùng một code NB2 cho cả hai độ phân giải.
  - (8a) = z(CLS ridge) + w₁·z(ridge trên trung bình patch) + w₂·z(patch top-k).
  - w₁, w₂, k, ε, λ, α đều chọn trên 10 % train giữ lại. Sau đó khớp lại trên toàn bộ train rồi chấm trên val.
- **Độ lệch chuẩn:** 3 seed, ghép cặp seed giữa hai độ phân giải (cùng cách tách phần giữ lại). "SD dùng" lấy giá trị lớn nhất trong các độ lệch chuẩn liên quan, cho thận trọng.
- **Dữ liệu gốc:** `kaggle/nb2/out_res/`, `results/mlcil_res_224_448.csv`. Script: `kaggle/nb2/tools/compare_res.py`.

## Tóm tắt

| | DINOv2 | ViT-sup |
|---|---|---|
| D1: mAP vật nhỏ ở 448 cao hơn ở 224, với mọi phương pháp | **ĐÚNG** (+3,3 đến +6,4) | **ĐÚNG** (+2,2 đến +3,6) |
| D2: (8a) − (2) ở vật nhỏ và vật vừa lớn hơn ở 448, vượt 2 SD | **SAI**: vật nhỏ +1,88 (đạt, sát ngưỡng 1,78), vật vừa +0,05 (không đạt) | **ĐÚNG**, nhưng nhỏ: vật nhỏ +0,30, vật vừa +0,65 |
| Không gây hại: (8a) − (2) ở vật lớn | **có hại**: −4,2 ở 224, −4,3 ở 448 | **có hại**: −1,7 ở 224, −1,4 ở 448 |
| Không gây hại: (8a) − (2) toàn bộ | +0,47 ở 224, +0,99 ở 448 | +0,07 ở 224, +0,35 ở 448 |
| k được chọn cho (4) | 1 / 1 / 1 ở cả hai độ phân giải | 224: 3 / 3 / 3; 448: 3 / 3 / 5 |

**Nhận xét:**
- Ở 448, (6) là phương pháp tốt nhất với cả hai backbone:
  - DINOv2: 82,18 toàn bộ, hơn (2) 1,0 điểm; 39,35 ở vật nhỏ, hơn (2) 4,7 điểm.
  - ViT-sup: hơn (2) 0,5 điểm toàn bộ.
- Mức hơn của các phương pháp có patch ở vật nhỏ tăng theo độ phân giải. Với DINOv2, (6) − (2) ở vật nhỏ là +2,1 ở 224 và +4,7 ở 448.
- Ở vật lớn, nhánh cục bộ vẫn gây hại ở cả hai độ phân giải.
- (8a) không tốt hơn (6). Thêm head trung bình patch giúp ở vật lớn nhưng mất ở vật nhỏ và vật vừa.

## Bảng chi tiết (mAP tuyệt đối, trung bình ± SD qua 3 seed)

### DINOv2-reg


**224x224** (79 lớp ở nhóm vật nhỏ, 80 lớp toàn bộ)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 29.38 ± 0.01 | 59.80 ± 0.02 | 73.73 ± 0.05 | 63.04 ± 0.01 | 76.13 ± 0.01 |
| (1) CLS + RP-10000 | 30.40 ± 0.04 | 60.96 ± 0.05 | 73.95 ± 0.06 | 64.11 ± 0.01 | 76.85 ± 0.02 |
| (2) CLS + trung bình patch | 30.83 ± 0.10 | 63.19 ± 0.05 | 79.53 ± 0.16 | 67.20 ± 0.03 | 79.53 ± 0.02 |
| (4) patch top-k | 29.38 ± 0.00 | 62.41 ± 0.00 | 67.05 ± 0.00 | 66.54 ± 0.01 | 76.13 ± 0.00 |
| (6) CLS + patch top-k | 32.97 ± 0.07 | 66.44 ± 0.17 | 74.02 ± 0.52 | 69.92 ± 0.15 | 80.29 ± 0.05 |
| (8a) ba head | 31.69 ± 0.65 | 64.66 ± 0.72 | 75.30 ± 0.96 | 69.03 ± 0.38 | 80.00 ± 0.09 |

**448x448** (79 lớp ở nhóm vật nhỏ, 80 lớp toàn bộ)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 32.93 ± 0.00 | 62.57 ± 0.01 | 74.41 ± 0.00 | 64.85 ± 0.00 | 76.90 ± 0.01 |
| (1) CLS + RP-10000 | 33.69 ± 0.02 | 63.46 ± 0.04 | 74.41 ± 0.07 | 65.77 ± 0.06 | 77.50 ± 0.03 |
| (2) CLS + trung bình patch | 34.61 ± 0.01 | 67.34 ± 0.01 | 81.17 ± 0.04 | 70.19 ± 0.01 | 81.17 ± 0.00 |
| (4) patch top-k | 35.17 ± 0.00 | 66.10 ± 0.00 | 66.51 ± 0.00 | 70.06 ± 0.00 | 77.84 ± 0.00 |
| (6) CLS + patch top-k | 39.35 ± 0.25 | 70.57 ± 0.20 | 74.45 ± 0.59 | 73.75 ± 0.28 | 82.18 ± 0.07 |
| (8a) ba head | 37.35 ± 0.90 | 68.85 ± 0.70 | 76.84 ± 0.60 | 72.86 ± 0.42 | 82.16 ± 0.11 |

k được chọn cho (4) (seed 0/1/2): 224 → [1, 1, 1], 448 → [1, 1, 1]. eps: 224 → [1e-07, 1e-05, 1e-07], 448 → [1e-07, 1e-06, 1e-07].
Trọng số (8a) (trung bình patch, top-k): 224 → [(1.5, 1.0), (0.25, 1.0), (1.0, 1.5)], 448 → [(2.0, 1.5), (0.5, 1.0), (1.0, 1.5)]. α của (6): 224 → [1.0, 1.0, 1.5], 448 → [1.5, 1.0, 2.0].

**D1 (mAP vật nhỏ ở 448 > ở 224, mọi phương pháp): ĐÚNG**

| Phương pháp | mAP vật nhỏ 448 − 224 | > 2 SD? |
|---|---|---|
| (1) CLS ridge | +3.55 | có (SD 0.01) |
| (1) CLS + RP-10000 | +3.29 | có (SD 0.05) |
| (2) CLS + trung bình patch | +3.78 | có (SD 0.10) |
| (4) patch top-k | +5.79 | có (SD 0.00) |
| (6) CLS + patch top-k | +6.38 | có (SD 0.25) |
| (8a) ba head | +5.66 | có (SD 0.90) |

**D2 ((8a) − (2) ở vật nhỏ và vật vừa lớn hơn ở 448, vượt 2 SD): SAI**

| Nhóm | (8a)−(2) ở 224 | (8a)−(2) ở 448 | Chênh 448−224 | SD dùng | Đạt? |
|---|---|---|---|---|---|
| Vật nhỏ | +0.86 | +2.74 | +1.88 | 0.89 | có |
| Vật vừa | +1.47 | +1.52 | +0.05 | 0.73 | không |

**Kiểm tra không gây hại: (8a) − (2)**

| Nhóm | 224 | 448 |
|---|---|---|
| Vật lớn | -4.23 ± 0.96 | -4.32 ± 0.64 |
| Toàn bộ | +0.47 ± 0.10 | +0.99 ± 0.11 |

### ViT-B/16 in21k


**224x224** (79 lớp ở nhóm vật nhỏ, 80 lớp toàn bộ)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 26.57 ± 0.01 | 54.77 ± 0.01 | 73.68 ± 0.03 | 60.58 ± 0.01 | 75.01 ± 0.01 |
| (1) CLS + RP-10000 | 27.27 ± 0.14 | 55.53 ± 0.05 | 73.36 ± 0.09 | 61.30 ± 0.10 | 75.53 ± 0.04 |
| (2) CLS + trung bình patch | 26.51 ± 0.02 | 55.84 ± 0.02 | 75.90 ± 0.08 | 61.65 ± 0.02 | 76.31 ± 0.02 |
| (4) patch top-k | 22.27 ± 0.01 | 51.70 ± 0.00 | 68.19 ± 0.00 | 58.60 ± 0.00 | 72.48 ± 0.00 |
| (6) CLS + patch top-k | 27.39 ± 0.18 | 56.63 ± 0.10 | 73.19 ± 0.11 | 62.88 ± 0.14 | 76.45 ± 0.06 |
| (8a) ba head | 26.81 ± 0.01 | 55.89 ± 0.13 | 74.16 ± 0.31 | 62.32 ± 0.11 | 76.37 ± 0.03 |

**448x448** (79 lớp ở nhóm vật nhỏ, 80 lớp toàn bộ)

| Phương pháp | Vật nhỏ | Vật vừa | Vật lớn | Không phải vật lớn nhất | Toàn bộ |
|---|---|---|---|---|---|
| (1) CLS ridge | 28.72 ± 0.01 | 56.60 ± 0.06 | 72.80 ± 0.04 | 61.34 ± 0.03 | 75.35 ± 0.03 |
| (1) CLS + RP-10000 | 29.46 ± 0.02 | 57.45 ± 0.10 | 72.60 ± 0.02 | 62.14 ± 0.09 | 75.85 ± 0.06 |
| (2) CLS + trung bình patch | 29.07 ± 0.00 | 57.60 ± 0.00 | 74.36 ± 0.00 | 62.25 ± 0.00 | 76.42 ± 0.00 |
| (4) patch top-k | 25.88 ± 0.13 | 55.00 ± 0.04 | 67.04 ± 0.25 | 60.12 ± 0.03 | 73.39 ± 0.02 |
| (6) CLS + patch top-k | 30.37 ± 0.17 | 59.05 ± 0.10 | 72.36 ± 0.09 | 64.04 ± 0.05 | 76.95 ± 0.10 |
| (8a) ba head | 29.67 ± 0.15 | 58.30 ± 0.08 | 72.92 ± 0.20 | 63.38 ± 0.08 | 76.77 ± 0.08 |

k được chọn cho (4) (seed 0/1/2): 224 → [3, 3, 3], 448 → [3, 3, 5]. eps: 224 → [0.0001, 1e-05, 1e-07], 448 → [1e-06, 1e-05, 1e-05].
Trọng số (8a) (trung bình patch, top-k): 224 → [(0.75, 0.75), (0.5, 1.0), (1.0, 0.75)], 448 → [(0.5, 0.75), (0.5, 1.0), (0.75, 1.5)]. α của (6): 224 → [0.5, 0.75, 0.75], 448 → [0.75, 0.75, 1.0].

**D1 (mAP vật nhỏ ở 448 > ở 224, mọi phương pháp): ĐÚNG**

| Phương pháp | mAP vật nhỏ 448 − 224 | > 2 SD? |
|---|---|---|
| (1) CLS ridge | +2.15 | có (SD 0.01) |
| (1) CLS + RP-10000 | +2.19 | có (SD 0.16) |
| (2) CLS + trung bình patch | +2.56 | có (SD 0.02) |
| (4) patch top-k | +3.62 | có (SD 0.13) |
| (6) CLS + patch top-k | +2.99 | có (SD 0.18) |
| (8a) ba head | +2.86 | có (SD 0.15) |

**D2 ((8a) − (2) ở vật nhỏ và vật vừa lớn hơn ở 448, vượt 2 SD): ĐÚNG**

| Nhóm | (8a)−(2) ở 224 | (8a)−(2) ở 448 | Chênh 448−224 | SD dùng | Đạt? |
|---|---|---|---|---|---|
| Vật nhỏ | +0.30 | +0.60 | +0.30 | 0.15 | có |
| Vật vừa | +0.05 | +0.70 | +0.65 | 0.11 | có |

**Kiểm tra không gây hại: (8a) − (2)**

| Nhóm | 224 | 448 |
|---|---|---|
| Vật lớn | -1.74 ± 0.39 | -1.44 ± 0.20 |
| Toàn bộ | +0.07 ± 0.01 | +0.35 ± 0.08 |
