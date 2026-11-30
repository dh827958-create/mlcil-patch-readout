# M1–M4: mức tách biệt giữa nguồn toàn cảnh (G) và nguồn cục bộ (L)

- **Thiết lập:** 448×448, val cũ 10k, đặc trưng đã lưu (không trích lại ảnh), head G và L đã khớp ở NB4 của từng backbone (3 seed; z theo holdout NB4).
- **Kiểm tra tái tạo:** điểm tính lại khớp điểm val NB4 đã lưu với sai số tương đối 0 ở cả 4 backbone.
- **ViT-sup:** đặc trưng được trích lại trên account 4 (giống hệt bản cũ: tái tạo điểm NB4 với sai số 0). Head NB4 của ViT-sup lấy từ output NB4 ở account 2.
- **Notebook:** `kaggle/wave/m14/<bk>/`, kết quả ở `kaggle/wave/m14/<bk>/out/results_m14_<bk>.json`.
- **Ảnh minh họa:** 30 ảnh, cùng bộ cho cả 4 backbone, ở `kaggle/wave/m14/<bk>/out/m14_maps_<bk>/`.

## Bảng chính

Trung bình 3 seed của head NB4, val cũ. U4 − G lấy từ kết quả đã có: NB7, val chưa dùng (30.137 ảnh), mốc A (= mô hình NB4), B40-C10.

| Backbone | Nhóm | M1 | M2 r dương | M2 r âm | M2 L nhận ra mẫu G bỏ sót: all / nhỏ / vừa / lớn | M3 trúng ≥50%: all / nhỏ / vừa / lớn | M4 acc: nhỏ / vừa / lớn / mọi vật | mAP G | mAP L | U4−G: nhỏ / vừa / lớn / không lớn nhất / all |
|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 reg | có lợi | 0.319 | 0.822 | 0.538 | 21.2 / 26.1 / 27.3 / 9.3 | 46.5 / 15.4 / 42.9 / 63.9 | 45.3 / 65.2 / 81.4 / 80.3 | 81.17 | 77.84 | +3.05 / +4.52 / −0.39 / +4.10 / +2.05 |
| DINOv3-B/16 | có lợi | 0.282 | 0.864 | 0.559 | 23.9 / 23.2 / 30.7 / 17.1 | 60.8 / 21.6 / 60.9 / 79.3 | 45.0 / 68.2 / 85.2 / 84.1 | 80.51 | 78.22 | +2.21 / +4.76 / −0.45 / +3.59 / +1.95 |
| ViT-B/16 sup in21k | không lợi | 0.466 | 0.898 | 0.615 | 16.6 / 14.8 / 20.8 / 13.9 | 41.7 / 7.2 / 34.1 / 63.6 | 28.0 / 50.3 / 75.0 / 73.4 | 76.42 | 73.39 | −0.17 / +0.96 / −0.11 / +1.18 / +0.55 |
| SigLIP 2 B/16 | không lợi | −0.002 ¹ | 0.838 | 0.552 | 13.1 / 12.4 / 17.2 / 9.0 | 36.4 / 9.2 / 30.5 / 53.6 | 37.9 / 54.6 / 68.6 / 67.7 | 80.66 | 74.23 | −0.77 / +0.98 / −0.17 / +0.70 / +0.51 |

- **Mức ngẫu nhiên M3** (tỉ lệ diện tích mask, giống nhau mọi backbone): all 10.9%, nhỏ 0.3%, vừa 2.5%, lớn 22.3%.
- **Ngưỡng M2:** ngưỡng G cho recall 80% gộp trên mọi cặp dương; ngưỡng L cho cùng tỉ lệ báo nhầm, khoảng 3.4–4.0%.
- ¹ **SigLIP 2** không có CLS. M1 dùng đầu ra MAP attention-pool thay cho CLS.

## Dự đoán đặt trước

Hai backbone có lợi (DINOv2-B, DINOv3-B) so với hai backbone không có lợi (ViT-sup, SigLIP 2). Một phép đo là **ĐÚNG** khi cả hai backbone có lợi nằm cùng một phía so với cả hai backbone không có lợi.

| Phép đo | Hướng dự đoán | Có lợi | Không lợi | Kết quả |
|---|---|---|---|---|
| M1 | thấp hơn | 0.319, 0.282 | 0.466, −0.002 | **SAI**: nằm giữa ViT-sup và SigLIP 2 |
| M2 tương quan cặp dương | thấp hơn | 0.822, 0.864 | 0.898, 0.838 | **SAI**: DINOv3-B (0.864) cao hơn SigLIP 2 (0.838) |
| M2 L nhận ra mẫu G bỏ sót (all) | cao hơn | 21.2, 23.9 | 16.6, 13.1 | **ĐÚNG** |
| M3 tỉ lệ trúng (all) | cao hơn | 46.5, 60.8 | 41.7, 36.4 | **ĐÚNG** |
| M4 độ chính xác (mọi vật) | cao hơn | 80.3, 84.1 | 73.4, 67.7 | **ĐÚNG** |

**Phép đo không tách được hai nhóm:** M1 và M2 (tương quan cặp dương).

**Theo cỡ vật** (chỉ ghi lại, không phải phán quyết):
- M3 tách được ở cả ba cỡ. Riêng vật lớn chỉ hơn sát nút: DINOv2-B 63.9 so với ViT-sup 63.6.
- M4 tách được ở cả ba cỡ.
- M2 (L nhận ra mẫu G bỏ sót) không tách được ở vật lớn: DINOv2-B 9.3 so với SigLIP 2 9.0 và ViT-sup 13.9.

## Chỗ khác spec / ghi chú

- **M1:** patch chỉ lưu sau PCA-256, nên cosine tính trong không gian PCA-256 (giữ 76–83% phương sai patch). Token toàn cục được trừ trung bình train rồi chiếu qua cùng PCA với patch.
- **M3:** "trúng" nghĩa là patch có điểm L cao nhất bị mask của lớp đó phủ ≥ 50%. Có báo thêm bản "chạm mask" trong JSON.
- **M4:**
  - Nhãn patch: lớp phủ ≥ 50% patch; nền nếu không có mask nào chạm; bỏ patch bị phủ một phần và patch thuộc vùng crowd.
  - Ridge với λ = 1e-3 tương đối, cố định, không tinh chỉnh.
  - Khớp trên 20k ảnh train của tập con.
- **Mask:** vẽ từ polygon COCO trên ảnh đã kéo thẳng về 448. Không vật nào phải dùng box thay polygon.
- **MAE:** không chạy (không có đặc trưng 448).
