# Kết quả NB2: phép thử đi-hay-dừng cho readout patch (COCO 2014, không continual)

**Kết luận: DỪNG cho cả ba backbone**, theo tiêu chí đã chốt. Lý do: (2) "CLS ghép trung bình patch" đã ngang (6) trong vòng 1 điểm mAP.

## Thiết lập

- **Dữ liệu:** 20.000 ảnh train và 10.000 ảnh val, tập con cố định với seed 0.
  - Đã loại các ảnh không có nhãn: 702 ở train, 321 ở val.
  - Val thiếu 46 ảnh trong dataset Kaggle `jeffaudi/coco-2014-dataset-for-yolov3`. Số liệu cho paper cần bộ val đầy đủ.
- **Ảnh:** kéo thẳng về 224x224, không crop. Đóng băng backbone ở fp16.
- **Patch:** PCA-256, fit trên patch của 2.000 ảnh train.
  - Tỉ lệ phương sai giữ lại: DINOv2 73,9 %, ViT-sup 75,8 %, MAE 96,5 %.
  - Bản 128 chiều lấy 128 thành phần đầu của PCA-256.
- **Chọn siêu tham số:** λ, eps, k, α, biến thể CLS của (6) và λ tầng hai của (7) đều chọn trên 10 % train giữ lại. Sau đó khớp lại trên toàn bộ train rồi chấm trên val.
  - 3 seed dùng cho random projection và cho cách tách phần giữ lại.
  - "Tốt nhất trong (1)–(3)" chọn trên val: cách chọn này có lợi cho baseline, tức là phía thận trọng.
- **Lưới λ / eps:** mở rộng xuống 1e-7, vì lần chạy đầu chọn eps ở mép 1e-5. Kết quả không đổi tới 2 chữ số thập phân: dưới khoảng 1e-5, mAP không còn phụ thuộc vào eps. Lần chạy đầu lưu trong `kaggle/nb2/out_grid1e-5/`.
- **(4) và (5) trùng nhau:** khi mọi ảnh có đủ nhãn, hai phương pháp này là cùng một bộ ước lượng. Bằng chứng: cos(W4, W5) = 0,9999998, và mAP trùng nhau.
- Các notebook: `kaggle/nb2/run_*`. Output: `kaggle/nb2/out/*` (CSV, JSON, log).

## mAP trên val (trung bình ± độ lệch chuẩn qua 3 seed, patch 256 chiều)

| Phương pháp | DINOv2-reg | ViT-B/16 in21k | MAE |
|---|---|---|---|
| (1) CLS ridge | 76,13 ± 0,01 | 75,00 ± 0,00 | 55,06 ± 0,00 |
| (1) CLS + RP-10000 + ReLU | 76,85 ± 0,02 | 75,53 ± 0,04 | 53,72 ± 0,07 |
| (2) CLS + trung bình patch (1536 chiều) | **79,53 ± 0,02** | **76,31 ± 0,02** | **57,23 ± 0,00** |
| (3) CLS RP-1536 + ReLU | 75,06 ± 0,07 | 73,69 ± 0,03 | 52,11 ± 0,10 |
| (4) chỉ mẫu dương, top-k | 76,13 | 72,48 | 33,38 |
| (4) chỉ mẫu dương, trung bình | 67,11 | 67,18 | 30,68 |
| (6) hợp nhất CLS + patch top-k | **80,29 ± 0,05** | **76,45 ± 0,06** | 55,18 ± 0,01 |
| (7) ridge tầng hai trên (6) | 80,76 ± 0,04 | 76,48 ± 0,06 | 55,19 ± 0,01 |
| (6) với 128 chiều | 78,86 ± 0,02 | 75,98 ± 0,06 | 55,14 ± 0,01 |

## Mức hơn của (6) so với baseline tốt nhất (2), theo nhóm (điểm mAP)

| Nhóm | DINOv2 | ViT-sup | MAE |
|---|---|---|---|
| Toàn bộ | +0,76 | +0,14 | −2,05 |
| 1 vật | −2,08 | −2,26 | −2,25 |
| 2–3 vật | −1,54 | −1,12 | −1,92 |
| 4+ vật | +1,26 | +0,52 | −2,06 |
| Vật nhỏ | +2,14 | +0,88 | −0,59 |
| Vật vừa | +3,25 | +0,79 | −1,85 |
| Vật lớn | −5,51 | −2,71 | −2,84 |
| Lớp không phải vật lớn nhất | +2,71 | +1,24 | −2,08 |
| AUROC toàn bộ | +1,28 | +1,01 | +0,40 |
| AUROC vật nhỏ | +4,55 | +2,08 | +0,78 |

- Cỡ nhóm trên val: 1.215 / 3.083 / 5.702 ảnh có 1 / 2–3 / 4+ vật.
- Số cặp (ảnh, lớp) dương: vật nhỏ 6.148, vật vừa 9.801, vật lớn 13.038, lớp không phải vật lớn nhất 18.987.
- Số lớp còn lại trong nhóm: 80, trừ nhóm 1 vật (65 lớp) và nhóm vật nhỏ (79 lớp).

## Phép thử (7): ngữ cảnh từ các lớp khác, (7) − (6)

| | DINOv2 | ViT-sup | MAE |
|---|---|---|---|
| Toàn bộ | +0,47 ± 0,06 | +0,03 ± 0,04 | 0,00 |
| 1 / 2–3 / 4+ vật | +2,09 / +1,70 / +0,33 | +0,35 / +0,11 / +0,04 | ≈ 0 |
| Vật nhỏ / vừa / lớn | +0,48 / +1,15 / +3,04 | +0,17 / +0,21 / +0,31 | ≈ 0 |

Trên DINOv2, ngữ cảnh giúp một chút và có ý nghĩa (lớn hơn 2 lần độ lệch chuẩn). Nhưng ngữ cảnh giúp nhiều nhất ở **ảnh 1 vật và vật lớn**, tức **ngược với dự đoán** rằng nó giúp nhiều nhất ở vật nhỏ và ảnh nhiều vật.

## Nhận xét

1. **Xu hướng đúng chiều giả thuyết:**
   - Mức hơn của (6) tăng theo số vật và lớn hơn ở vật nhỏ so với vật lớn.
   - Lớp không phải vật lớn nhất được +2,7 điểm trên DINOv2.
   - AUROC tăng ở mọi nhóm.
   Tuy vậy, hợp nhất làm mất 2–5 điểm ở ảnh 1 vật và vật lớn, nên tổng mức hơn dưới 1 điểm.
2. **Phần lớn thông tin "cục bộ" đã nằm trong trung bình patch:** (2) hơn (1) 3,4 điểm trên DINOv2.
3. **MAE:** patch của MAE gần như không đọc tuyến tính được ((4) chỉ đạt 33 mAP). Kết quả này ngược với kỳ vọng ban đầu rằng patch sẽ giúp MAE nhiều nhất.
4. **Đề xuất, chưa chạy:** hợp nhất (2) với patch top-k thay cho CLS với patch. Đây là phép thử công bằng hơn cho câu hỏi "tính cục bộ có thêm gì so với trung bình patch không".
