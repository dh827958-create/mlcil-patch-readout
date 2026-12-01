# TỔNG HỢP: các báo cáo kể từ khi nhận spec RUN 9

Bản đầy đủ: `results/KET_QUA_GAP_1_LOP.md`, `results/KET_QUA_RUN_12.md`. mAP (%) trên test-C, mức 18k của Run 10, giao thức không khớp lại. Số trong ngoặc là hiệu dùng để xét dự đoán.

## 1. Điểm yếu ở ảnh một lớp

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| H1: nhóm 1 lớp, L-single − L-all ≥ +2,0 | SAI (−1,85) | SAI (−1,61) |
| H2: cos(w_all, w_multi) > cos(w_all, w_single) ở ≥ 70 % số lớp | ĐÚNG (81,82 %) | ĐÚNG (80,00 %) |
| H3: L-2proto − L-all ≥ +1,0 (1 lớp) và ≥ −0,3 (all) | SAI (−1,90; −0,96) | SAI (−1,43; −0,95) |
| H4: nhóm 1 lớp, L − LP-G ở vật lớn thấp hơn vật nhỏ và vừa ≥ 3 điểm | ĐÚNG (lớn −5,95; nhỏ −0,28; vừa −0,83) | ĐÚNG (lớn −5,44; nhỏ +0,14; vừa +3,54) |
| H5: nhóm 1 lớp, L-all k = 3 − k = 1 ≥ +1,0 | SAI (+0,30) | SAI (+0,76) |

Nhóm 1 lớp, mAP:

| Biến thể | DINOv2-B | DINOv3-B |
|---|---|---|
| L-all | 69,75 | 69,01 |
| L-single | 67,90 | 67,41 |
| L-multi | 63,79 | 63,96 |
| L-2proto | 67,85 | 67,58 |
| L-all k = 3 | 70,05 | 69,78 |

Sai lệch chính:
- H5 phải chạy lại backbone trên test-C, vì Run 10 chỉ lưu điểm test-C ở k = 1.
- Phần 2 chạy trên account nlnk1607 và dyhngg, dùng dataset patch đã lưu. L-all dựng lại trùng Run 10.
- Phần 2 không có khoảng tin cậy.

## 2. Run 12: học tuần tự thô

Không bộ nhớ đệm, không chưng cất, không nhãn giả. Đây không phải phương pháp học liên tục.

| Dự đoán (nhóm all, sau task cuối) | DINOv2-B | DINOv3-B |
|---|---|---|
| S1: \|L[RP 8192]-dedup − L gộp\| ≤ 0,05, cả hai giao thức | ĐÚNG (0; 0) | ĐÚNG (0; 7,6e-05) |
| S2: B0-C10, AP Seq-B − AP gộp ≤ −5,0 | ĐÚNG (−61,82) | ĐÚNG (−60,53) |
| S3: B0-C10, LP-G Seq-B − LP-G gộp ≤ −3,0 | ĐÚNG (−73,48) | ĐÚNG (−72,53) |
| S4: B0-C10, L-dedup − AP tuần tự tốt hơn ≥ +2,0 | ĐÚNG (+33,92) | ĐÚNG (+33,92) |

mAP nhóm all sau task cuối (DINOv2-B / DINOv3-B):

| Phương pháp | B40-C10 | B0-C10 |
|---|---|---|
| LP-G gộp | 81,12 / 80,26 | 81,12 / 80,26 |
| AP gộp | 87,45 / 85,98 | 87,45 / 85,98 |
| L gộp | 86,82 / 84,41 | 86,82 / 84,41 |
| LP-G Seq-A | 47,33 / 45,73 | 28,71 / 28,03 |
| LP-G Seq-B | 6,39 / 6,47 | 7,64 / 7,73 |
| AP Seq-A | 53,71 / 56,08 | 52,90 / 50,49 |
| AP Seq-B | 27,39 / 29,81 | 25,63 / 25,45 |
| L dedup | 86,82 / 84,41 | 86,82 / 84,41 |
| L naive | 85,91 / 83,32 | 85,32 / 82,69 |
| G dedup | 80,96 / 80,02 | 80,96 / 80,02 |
| G naive | 79,53 / 78,40 | 78,97 / 77,74 |

Lệch trọng số tương đối lớn nhất của L-dedup so với bản gộp:
- DINOv2-B: 3,3e-05 (B40-C10), 2,7e-05 (B0-C10).
- DINOv3-B: 3,0e-04 (B40-C10), 2,5e-04 (B0-C10).

Sai lệch chính:
- Ảnh của task chỉ lấy từ phần học, không gồm phần giữ lại.
- Mỗi task dùng optimiser mới và chạy lại lịch lr của bản gộp.
- LP-G tuần tự chuẩn hoá theo thống kê của task 1.
- AP Seq-A và Seq-B lệch nhau ở t1 do GPU không tất định.
- DINOv3-B: lr của AP ở bản gộp nằm ở biên lưới, giữ nguyên.

## 3. Tiến độ Run 9 (chưa có kết quả dự đoán)

| Mục | Tình trạng |
|---|---|
| COCO DINOv2-B, lượt 1 theo phần | p01 xong (821 s), p23 xong (833 s); p45 và p67 đang chạy |
| COCO DINOv3-B, lượt 1 theo phần | p23 đang chạy; p01 chờ slot |
| O365 DINOv2-B / DINOv3-B | đang chạy / đã gửi |
| Merge (lượt 2 và 3, báo cáo N1–N4) | chờ đủ phần |

## 4. Phụ lục phân tích theo số lớp (S, U4, U4[LP], M1–M3)

- Notebook S DINOv3-B xong. Kiểm tra: S[LP] test-C trùng Run 10. L holdout lệch ≤ 0,002.
- Notebook S DINOv2-B ở nlnk1607 đang chạy.
- Khi có đủ, sẽ bổ sung vào `KET_QUA_RUN_10.md`.
