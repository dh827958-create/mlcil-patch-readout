# KẾT QUẢ RUN 6 (bản tạm: P3, P4, P5 — P1 + P2 COCO đang chạy)

Cập nhật: 2026-12-01 04:3x UTC. mAP (%) trên test-C (COCO, 10.000 ảnh) trừ khi ghi khác. Khoảng tin cậy: bootstrap ghép cặp có trọng số (Run 4), 1000 lần, 2,5–97,5 %.

| Phần | Trạng thái |
|---|---|
| P1 + P2 (đường cong dữ liệu G / LP-G; LP-MSE, G-std, IRLS-k, G-w) | đang chạy (`mlcil-run6-coco-{dino,dinov3b}`, từ 03:16) |
| P3 (Objects365) | xong, OK (654 s / 662 s) |
| P4 (đường cong dữ liệu theo phần) | xong, OK (1852 s / 1963 s) |
| P5 (ảnh âm ngữ cảnh) | xong (CPU, chỉ dùng điểm đã lưu) |

## Dự đoán (đã chốt trước khi chạy)

| | DINOv2-B | DINOv3-B |
|---|---|---|
| Q1–Q4 | chờ P1 + P2 | chờ P1 + P2 |
| Q5 (Objects365: LP-G − G ≤ +1,0) | ĐÚNG (+0,81) | ĐÚNG (+0,97) |
| Q6 (U4 − LP-G > 0 ở mức nhỏ nhất và < 0 ở 72k) | ĐÚNG (+3,35 / −0,51) | ĐÚNG (+1,59 / −0,79) |
| Q7 (mức tăng LP-G − mức tăng L ≥ 1,0) | ĐÚNG (5,13 − 0,18) | ĐÚNG (3,07 − 0,18) |
| Q8 (S[LP] − LP-G ≥ 1,5 ở mọi mức) | ĐÚNG (4,34 / 3,05 / 2,26 / 1,87) | ĐÚNG (2,84 / 2,03 / 1,74 / 1,66) |
| R1 (f: LP-G < G ở ≥ 70 % lớp, val chưa dùng) | SAI (41/78) | SAI (44/78) |
| R2 (r: LP-G < G ở ≥ 70 % lớp, val chưa dùng) | SAI (7/78) | SAI (5/78) |
| R3 (tỉ lệ âm ngữ cảnh trong FP bị loại > trong FP của G, val chưa dùng) | ĐÚNG (0,584 > 0,439) | ĐÚNG (0,640 > 0,444) |
| Điều kiện bác bỏ (cả f và r < 50 % lớp), val chưa dùng | không | không |
| Điều kiện bác bỏ, test-C | không (39/77, 6/77) | **có** (36/77, 5/77) |

## P3: Objects365 (đặc trưng Run 3, 20k ảnh học)

Bảng Run 3 tính lại khớp bảng đã lưu (lệch tối đa 7e-15).

| Phương pháp | DINOv2-B small / medium / large / not_largest / all | DINOv3-B small / medium / large / not_largest / all |
|---|---|---|
| G | 14,99 / 31,34 / 47,76 / 43,22 / 50,34 | 14,65 / 30,62 / 46,31 / 42,59 / 49,85 |
| LP-G | 15,41 / 32,44 / 48,97 / 44,26 / 51,15 | 15,28 / 31,87 / 47,70 / 43,80 / 50,82 |
| L | 14,15 / 27,78 / 34,48 / 39,29 / 44,45 | 13,59 / 28,64 / 37,82 / 40,39 / 46,03 |
| S | 16,01 / 33,29 / 47,41 / 45,66 / 52,34 | 15,22 / 32,42 / 46,70 / 44,82 / 51,70 |
| U4 | 15,34 / 32,83 / 48,02 / 44,97 / 51,83 | 14,73 / 32,21 / 46,94 / 44,39 / 51,33 |
| S[LP] | 16,46 / 34,38 / 49,07 / 46,66 / 53,30 | 15,87 / 33,44 / 48,33 / 45,81 / 52,61 |
| U4[LP] | 15,61 / 33,61 / 48,88 / 45,73 / 52,46 | 15,07 / 33,01 / 48,00 / 45,17 / 52,02 |

Chọn trên holdout. DINOv2-B: lr 3e-4, epoch 260, b của U4[LP] −0,5, α của S[LP] 0,75. DINOv3-B: lr 3e-4, epoch 210, b −0,5, α 0,5.

Khoảng tin cậy, nhóm all:

| Hiệu | DINOv2-B | DINOv3-B |
|---|---|---|
| LP-G − G | [0,68; 0,94] | [0,84; 1,08] |
| U4[LP] − LP-G | [1,11; 1,51] | [1,00; 1,38] |
| S[LP] − LP-G | [2,00; 2,28] | [1,68; 1,89] |
| U4[LP] − S[LP] | [−1,01; −0,68] | [−0,76; −0,43] |
| U4 − LP-G | [0,46; 0,88] | [0,32; 0,71] |

## P4: đường cong dữ liệu theo phần (test-C, all)

DINOv2-B (1, 2, 4, 8 trên 8 phần):

| n học | (1) | G | L | S | U4 | LP-G | S[LP] | U4[LP] |
|---|---|---|---|---|---|---|---|---|
| 8.960 | 75,85 | 79,69 | 78,27 | 83,09 | 82,71 | 79,36 | 83,70 | 82,47 |
| 17.902 | 76,91 | 81,28 | 78,48 | 83,87 | 83,45 | 81,41 | 84,46 | 83,40 |
| 36.002 | 77,43 | 82,02 | 78,49 | 84,04 | 83,81 | 83,41 | 85,67 | 84,68 |
| 72.081 | 77,64 | 82,32 | 78,45 | 84,20 | 83,98 | 84,49 | 86,36 | 85,32 |

DINOv3-B (1, 2, 3, 4 trên 4 phần):

| n học | (1) | G | L | S | U4 | LP-G | S[LP] | U4[LP] |
|---|---|---|---|---|---|---|---|---|
| 17.929 | 78,32 | 80,43 | 78,36 | 82,46 | 82,46 | 80,87 | 83,71 | 82,67 |
| 35.977 | 78,90 | 81,29 | 78,46 | 82,74 | 82,94 | 82,79 | 84,82 | 84,04 |
| 53.954 | 79,07 | 81,57 | 78,56 | 82,81 | 83,10 | 83,56 | 85,30 | 84,52 |
| 72.081 | 79,14 | 81,69 | 78,54 | 82,94 | 83,16 | 83,95 | 85,61 | 84,68 |

Khoảng tin cậy, nhóm all, DINOv2-B (các mức 8.960 / 17.902 / 36.002 / 72.081):

| Hiệu | 8.960 | 17.902 | 36.002 | 72.081 |
|---|---|---|---|---|
| LP-G − G | [−0,47; −0,19] | [−0,01; 0,27] | [1,18; 1,62] | [1,93; 2,42] |
| U4 − LP-G | [2,98; 3,75] | [1,75; 2,33] | [0,11; 0,71] | [−0,81; −0,21] |
| S − LP-G | [3,44; 4,02] | [2,22; 2,71] | [0,36; 0,92] | [−0,56; −0,02] |
| S[LP] − LP-G | [4,11; 4,58] | [2,81; 3,28] | [2,09; 2,45] | [1,73; 2,01] |
| U4[LP] − LP-G | [2,73; 3,51] | [1,69; 2,30] | [1,05; 1,49] | [0,66; 1,00] |

Khoảng tin cậy, nhóm all, DINOv3-B (các mức 17.929 / 35.977 / 53.954 / 72.081):

| Hiệu | 17.929 | 35.977 | 53.954 | 72.081 |
|---|---|---|---|---|
| LP-G − G | [0,27; 0,59] | [1,28; 1,70] | [1,72; 2,24] | [1,99; 2,49] |
| U4 − LP-G | [1,33; 1,88] | [−0,12; 0,46] | [−0,77; −0,14] | [−1,08; −0,48] |
| S − LP-G | [1,29; 1,90] | [−0,43; 0,38] | [−1,14; −0,31] | [−1,36; −0,58] |
| S[LP] − LP-G | [2,63; 3,07] | [1,80; 2,23] | [1,44; 2,02] | [1,48; 1,82] |
| U4[LP] − LP-G | [1,51; 2,10] | [1,04; 1,48] | [0,78; 1,14] | [0,56; 0,91] |

Tham số chọn trên holdout của từng mức:

| Backbone | Mức | G λ | L eps, k | LP lr, epoch | U4 b | S α | U4[LP] b | S[LP] α |
|---|---|---|---|---|---|---|---|---|
| DINOv2-B | 1 | 1e-2 | 1e-7, 1 | 1e-3, 140 | 0 | 1,5 | −0,25 | 1,0 |
| DINOv2-B | 2 | 1e-3 | 1e-5, 1 | 1e-3, 70 | −0,25 | 1,0 | −0,5 | 0,75 |
| DINOv2-B | 4 | 1e-6 | 1e-5, 1 | 3e-4, 190 | −0,5 | 0,75 | −1,0 | 0,75 |
| DINOv2-B | 8 | 1e-7 | 1e-7, 1 | 3e-4, 100 | −0,5 | 0,75 | −1,25 | 0,5 |
| DINOv3-B | 1 | 1e-3 | 1e-6, 1 | 1e-3, 80 | −0,25 | 1,5 | −0,25 | 1,0 |
| DINOv3-B | 2 | 1e-7 | 1e-6, 1 | 3e-4, 180 | −0,5 | 1,0 | −0,75 | 0,75 |
| DINOv3-B | 3 | 1e-6 | 1e-7, 1 | 3e-4, 120 | −0,5 | 1,0 | −1,0 | 0,75 |
| DINOv3-B | 4 | 1e-4 | 1e-6, 1 | 3e-4, 100 | −0,5 | 0,75 | −1,0 | 0,5 |

Kiểm tra:
- Mức 72k so với Run 5 (test-C): G, L, S, U4 trùng khớp.
- LP-G, S[LP], U4[LP]: DINOv2-B trùng khớp; DINOv3-B lệch tối đa 9e-5.
- Phương pháp dạng đóng ở mức 72k so với bảng của lần chạy đầy đủ: lệch ≤ 7e-15.

## P5: linear probe loại bỏ những ảnh âm nào so với ridge

Cách đo:
- Lớp ngữ cảnh lấy từ nhãn train 72k: lift với ≥ 50 ảnh đồng xuất hiện; top 3 là ngữ cảnh, top 10 là ngữ cảnh mở rộng.
- Lớp được xét khi có ≥ 30 ảnh dương.
- Ngưỡng là mức recall 80 % của chính mô hình.
- G là mô hình 72k, điểm tính lại bằng fp32 từ các tổng đã lưu (xem mục sai lệch).

Trung vị [Q1; Q3] qua các lớp:

| Tập / backbone | f G | f LP-G | r G | r LP-G | AUROC (dương vs âm ngữ cảnh) G / LP-G | AUROC (dương vs âm dễ) G / LP-G |
|---|---|---|---|---|---|---|
| val chưa dùng, DINOv2-B (78 lớp) | 0,606 [0,374; 0,857] | 0,555 [0,332; 0,777] | 0,093 [0,033; 0,267] | 0,157 [0,059; 0,332] | 0,931 / 0,941 | 0,987 / 0,991 |
| test-C, DINOv2-B (77 lớp) | 0,638 [0,383; 0,834] | 0,633 [0,351; 0,792] | 0,098 [0,032; 0,266] | 0,154 [0,062; 0,354] | 0,939 / 0,947 | 0,987 / 0,991 |
| val chưa dùng, DINOv3-B (78 lớp) | 0,592 [0,373; 0,871] | 0,610 [0,376; 0,781] | 0,098 [0,047; 0,278] | 0,184 [0,065; 0,347] | 0,924 / 0,934 | 0,987 / 0,991 |
| test-C, DINOv3-B (77 lớp) | 0,602 [0,378; 0,789] | 0,636 [0,393; 0,818] | 0,110 [0,043; 0,281] | 0,183 [0,074; 0,361] | 0,933 / 0,945 | 0,988 / 0,992 |

Dương tính giả (FP) gộp qua các lớp:

| Tập / backbone | #lớp f LP < G | #lớp r LP < G | FP G (ngữ cảnh) | FP LP-G (ngữ cảnh) | tỉ lệ ngữ cảnh trong FP bị loại | trong FP của G |
|---|---|---|---|---|---|---|
| val chưa dùng, DINOv2-B | 41/78 | 7/78 | 42.744 (18.779) | 36.551 (15.164) | 0,584 | 0,439 |
| test-C, DINOv2-B | 39/77 | 6/77 | 13.760 (6.157) | 11.875 (4.922) | 0,655 | 0,447 |
| val chưa dùng, DINOv3-B | 44/78 | 5/78 | 45.384 (20.138) | 40.054 (16.729) | 0,640 | 0,444 |
| test-C, DINOv3-B | 36/77 | 5/77 | 14.530 (6.395) | 13.041 (5.365) | 0,692 | 0,440 |

Bảng từng lớp nằm ở `results/run6_p5_{dino,dinov3b}_{val_unused,testc}.csv`; danh sách lớp ngữ cảnh nằm trong `results/run6_p5.json`.

## Sai lệch so với prompt (đến hiện tại)

1. **P3:** không chạy các biến thể RP của (1), vì không cần cho Q5 hay bảng P3. G, L, S, U4 lấy bằng cách tính lại từ các phần đã lưu của Run 3, khớp bảng Run 3 (lệch tối đa 7e-15).
2. **P4:**
   - Thống kê của từng mức là tổng các phần đã lưu.
   - Cơ sở PCA của L là cơ sở của lần chạy đầy đủ, không fit lại theo mức.
   - Lưới LP là lr {3e-4, 1e-3}, wd 0, cosine 300 epoch, đánh giá mỗi 10 epoch. Đây là lưới của P1, không phải toàn bộ lưới của Run 5.
   - Ở mức 72k, LP-G vẫn trùng Run 5 (DINOv3-B lệch ≤ 9e-5).
3. **P5, điểm G:** điểm G của mô hình 72k chưa được lưu cho val chưa dùng, nên tính lại bằng fp32 từ các tổng đã lưu (n, Σf, Σffᵀ, Σy, Σfyᵀ), với λ của lần chạy đầy đủ (DINOv2-B 1e-7, DINOv3-B 1e-4). Cả hai tập đều dùng điểm fp32 này, không trộn với điểm fp16.
4. **P5, kiểm tra bắt buộc:**
   - (a) mAP trên val chưa dùng lệch so với bảng của lần chạy đầy đủ:
     - DINOv2-B: 82,3498 so với 82,3498, lệch tối đa 1,1e-5.
     - DINOv3-B: 81,2422 so với 81,2422, lệch tối đa 2,6e-5.
     - Cả hai < 0,01.
   - (b) mAP test-C lệch tối đa:
     - DINOv2-B 5,8e-6.
     - DINOv3-B 1,2e-5.
   - Điểm test-C so với kho fp16:
     - **Tiêu chí ban đầu:** lệch tối đa toàn cục ≤ nửa bước fp16. Đạt với DINOv2-B, không đạt với DINOv3-B.
     - **Báo cáo lần 1 (sai):** mình báo rằng các phần tử còn lại lệch "đúng một bước fp16".
     - **Báo cáo lần 2 (đính chính):** câu trên sai. Gần 0, phần tử lệch tới 24 bước (DINOv2-B) và 7 bước (DINOv3-B), với lệch tuyệt đối ≤ 5,5e-6.
     - **Tiêu chí cuối cùng (người dùng chấp nhận):** mỗi phần tử lệch ≤ nửa bước fp16 + 1e-5 tuyệt đối. Đạt với cả hai backbone. Lượng vượt nửa bước tối đa là 3,6e-6 (DINOv2-B) và 1,0e-6 (DINOv3-B), trên 800.000 phần tử. Tỉ lệ phần tử trùng fp16 là 97,6 % và 99,4 %.
5. **P1 + P2:** các sai lệch đã biết sẽ được ghi khi có kết quả:
   - IRLS chạy trên đặc trưng đã chuẩn hoá, bias không phạt, λ = r·n, λ chọn riêng cho từng k.
   - G-w dùng một λ cho mỗi w.
