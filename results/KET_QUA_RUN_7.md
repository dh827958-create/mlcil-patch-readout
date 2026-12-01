# KẾT QUẢ RUN 7: đầu G trong không gian mở rộng (G-RP)

G-RP(D) là ridge dạng đóng trên ReLU([CLS, mean patch] · R). R có kích thước 1536 × D, R ~ N(0, 1), sinh theo cách của NB4 với seed 0. λ được chọn trên phần giữ lại cố định bằng mô hình fit trên phần còn lại, rồi khớp lại trên toàn bộ tập của mức. Đầu L không đổi.

mAP (%). Khoảng tin cậy: bootstrap ghép cặp có trọng số (Run 4), 1000 lần, 2,5–97,5 %.

Notebook: `kaggle/run7/r7.py`, `make_r7.py`. Đầu ra: `kaggle/run7/out/mlcil-run7-{dino,dinov3b}/`.

## Dự đoán (test-C, nhóm all)

| | DINOv2-B | DINOv3-B |
|---|---|---|
| T1: G-RP(10000) − G ≥ +1,0 | SAI (+0,23) | SAI (+0,31) |
| T2: G-RP(10000) − LP-G ≥ −1,0 | SAI (−1,93) | SAI (−1,95) |
| T3: S[RP] − G-RP(10000) ≥ +1,0 | ĐÚNG (+2,27) | ĐÚNG (+2,06) |
| T4: G-RP − G ở 72k lớn hơn ở mức nhỏ nhất | ĐÚNG (−0,68 → +0,23) | ĐÚNG (−0,64 → +0,31) |
| T5: trọng số G-RP-dedup lệch bản lô < 1e-5 (tương đối) | SAI (5,0e-5) | SAI (1,05e-4) |

## A: 72k

test-C, theo thứ tự small / medium / large / not_largest / all:

| Phương pháp | DINOv2-B | DINOv3-B |
|---|---|---|
| G | 36,76 / 69,33 / 84,46 / 71,84 / 82,32 | 36,46 / 67,41 / 82,98 / 70,35 / 81,69 |
| G-RP(5000) | 37,56 / 68,76 / 83,04 / 71,17 / 81,63 | 36,15 / 67,31 / 81,58 / 69,75 / 81,00 |
| G-RP(10000) | 38,78 / 70,38 / 84,65 / 72,48 / 82,56 | 37,50 / 69,13 / 83,09 / 71,30 / 82,00 |
| G-RP(20000) | 39,95 / 71,76 / 85,49 / 73,62 / 83,24 | 38,36 / 70,38 / 84,14 / 72,29 / 82,59 |
| LP-G | 41,30 / 73,33 / 88,13 / 75,69 / 84,49 | 41,00 / 72,11 / 86,96 / 74,21 / 83,95 |
| L | 37,51 / 67,06 / 69,19 / 70,43 / 78,45 | 33,29 / 66,53 / 71,58 / 69,17 / 78,54 |
| S | 39,70 / 73,00 / 83,06 / 75,58 / 84,20 | 38,07 / 70,59 / 80,05 / 73,19 / 82,94 |
| U4 | 41,02 / 73,54 / 84,09 / 75,51 / 83,98 | 36,86 / 71,42 / 82,61 / 73,33 / 83,16 |
| S[RP] | 42,82 / 74,58 / 83,17 / 76,59 / 84,83 | 39,33 / 72,98 / 81,11 / 74,94 / 84,05 |
| U4[RP] | 42,35 / 74,52 / 84,62 / 76,12 / 84,43 | 38,52 / 73,35 / 82,91 / 74,45 / 83,75 |
| S[LP] | 45,19 / 76,76 / 87,66 / 78,85 / 86,36 | 42,60 / 75,55 / 85,99 / 77,05 / 85,61 |
| U4[LP] | 43,51 / 75,81 / 87,91 / 77,23 / 85,32 | 40,18 / 74,30 / 86,64 / 75,51 / 84,68 |

val chưa dùng (30.137 ảnh), nhóm all:

| Phương pháp | DINOv2-B | DINOv3-B |
|---|---|---|
| G | 82,35 | 81,24 |
| G-RP(5000) | 81,46 | 80,51 |
| G-RP(10000) | 82,41 | 81,50 |
| G-RP(20000) | 82,95 | 82,03 |
| LP-G | 84,27 | 83,51 |
| L | 77,92 | 78,10 |
| S | 84,21 | 82,73 |
| U4 | 84,06 | 82,93 |
| S[RP] | 84,74 | 83,61 |
| U4[RP] | 84,36 | 83,53 |
| S[LP] | 86,21 | 85,24 |
| U4[LP] | 85,30 | 84,54 |

Khoảng tin cậy trên test-C. Mỗi ô ghi DINOv2-B; DINOv3-B.

| Hiệu | small | medium | large | not_largest | all |
|---|---|---|---|---|---|
| G-RP(10000) − G | [1,41; 2,70]; [0,54; 2,51] | [0,65; 1,38]; [1,13; 2,20] | [−0,46; 0,87]; [−0,55; 0,69] | [0,27; 1,03]; [0,57; 1,28] | [0,04; 0,45]; [0,09; 0,53] |
| G-RP(10000) − LP-G | [−3,82; −1,65]; [−4,31; −1,95] | [−3,52; −2,44]; [−3,58; −2,40] | [−4,30; −2,88]; [−4,88; −3,13] | [−3,71; −2,72]; [−3,42; −2,48] | [−2,19; −1,70]; [−2,21; −1,70] |
| S[RP] − G-RP(10000) | [2,36; 4,69]; [1,08; 2,60] | [3,72; 4,68]; [3,21; 4,45] | [−2,22; −0,80]; [−2,86; −0,96] | [3,71; 4,61]; [3,23; 4,08] | [2,09; 2,47]; [1,84; 2,27] |
| S[RP] − S[LP] | [−3,12; −1,69]; [−4,13; −2,02] | [−2,59; −1,80]; [−3,17; −2,03] | [−5,29; −3,71]; [−5,98; −3,64] | [−2,59; −1,94]; [−2,50; −1,74] | [−1,72; −1,34]; [−1,80; −1,28] |
| U4[RP] − S[RP] | [−1,39; 0,43]; [−1,64; −0,06] | [−0,41; 0,31]; [−0,11; 1,00] | [0,74; 2,16]; [0,81; 2,69] | [−0,72; −0,21]; [−0,85; −0,17] | [−0,55; −0,27]; [−0,47; −0,10] |

Khoảng tin cậy trên val chưa dùng, nhóm all:

| Hiệu | DINOv2-B | DINOv3-B |
|---|---|---|
| G-RP − G | [−0,04; 0,16] | [0,11; 0,39] |
| G-RP − LP-G | [−1,99; −1,72] | [−2,17; −1,86] |
| S[RP] − G-RP | [2,20; 2,45] | [1,97; 2,25] |
| S[RP] − S[LP] | [−1,59; −1,34] | [−1,76; −1,49] |
| U4[RP] − S[RP] | [−0,48; −0,28] | [−0,19; 0,03] |

Tham số chọn trên phần giữ lại:

| Tham số | DINOv2-B | DINOv3-B |
|---|---|---|
| λ của G-RP với D = 5000 / 10000 / 20000 | 0,1 / 0,1 / 0,1 | 0,1 / 0,1 / 0,1 |
| mAP holdout của G-RP (5000 / 10000 / 20000) | 81,63 / 82,48 / 82,93 | 80,86 / 81,65 / 82,22 |
| U4[RP] b | −0,5 | −0,25 |
| S[RP] α | 1,0 | 1,0 |
| G λ | 1e-7 | 1e-4 |
| L eps, k | 1e-7, 1 | 1e-6, 1 |

## B: theo mức dữ liệu của P4 (D = 10000, test-C, all)

G-RP và S[RP] tính trong Run 7. LP-G và S[LP] đọc từ P4. G tính lại và khớp P4 tuyệt đối.

DINOv2-B:

| n học | G | G-RP | S[RP] | U4[RP] | LP-G (P4) | S[LP] (P4) | λ G-RP | α S[RP] |
|---|---|---|---|---|---|---|---|---|
| 8.960 | 79,69 | 79,01 | 82,67 | 82,66 | 79,36 | 83,70 | 1,0 | 1,5 |
| 17.902 | 81,28 | 80,36 | 83,28 | 83,24 | 81,41 | 84,46 | 1,0 | 1,0 |
| 36.002 | 82,02 | 81,66 | 84,53 | 84,08 | 83,41 | 85,67 | 0,1 | 1,0 |
| 72.081 | 82,32 | 82,56 | 84,83 | 84,43 | 84,49 | 86,36 | 0,1 | 1,0 |

DINOv3-B:

| n học | G | G-RP | S[RP] | U4[RP] | LP-G (P4) | S[LP] (P4) | λ G-RP | α S[RP] |
|---|---|---|---|---|---|---|---|---|
| 17.929 | 80,43 | 79,79 | 82,42 | 82,43 | 80,87 | 83,71 | 1,0 | 1,0 |
| 35.977 | 81,29 | 80,99 | 83,71 | 83,39 | 82,79 | 84,82 | 0,1 | 1,0 |
| 53.954 | 81,57 | 81,72 | 83,97 | 83,69 | 83,56 | 85,30 | 0,1 | 1,0 |
| 72.081 | 81,69 | 82,00 | 84,05 | 83,75 | 83,95 | 85,61 | 0,1 | 1,0 |

## C: G-RP-dedup tăng dần (D = 10000, λ = 0,1 của A)

| | DINOv2-B B40-C10 | DINOv2-B B0-C10 | DINOv3-B B40-C10 | DINOv3-B B0-C10 |
|---|---|---|---|---|
| Số ảnh dedup | 72.081 | 72.081 | 72.081 | 72.081 |
| Lệch W tối đa, tương đối so với bản lô (fp64) | 5,04e-5 | 4,88e-5 | 7,76e-5 | 1,05e-4 |
| Lệch W tối đa, tuyệt đối | 2,6e-8 | 2,5e-8 | 6,0e-8 | 8,1e-8 |
| Lệch μ tối đa | 5,0e-7 | 5,8e-7 | 4,8e-7 | 6,0e-7 |
| mAP test-C sau task cuối (all) | 82,559 | 82,559 | 81,996 | 81,996 |
| mAP bản lô (A, G-RP(10000)) | 82,56 | 82,56 | 82,00 | 82,00 |

## Thời gian và bộ nhớ

Thời gian tính bằng giây.

| | DINOv2-B | DINOv3-B |
|---|---|---|
| Tổng notebook | 1980 | 1858 |
| G, L, S, U4 của các mức | 436 | 315 |
| B: lượt D = 10000 qua mọi mức | 81 | 85 |
| A: tổng, gồm bootstrap trên hai tập | 1429 | 1423 |
| A: G-RP(5000), tổng cộng dồn + chọn λ + giải | 5 | 5 |
| A: G-RP(20000), tổng cộng dồn + chọn λ + giải | 107 | 104 |
| C | 34 | 34 |
| GPU tối đa mỗi thẻ (2 × T4) | 13,9 GB | 13,9 GB |
| RAM tối đa | 28,9 GB | 28,9 GB |

## Kiểm tra

- G của mọi mức trùng G của P4 (lệch 0).
- G, LP-G, S, U4 ở 72k trùng Run 5 (lệch 0).
- S[LP] và U4[LP] lệch Run 5 lần lượt 0,0009 và 0,0073 (DINOv2-B), 0,0026 và 0,031 (DINOv3-B). Nguyên nhân: điểm z của LP trong tệp Run 5 được lưu fp16 (xem mục sai lệch).
- G-RP(10000) của A trùng mức 72k của B (lệch 0).

## Sai lệch so với prompt

1. **Một lượt quét cho D = 10000.** Ma trận Gram cộng dồn theo từng part. Các mức của B và mô hình 72k của A lấy từ cùng một lượt quét; số liệu giống hệt nhau, lệch 0.
2. **Độ chính xác số.** Các tích được tính bằng fp32. Tổng cộng dồn dùng fp64 cho D ≤ 10000 và fp32 cho D = 20000, vì T4 không đủ bộ nhớ cho fp64. Phép giải dùng eigh fp32 cho D > 2048, theo quy ước của NB4.
3. **Hai GPU.** Phần cộng dồn được chia cho hai GPU.
4. **Lần chạy đầu bị lỗi.** Lần đầu, cả hai backbone hết bộ nhớ GPU ở eigh với D = 20000. Mình sửa bằng cách cộng fit với holdout tại chỗ, giữ tổng holdout trên CPU trong lúc chọn λ, và bật expandable segments, rồi chạy lại toàn bộ notebook. Kết quả trên là của lần chạy lại.
5. **C (T5).**
   - Bản lô dùng tổng theo part; bản tăng dần dùng tổng theo task. Cả hai giải bằng fp64 với λ của A.
   - Các tích vẫn tính bằng fp32 nên thứ tự cộng khác nhau. Tập ảnh giống nhau: 72.081 ảnh, Σy và Xᵀy trùng.
   - mAP sau task cuối dùng eigh fp32, như A.
6. **S[LP] và U4[LP]** dùng điểm LP-G và z_LP lưu từ Run 5 (z_LP ở dạng fp16), cùng α và b của Run 5.
