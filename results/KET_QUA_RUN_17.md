# KẾT QUẢ RUN 17: attentive probe trên COCO 72k (huấn luyện trực tuyến, không lưu token)

Danh sách của full run: 57.665 ảnh khớp, 14.416 ảnh giữ lại, test-C 10.000 ảnh; AP không khớp lại. mAP (%); KTC: bootstrap ghép cặp có trọng số, 1.000 lần. Mã: `kaggle/run17/`. Đầu ra: `kaggle/run17/out/`.

## Dự đoán (nhóm all trừ khi ghi khác)

| Dự đoán | DINOv2-B | DINOv3-B |
|---|---|---|
| H1: AP − LP-G ≥ +3,0 | ĐÚNG (+5,64) | ĐÚNG (+5,03) |
| H2: ghép chính − AP ≥ +0,5 và cận dưới KTC > 0 | ĐÚNG (+0,79; cận dưới +0,52) | ĐÚNG (+0,58; cận dưới +0,48) |
| H3: L chỉ khớp − AP trong [−3,0; −1,0] | ĐÚNG (-2,99) | SAI (-3,76) |
| H4: ghép chính − S[LP] ≥ +0,5 | ĐÚNG (+2,57) | ĐÚNG (+2,55) |
| H5: nhóm 5+, ghép chính − AP ≥ +1,0 | ĐÚNG (+1,02) | ĐÚNG (+1,77) |
| Chỉ báo số: ghép chính − AP ở 9k / 18k / 72k | 2,84 / 1,89 / +0,79 | 2,40 / 1,37 / +0,58 |

## DINOv2-B

AP chọn trên phần giữ lại: lr 0.0003, epoch 6 (mAP holdout 90,81); lưới lr của Run 17: {0.0001, 0.0003, 0.001}. **Ở biên:** lr không, epoch có. α ghép chính 0.5; α S[LP] 1.5.

Đường mAP phần giữ lại theo epoch:

| lr | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 0.0001 | 77,60 | 87,41 | 88,97 | 89,60 | 89,87 | 89,92 |
| 0.0003 | 86,22 | 89,34 | 90,14 | 90,56 | 90,80 | 90,81 |
| 0.001 | 87,49 | 89,27 | 90,15 | 90,43 | 90,70 | 90,64 |

test-C, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| LP-G | 41,30 / 73,33 / 88,13 / 75,69 / 84,49 |
| L chỉ khớp | 45,05 / 79,31 / 84,79 / 80,24 / 87,14 |
| L khớp lại | 45,17 / 79,33 / 84,71 / 80,26 / 87,15 |
| AP | 54,71 / 83,97 / 90,49 / 84,11 / 90,13 |
| S[LP] | 47,20 / 80,46 / 89,24 / 81,58 / 88,34 |
| ghép chính: z(AP) + α·z(L chỉ khớp) | 55,45 / 85,20 / 90,87 / 85,35 / 90,91 |
| ghép phụ: z(AP) + α·z(L khớp lại) | 55,38 / 85,20 / 90,86 / 85,33 / 90,88 |

Theo số lớp (1 / 2 / 3–4 / 5+):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 79,21 | 75,75 | 75,45 | 63,97 |
| L chỉ khớp | 70,12 | 73,82 | 78,76 | 67,98 |
| L khớp lại | 70,06 | 73,73 | 78,71 | 68,00 |
| AP | 86,49 | 83,28 | 83,16 | 74,08 |
| S[LP] | 75,81 | 77,95 | 80,32 | 70,03 |
| ghép chính: z(AP) + α·z(L chỉ khớp) | 84,05 | 82,76 | 84,42 | 75,10 |
| ghép phụ: z(AP) + α·z(L khớp lại) | 83,90 | 82,75 | 84,41 | 75,00 |

KTC:

| Hiệu | all | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|---|
| ghép chính: z(AP) + α·z(L chỉ khớp) − AP | +0,79 [+0,52; +1,06] | -2,44 [-3,78; +0,44] | -0,52 [-1,48; +0,18] | +1,26 [+0,83; +1,75] | +1,02 [-0,25; +2,12] |
| L chỉ khớp − AP | -2,99 [-3,49; -2,53] | -16,36 [-17,49; -9,60] | -9,46 [-11,02; -7,79] | -4,40 [-5,38; -3,49] | -6,10 [-8,16; -4,52] |
| AP − LP-G | +5,64 [+5,10; +6,18] | +7,28 [+2,17; +9,29] | +7,53 [+5,95; +9,08] | +7,71 [+6,81; +8,58] | +10,11 [+8,55; +11,89] |
| ghép chính: z(AP) + α·z(L chỉ khớp) − S[LP] | +2,57 [+2,23; +2,92] | +8,24 [+3,67; +9,46] | +4,80 [+3,72; +6,14] | +4,11 [+3,45; +4,75] | +5,06 [+4,04; +6,24] |

Thời gian (giây, T4×2) và bộ nhớ:

| Notebook | lr | Epoch | Huấn luyện (backbone GPU0 / GPU1; probe) | Chấm phần giữ lại | mAP holdout |
|---|---|---|---|---|---|
| mlcil-run17-dino-lr1e4 | 0.0001 | 1 | 2509 (1928 / 2444; 59) | 590 | 77,60 |
| mlcil-run17-dino-lr1e4 | 0.0001 | 2 | 1527 (1204 / 1464; 59) | 598 | 87,41 |
| mlcil-run17-dino-lr1e4 | 0.0001 | 3 | 2262 (2124 / 1430; 64) | 665 | 88,97 |
| mlcil-run17-dino-lr1e4 | 0.0001 | 4 | 2642 (2575 / 1468; 65) | 668 | 89,60 |
| mlcil-run17-dino-lr1e4 | 0.0001 | 5 | 2558 (2489 / 1429; 65) | 642 | 89,87 |
| mlcil-run17-dino-lr1e4 | 0.0001 | 6 | 2586 (2518 / 1443; 65) | 670 | 89,92 |
| mlcil-run17-dino-lr3e4 | 0.0003 | 1 | 3254 (2463 / 3192; 58) | 828 | 86,22 |
| mlcil-run17-dino-lr3e4 | 0.0003 | 2 | 1368 (1049 / 1309; 55) | 487 | 89,34 |
| mlcil-run17-dino-lr3e4 | 0.0003 | 3 | 1984 (1858 / 1309; 61) | 539 | 90,14 |
| mlcil-run17-dino-lr3e4 | 0.0003 | 4 | 2090 (2025 / 1256; 62) | 519 | 90,56 |
| mlcil-run17-dino-lr3e4 | 0.0003 | 5 | 2080 (2015 / 1255; 62) | 515 | 90,80 |
| mlcil-run17-dino-lr3e4 | 0.0003 | 6 | 2068 (2003 / 1247; 62) | 528 | 90,81 |
| mlcil-run17-dino-lr10e4 | 0.001 | 1 | 1858 (452 / 554; 73) | 467 | 87,49 |
| mlcil-run17-dino-lr10e4 | 0.001 | 2 | 796 (479 / 561; 55) | 192 | 89,27 |
| mlcil-run17-dino-lr10e4 | 0.001 | 3 | 796 (479 / 560; 54) | 198 | 90,15 |
| mlcil-run17-dino-lr10e4 | 0.001 | 4 | 843 (478 / 562; 55) | 196 | 90,43 |
| mlcil-run17-dino-lr10e4 | 0.001 | 5 | 799 (477 / 561; 55) | 193 | 90,70 |
| mlcil-run17-dino-lr10e4 | 0.001 | 6 | 807 (479 / 559; 55) | 196 | 90,64 |
- mlcil-run17-dino-lr1e4: trạng thái OK; tổng 5.12 giờ; lượt test-C 479 s; GPU tối đa 2.8, 1.1 GB; RAM tối đa 24.3 GB
- mlcil-run17-dino-lr3e4: trạng thái OK; tổng 4.64 giờ; lượt test-C 432 s; GPU tối đa 2.8, 1.1 GB; RAM tối đa 24.3 GB
- mlcil-run17-dino-lr10e4: trạng thái OK; tổng 2.13 giờ; lượt test-C 310 s; GPU tối đa 2.8, 1.1 GB; RAM tối đa 2.8 GB

Kiểm tra (so với Run 9, test-C all): LP-G 84,49, L khớp lại 87,15, S[LP] 88,34 (Run 9: xem mục kiểm tra Run 16, lệch mAP all ≤ 2e-4).

## DINOv3-B

AP chọn trên phần giữ lại: lr 0.0003, epoch 6 (mAP holdout 89,75); lưới lr của Run 17: {0.0001, 0.0003, 0.001}. **Ở biên:** lr không, epoch có. α ghép chính 0.25; α S[LP] 1.

Đường mAP phần giữ lại theo epoch:

| lr | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 0.0001 | 75,46 | 85,80 | 87,69 | 88,39 | 88,68 | 88,72 |
| 0.0003 | 84,26 | 88,14 | 89,11 | 89,55 | 89,72 | 89,75 |
| 0.001 | 86,13 | 88,19 | 88,97 | 89,36 | 89,34 | 89,30 |

test-C, small / medium / large / not_largest / all:

| Phương pháp | mAP |
|---|---|
| LP-G | 41,00 / 72,11 / 86,96 / 74,21 / 83,95 |
| L chỉ khớp | 41,09 / 76,29 / 82,41 / 77,25 / 85,22 |
| L khớp lại | 41,05 / 76,35 / 82,73 / 77,37 / 85,29 |
| AP | 51,92 / 82,49 / 89,30 / 82,32 / 88,98 |
| S[LP] | 43,74 / 78,30 / 87,79 / 79,17 / 87,01 |
| ghép chính: z(AP) + α·z(L chỉ khớp) | 51,33 / 83,37 / 90,01 / 83,25 / 89,56 |
| ghép phụ: z(AP) + α·z(L khớp lại) | 51,37 / 83,37 / 89,97 / 83,27 / 89,57 |

Theo số lớp (1 / 2 / 3–4 / 5+):

| Phương pháp | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|
| LP-G | 78,13 | 74,50 | 74,11 | 62,56 |
| L chỉ khớp | 70,51 | 72,04 | 75,27 | 65,67 |
| L khớp lại | 70,32 | 72,10 | 75,34 | 65,69 |
| AP | 83,83 | 81,20 | 81,38 | 71,71 |
| S[LP] | 76,58 | 76,01 | 77,83 | 67,81 |
| ghép chính: z(AP) + α·z(L chỉ khớp) | 84,09 | 81,36 | 82,26 | 73,47 |
| ghép phụ: z(AP) + α·z(L khớp lại) | 84,10 | 81,36 | 82,25 | 73,50 |

KTC:

| Hiệu | all | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|---|
| ghép chính: z(AP) + α·z(L chỉ khớp) − AP | +0,58 [+0,48; +0,72] | +0,27 [-0,98; +1,33] | +0,16 [-0,30; +0,56] | +0,88 [+0,62; +1,17] | +1,77 [+0,68; +2,30] |
| L chỉ khớp − AP | -3,76 [-4,28; -3,27] | -13,32 [-15,52; -8,59] | -9,16 [-10,46; -7,66] | -6,11 [-7,19; -5,06] | -6,03 [-8,17; -4,56] |
| AP − LP-G | +5,03 [+4,57; +5,54] | +5,70 [+1,23; +7,99] | +6,70 [+5,18; +8,27] | +7,27 [+6,22; +8,17] | +9,14 [+7,62; +10,84] |
| ghép chính: z(AP) + α·z(L chỉ khớp) − S[LP] | +2,55 [+2,19; +2,95] | +7,52 [+3,14; +9,08] | +5,36 [+4,06; +6,65] | +4,44 [+3,64; +5,19] | +5,66 [+4,38; +7,07] |

Thời gian (giây, T4×2) và bộ nhớ:

| Notebook | lr | Epoch | Huấn luyện (backbone GPU0 / GPU1; probe) | Chấm phần giữ lại | mAP holdout |
|---|---|---|---|---|---|
| mlcil-run17-dinov3b-lr1e4 | 0.0001 | 1 | 3582 (2692 / 3527; 51) | 870 | 75,46 |
| mlcil-run17-dinov3b-lr1e4 | 0.0001 | 2 | 2263 (1838 / 2219; 40) | 657 | 85,80 |
| mlcil-run17-dinov3b-lr1e4 | 0.0001 | 3 | 2638 (2401 / 2429; 43) | 633 | 87,69 |
| mlcil-run17-dinov3b-lr1e4-r | 0.0001 | 4 | 2144 (1506 / 1586; 43) | 557 | 88,39 |
| mlcil-run17-dinov3b-lr1e4-r | 0.0001 | 5 | 2016 (1520 / 1601; 40) | 500 | 88,68 |
| mlcil-run17-dinov3b-lr1e4-r | 0.0001 | 6 | 2021 (1520 / 1605; 40) | 502 | 88,72 |
| mlcil-run17-dinov3b-lr3e4 | 0.0003 | 1 | 3946 (2993 / 3884; 56) | 828 | 84,26 |
| mlcil-run17-dinov3b-lr3e4 | 0.0003 | 2 | 2257 (1863 / 2214; 40) | 683 | 88,14 |
| mlcil-run17-dinov3b-lr3e4 | 0.0003 | 3 | 2685 (2454 / 2438; 43) | 650 | 89,11 |
| mlcil-run17-dinov3b-lr3e4-r | 0.0003 | 4 | 2300 (1695 / 1701; 43) | 575 | 89,55 |
| mlcil-run17-dinov3b-lr3e4-r | 0.0003 | 5 | 2170 (1724 / 1764; 42) | 535 | 89,72 |
| mlcil-run17-dinov3b-lr3e4-r | 0.0003 | 6 | 2152 (1724 / 1751; 42) | 534 | 89,75 |
| mlcil-run17-dinov3b-lr10e4 | 0.001 | 1 | 2170 (1725 / 1615; 46) | 560 | 86,13 |
| mlcil-run17-dinov3b-lr10e4 | 0.001 | 2 | 2136 (1730 / 1613; 45) | 530 | 88,19 |
| mlcil-run17-dinov3b-lr10e4 | 0.001 | 3 | 2137 (1730 / 1617; 45) | 529 | 88,97 |
| mlcil-run17-dinov3b-lr10e4 | 0.001 | 4 | 2139 (1726 / 1619; 45) | 531 | 89,36 |
| mlcil-run17-dinov3b-lr10e4 | 0.001 | 5 | 2140 (1729 / 1618; 45) | 531 | 89,34 |
| mlcil-run17-dinov3b-lr10e4 | 0.001 | 6 | 2137 (1740 / 1606; 45) | 529 | 89,30 |
- mlcil-run17-dinov3b-lr1e4: trạng thái FAILED: epoch4; tổng 3.33 giờ; lượt test-C 0 s; GPU tối đa 2.4, 1.6 GB; RAM tối đa 26.3 GB; lỗi: epoch4
- mlcil-run17-dinov3b-lr1e4-r: trạng thái OK; tổng 2.28 giờ; lượt test-C 442 s; GPU tối đa 2.4, 1.6 GB; RAM tối đa 2.9 GB; ghi chú: resumed after epoch 3
- mlcil-run17-dinov3b-lr3e4: trạng thái FAILED: epoch4; tổng 3.44 giờ; lượt test-C 0 s; GPU tối đa 2.4, 1.6 GB; RAM tối đa 26.3 GB; lỗi: epoch4
- mlcil-run17-dinov3b-lr3e4-r: trạng thái OK; tổng 2.42 giờ; lượt test-C 426 s; GPU tối đa 2.4, 1.6 GB; RAM tối đa 2.9 GB; ghi chú: resumed after epoch 3
- mlcil-run17-dinov3b-lr10e4: trạng thái OK; tổng 4.59 giờ; lượt test-C 432 s; GPU tối đa 2.4, 1.6 GB; RAM tối đa 3.0 GB

Kiểm tra (so với Run 9, test-C all): LP-G 83,95, L khớp lại 85,29, S[LP] 87,01 (Run 9: xem mục kiểm tra Run 16, lệch mAP all ≤ 2e-4).

## Sai lệch so với prompt

1. **Lỗi bộ nhớ GPU ở DINOv3-B và chạy tiếp từ epoch 4.** Cả hai notebook DINOv3-B (lr 1e-4 trên testing36, lr 3e-4 trên nguyentphan) dừng giữa epoch 4 vì hết bộ nhớ GPU 0: PyTorch chỉ giữ khoảng 2,4 GB, phần còn lại (khoảng 12 GB) nằm ngoài bộ cấp phát của PyTorch, do bộ giải mã nvjpeg của torchvision cấp phát thêm mỗi lần giải mã trong một tiến trình sống lâu (khoảng 100 KB mỗi ảnh). Notebook thử (2.500 ảnh) không đủ dài để lộ lỗi này.
   - Cách sửa: giải mã + đổi cỡ 448×448 + chuẩn hoá chuyển sang một tiến trình con cho mỗi GPU, khởi động lại cho mỗi lượt dữ liệu (`r17_dec.py`); các phép tính giữ nguyên (nvjpeg trên cùng GPU, cùng nội suy bicubic, cùng chuẩn hoá), ảnh đã xử lý chuyển về tiến trình chính rồi đưa lại GPU (sao chép chính xác).
   - Chạy tiếp: notebook `…-r` nạp `ap72k_state_dinov3b_lr<lr>.pt` (lưu ở cuối epoch 3 của bản đầu) gồm trọng số mô hình, trạng thái AdamW (các moment), trạng thái lịch lr (LambdaLR: số bước đã đi) và GradScaler; thứ tự batch giữ đúng vì các hoán vị RandomState(0) của epoch 1–3 được sinh lại rồi bỏ qua; đường mAP phần giữ lại epoch 1–3 lấy từ bản đầu; mô hình mỗi epoch 1–3 được chép sang để chọn epoch.
   - So mAP phần giữ lại ở epoch 4 trước và sau khi chạy tiếp: **không so được**, vì bản đầu dừng giữa epoch 4 (trong một bước huấn luyện), chưa có điểm epoch 4. Epoch 1–3 do bản đầu chạy, epoch 4–6 do bản chạy tiếp chạy (bộ giải mã mới).
   - DINOv2-B (backbone fp16, ít bộ nhớ hơn) chạy hết 6 epoch bằng mã cũ, không lỗi.
2. **Lưới lr.** Prompt cho lưới {1e-4, 3e-4}. Cả hai backbone chọn 3e-4, epoch 6 (ở biên cả lr và epoch). Theo quyết định của người dùng: chạy thêm lr 1e-3 cho cả hai backbone để lưới trùng Run 10 {1e-4, 3e-4, 1e-3} (Run 10 chọn 3e-4 cho DINOv2-B ở 9k và 18k; 1e-3 cho DINOv3-B ở 9k). Bảng hiện tại là **tạm** cho tới khi lr 1e-3 xong.
3. **Lượt chấm điểm tách làm hai.** Prompt yêu cầu một lượt backbone qua phần giữ lại + test-C cho mọi nhánh. Ở đây: điểm AP (phần giữ lại mỗi epoch, test-C của epoch được chọn) chấm trong chính notebook huấn luyện; điểm L chỉ khớp, L khớp lại và LP-G (phần giữ lại và test-C) lấy từ bản dựng lại của Run 16 (`run16_72k_<backbone>_scores.npz`, cùng ảnh, cùng mô hình, đã kiểm khớp Run 9). Phép ghép và bootstrap chạy trên CPU Kaggle (`r17_combine.py`, notebook `mlcil-run17c-*`).
4. **Notebook test-C của lr không được chọn** cũng chấm test-C với epoch tốt nhất của lr đó (không dùng trong báo cáo).
5. **Mỗi lr một notebook, mỗi account một lr** (anbnhphan, nlnk1607, testing36, nguyentphan, dyhngg) vì quota GPU; dữ liệu và mã giống nhau.
6. **Notebook lr 1e-3 (cả hai backbone)** dùng mã sau khi sửa lỗi bộ nhớ (giải mã ảnh ở tiến trình con, `r17_dec.py`); phép tính giữ nguyên. Thời gian mỗi epoch vì thế không so trực tiếp được với các notebook lr 1e-4, 3e-4 chạy bằng mã cũ.

