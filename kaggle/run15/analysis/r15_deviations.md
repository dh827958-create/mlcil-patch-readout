## Sai lệch so với prompt

1. **Phần A, điểm phần giữ lại của AP:** lấy bằng cách chấm lại checkpoint AP tốt nhất đã lưu của Run 10 (`_ap_best.pt`) trên patch phần giữ lại đã lưu; mAP holdout trùng Run 10 (dòng kiểm tra). Điểm test-C của AP là điểm đã lưu của Run 10.
2. **Phần A, α của z(AP)+z(L):** chọn lại trên phần giữ lại cho mọi seed, kể cả seed 0 (Run 10 dùng α = 1); dòng kiểm tra cho thấy với α = 1, seed 0 trùng số của Run 10.
3. **Phần A, bảng theo số lớp:** tính trên CPU từ điểm test-C đã lưu của notebook (cùng quy ước với phân tích theo số lớp của Run 10).
4. **Phần B, checkpoint:** trọng số DINOv2 ViT-L/14 reg lấy qua timm (`vit_large_patch14_reg4_dinov2.lvd142m`, bản chuyển từ `dinov2_vitl14_reg4_pretrain.pth` chính thức của Meta, tải từ Hugging Face `timm/`); sha256 ghi là của tệp `model.safetensors` đã dùng, không phải của tệp `.pth` gốc.
   **Phần B, cơ sở PCA-256 của L[V0]:** DINOv2-L không có cơ sở PCA của NB1 như DINOv2-B; cơ sở là 256 vector riêng lớn nhất của hiệp phương sai patch trên phần khớp (cùng dữ liệu với các đầu L). Bảng theo số lớp và KTC theo số lớp tính trên CPU từ điểm test-C đã lưu.
5. **Phần C, số lớp đầu ra của AP:** 365 lớp của Objects365 (Run 10: 80 lớp), nên AP có 7.370.861 tham số thay vì 7.151.696; mọi phần khác giữ cấu hình Run 10.
6. **Phần C, DINOv2-B:** token 20.000 ảnh (31,5 GB) lớn hơn RAM; theo quyết định của người dùng, giữ 20k ảnh, token fp16 trên đĩa, memmap chỉ đọc, batch đọc theo chỉ số đã sắp xếp trong từng khối, không sao chép phần giữ lại vào RAM; có notebook dự phòng 10k (tự chạy nếu bản 20k bị cắt).
7. **Phần C, lưu token:** chia hai notebook (mỗi notebook nửa danh sách học, 10.000 ảnh) vì giới hạn 20 GB đầu ra của một notebook; notebook huấn luyện đọc cả hai.
8. **Phần D, "diện tích lớp":** diện tích của vật lớn nhất (không crowd) của lớp đó trong ảnh; "small hoặc medium" là diện tích < 96². Hộp bao lấy từ chú thích COCO (không crowd), đổi về toạ độ ảnh 448×448 kéo giãn. Ảnh png đổi cỡ bằng PIL bicubic (bản đồ điểm dùng token của đúng đường tiền xử lý của backbone).
