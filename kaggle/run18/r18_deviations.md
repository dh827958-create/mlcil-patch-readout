## Sai lệch so với prompt

1. **Test-C chấm bằng một lượt backbone.** Patch của test-C không được lưu, nên điểm test-C của mọi đầu (w, w^obj, 16 biến thể G / L, 8 biến thể L tăng dần) và Ridge G lấy từ một lượt backbone trong notebook (như Run 16 B). Điểm của w và Ridge G được đối chiếu với điểm đã lưu của Run 10 (bảng kiểm tra).
2. **Kiểm tra "L tăng dần = giải một lần".** Thống kê S, μ của bản tăng dần được cộng theo task (khối dedup của từng task B0-C10, theo thứ tự task) rồi giải với μ_c⁺(ρ) của bản L. Vì giới hạn bộ nhớ GPU, phần S·S^T của các task được cộng dồn vào một bộ tích luỹ chung (từng khối task cộng lần lượt), không giữ riêng từng task; số patch và tổng φ giữ riêng từng task.
3. **Giải hệ tuyến tính** bằng một lần phân rã LU của S_T + ε rồi giải cho mọi vế phải (cùng thuật toán với `torch.linalg.solve` của Run 10); kiểm tra: mAP phần giữ lại và điểm test-C của w khớp Run 10.
4. **Ghép, nhóm, KTC chạy trên CPU Kaggle** (`r18_combine.py`, notebook `mlcil-run18c-*`) từ điểm đã lưu của notebook GPU; LP-G và AP lấy từ `run16_9k_<backbone>_scores.npz` (Run 16, cùng ảnh phần giữ lại / test-C, đã kiểm id).
5. **Dự đoán và ngưỡng dừng báo riêng cho từng bản (G, L).** P1–P5, P7 và ngưỡng dừng tính cho cả hai bản; P6 và P8 là một ô mỗi backbone. P3 so với số của Run 16 B ghi trong prompt (−3,69 / −6,43); hiệu w^obj − w tính lại ở đây cũng được lưu.
6. **P7** chấm trên test-C ở ρ được chọn của mỗi bản (vòng 2 − vòng 1, nhóm all); hiệu trên phần giữ lại ghi kèm.
7. **Tài khoản chạy:** do hai tài khoản giữ đầu ra Run 10 gần hết quota GPU, notebook chạy trên tài khoản khác với bản sao dữ liệu Run 10 9k ở dạng dataset riêng tư (cùng tệp, đã kiểm qua các phép đối chiếu với Run 10 ở trên).
