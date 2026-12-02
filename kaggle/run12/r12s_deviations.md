### Sai lệch so với prompt (phần bổ sung)

1. **Có chạy backbone trên test-C** (theo quyết định của người dùng): Run 10 và Run 12 không lưu patch của test-C, nên kiểm tra điểm test-C của L cần một lượt backbone trên 10.000 ảnh test-C. Phần học và phần giữ lại không chạy backbone (patch đã lưu của Run 10). S báo cáo tính từ điểm test-C đã lưu của Run 12; S từ điểm của lượt này chỉ để so (báo cả hai nếu lệch quá 0,01 mAP).
2. **Ngưỡng kiểm tra** (lệch điểm tối đa 1e-3, lệch mAP all tối đa 0,01) áp cho cả G lẫn L; người dùng nêu ngưỡng cho L.
3. **Chỉ học lại G và L.** LP-G, AP và bản L gộp dựng lại trong notebook (so trọng số) của Run 12 không chạy lại. G và L chỉ giải hệ sau task cuối (Run 12 giải sau mỗi task); thống kê cộng dồn và công thức giữ nguyên, nên trọng số sau task cuối là cùng một phép tính.
4. **α của S học gộp** (= 5, cả hai backbone) lấy từ `results_run10_s_*.json` (Run 10 S) và ghi cứng trong notebook cho bản (b).
5. **Nhóm số lớp** tính trên CPU (`r12s_report.py`, cùng quy ước với `kaggle/analysis/r10_count.py`) từ điểm S đã lưu, không tính trong notebook.
6. **Dự đoán** chấm trên S dedup bản (a) (α chọn trên phần giữ lại); hiệu của bản (b) ghi kèm trong bảng.
