## Sai lệch so với prompt

1. **Mức 18k** làm bằng cách đọc patch đã lưu của hai notebook (a9 lưu đoạn a, p2 lưu đoạn b). DINOv2-B: phần {0, 1}; DINOv3-B: cả phần {0}. Mức 9k của DINOv3-B là nửa đầu phần {0} theo thứ tự mã ảnh (8.965 ảnh); danh sách được ghi bằng sha256 ở mục từng mức.
2. **lr của AP ở biên lưới (DINOv3-B):** 9k chọn 1e-3 (biên trên), 18k chọn 1e-4 (biên dưới). Giữ nguyên vì prompt cố định lưới.
3. **eps ở biên lưới:** DINOv2-B 9k: L[V0] (eps 1e-07); DINOv2-B 18k: L[V2] (eps 1e-07); DINOv3-B 18k: L[V2] (eps 1e-07). Giữ nguyên lựa chọn trên phần giữ lại.
4. **Thời gian học:** log notebook a9 không tách thời gian từng lr của AP (ba lr huấn luyện cùng lúc trên cùng các batch) và không tách thống kê / giải của L, nên đo lại trong notebook riêng trên patch đã lưu, 1 GPU, mỗi phương pháp một lần (prompt cho phép). Thời gian chấm test-C lấy từ log a9.
5. **Phần B:** α của S và b của U4 chọn lại trên phần giữ lại cho G-RP(20000) theo cách của run đầy đủ; giá trị của run đầy đủ ghi kèm để so.
6. **S, U4, U4[LP] trong phân tích theo số lớp** lấy từ một notebook riêng (`r10s.py`): G, L[RP 8192] và LP-G dựng lại từ patch đã lưu, điểm phần giữ lại tính lại để chọn α, b. Bản DINOv2-B chạy trên nlnk1607 bằng dataset riêng tư chứa patch của Run 10 (emmdua hết slot lúc đó); bản DINOv3-B chạy trên pmaiiiii. Kiểm tra: G, L, LP-G (holdout) và S[LP] (test-C) trùng Run 10.
7. **Phân tích theo số lớp:** AP của lớp trong một nhóm dùng cặp dương của nhóm và mọi ảnh âm của lớp đó (quy ước của các nhóm diện tích). Lớp không có dương trong nhóm bị bỏ khỏi trung bình.
8. **L[V3-4096]** chỉ có thời gian, không có mAP test-C.
