# MLCIL patch readout (ViT đóng băng, COCO 2014)

Thí nghiệm "đi hay dừng" cho giả thuyết: trong continual learning đa nhãn (MLCIL), readout giải tích chỉ đọc CLS bỏ sót các vật không nổi bật; một readout ở mức patch, chỉ cộng dồn thống kê (không huấn luyện, không quên), lấy lại được thông tin đó.

Toàn bộ chạy trên Kaggle (2 × T4). Quy trình làm việc: `docs/KAGGLE_WORKFLOW.md`. Token Kaggle không nằm trong repo; các script đọc `KAGGLE_TOKEN_1..3`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `kaggle/probe` | kiểm tra đường dẫn dataset COCO và các backbone timm |
| `kaggle/nb1` | trích feature: CLS, trung bình patch, patch PCA; 224 và 448; DINOv2-reg, ViT-B/16 in21k, MAE |
| `kaggle/nb2` | phép thử đi-hay-dừng (các phương pháp 1–8a), phép thử độ phân giải 224 so với 448; mã dùng chung (`src/c2_lib.py`, worker) |
| `kaggle/nb4` | phép hợp "mỗi head tự quyết" (U1–U4), phần A |
| `kaggle/nb5` | xác nhận trên val chưa dùng (30.137 ảnh), phần B |
| `kaggle/nb6` | bản continual của U4 (MLCIL B40-C10, B0-C10): NB6 (quỹ đạo, mốc A và B) và NB7 (`run7_*`, chấm một lần trên val chưa dùng) |
| `results/` | các file kết quả `KET_QUA_*.md` và CSV |
| `data/meta_subset20k10k_seed0.npz` | nhãn và metadata của tập con (20k train, 10k val, seed 0), giống nhau ở mọi backbone và độ phân giải |
| `tools/` | `requeue.sh` (xoá và đẩy lại khi kẹt hàng đợi), `wait_kernel.sh` |

Mỗi thư mục `nb*` gồm `src/` (từng ô của notebook), `tools/` (sinh notebook, chạy thử trên CPU), `run_*` (notebook đã sinh và `kernel-metadata.json` để `kaggle kernels push`), `out*/` (output nhỏ tải về). Các file `meta.npz` khác được NB1 tạo lại tất định nên không lưu trùng.
