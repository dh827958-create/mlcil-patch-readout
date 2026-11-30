# Khung làm việc: chạy thí nghiệm trên Kaggle

Quy trình (không có nội dung thuật toán) để dựng lại cho phiên mới. **Token API không nằm trong repo.** Người dùng đưa token mỗi phiên; script đọc `KAGGLE_TOKEN_1`, `KAGGLE_TOKEN_2`, `KAGGLE_TOKEN_3`, CLI dùng `KAGGLE_API_TOKEN`.

## 1. Tài khoản và giới hạn

| Account | Vai trò | Dataset / input sẵn có |
|---|---|---|
| `anbnhphan` (1) | chính | wheel nhân CUDA = output kernel `anbnhphan/mamba-kernels-t4-wheels`; checkpoint fine-tune = output kernel `anbnhphan/mamba-qa-finetune` |
| `nguyentphan` (2) | song song | dataset `nguyentphan/mamba-kernels-t4-wheels`, `mamba-370m-qa-ft-hotpot-squad`, `mamba-370m-qa-ft-newsqa-musique` |
| `testing36` (3) | song song | dataset `testing36/mamba-kernels-t4-wheels`, `mamba-370m-qa-ft-newsqa` |

- Tối đa **2 notebook cùng lúc / account** (3 account → 6).
- GPU **T4 x2** (`machine_shape: NvidiaTeslaT4`), ~30 giờ/tuần/account, reset có vẻ vào thứ Bảy (mục 7).
- Môi trường Kaggle (11/2026): Python 3.13, torch 2.11 + CUDA 13.0, transformers 5.x → wheel phải `cp313`.
- Output tối đa 20 GB / notebook; phiên tối đa 12 giờ.
- Output notebook dùng làm input cho notebook **cùng account** qua `kernel_sources`; khác account thì tải về và tạo dataset.

## 2. Kaggle CLI (2.2.5, token KGAT, API host `api.kaggle.com`)

| Việc | Lệnh |
|---|---|
| Danh sách | `kaggle kernels list --mine --page-size 50 -v` |
| Đẩy & chạy | `kaggle kernels push -p <thư mục .ipynb + kernel-metadata.json>` |
| Trạng thái | `kaggle kernels status <owner>/<slug>` (`QUEUED/RUNNING/COMPLETE/ERROR/CANCEL…`) |
| Log đang chạy | `timeout 40 kaggle kernels logs -f <owner>/<slug>` |
| Log đã xong | `kaggle kernels logs <owner>/<slug>` (JSON: `stream_name`, `time`, `data`) |
| Tải output | `kaggle kernels output <owner>/<slug> -p <dir> --file-pattern '(results_.*json\|.*\.log\|gains/.*)'` |
| Xoá | `kaggle kernels delete -y <owner>/<slug>` |
| Dataset | `kaggle datasets list --mine` |

- Log lỗi mã hoá tiếng Việt: `s.encode("latin-1").decode("utf-8")`.
- Trạng thái trong script: `kaggle kernels status X | grep -o 'Status\.[A-Z]*'`.

### `kernel-metadata.json` mẫu

```json
{
 "id": "<owner>/<slug>", "title": "<slug>", "code_file": "<tên>.ipynb",
 "language": "python", "kernel_type": "notebook", "is_private": true,
 "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["<owner>/<dataset>"],
 "kernel_sources": ["<owner>/<notebook có output cần dùng>"],
 "competition_sources": []
}
```

- Bước không cần GPU: `"enable_gpu": false`.
- Không viết cứng đường dẫn input: `glob("/kaggle/input/**/<tên>", recursive=True)` hoặc tìm file đánh dấu (`train_info.json`).
- Output ghi vào `/kaggle/working/`.

## 3. Nhân CUDA (causal-conv1d, mamba-ssm) trên T4

- **Bắt buộc nhân tối ưu, không có nhánh dự phòng**; lỗi thì dừng notebook.
- Cài wheel: `pip install -q --no-deps <wheel>`, lấy bằng `glob("/kaggle/input/**/<mod>-*.whl", recursive=True)`.
- Không có wheel thì build **chỉ sm_75**: vá `setup.py` → `cc_flag = ["-gencode", "arch=compute_75,code=sm_75"]`, `pip wheel --no-build-isolation --no-deps`, `TORCH_CUDA_ARCH_LIST=7.5`, `MAX_JOBS=4` (bản gốc build 9 kiến trúc, chậm ~9 lần).
- Kiểm nhân thật sự dùng: forward + backward model tí hon trong tiến trình con, đếm lời gọi `MambaInnerFn.apply` (transformers 5.x không còn `cuda_kernels_forward`).
- Notebook build wheel tách riêng, chạy một lần (`kaggle/build`).

## 4. Cấu trúc mã mỗi đợt

```
kaggle/<đợt>/
├── src/        # từng ô mã (.py) — sửa ở đây, không sửa .ipynb bằng tay
├── tools/      # make_<đợt>.py (sinh notebook + metadata), patch_*.py (thay chuỗi có assert đúng 1 lần), dryrun_*.py
├── run_<tên>/  # notebook + metadata đã sinh, để push
└── out_<tên>/  # output tải về
```

- Các notebook chỉ khác ô cấu hình đầu (`DATASET = ...`, `NB = 1..5`).
- Worker GPU ghi bằng `%%writefile worker.py`, chạy tiến trình con.
- **Dùng cả 2 GPU**: một worker / GPU (`CUDA_VISIBLE_DEVICES=i`) + hàng việc chung (`GpuPool`); fine-tune dùng DDP (`python -m torch.distributed.run --standalone --nproc_per_node=2`).
- Mỗi phép thử trong `guard(name)`: lỗi in traceback, ghi `FAILED`, chạy tiếp.
- OOM: giảm lô một nửa tới 1; vẫn hết thì trọng số fp16 (tính toán quan trọng fp32), ghi rõ trong kết quả.
- Fine-tune dài: ngân sách wall-clock; lưu checkpoint mỗi 15 phút, có `--resume`; DDP lỗi → chạy tiếp 1 GPU; dò micro-batch lớn nhất; ghi `train_info.json` (bước, số mẫu, loss, phút, độ chính xác số, các lần dự phòng); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Mỗi notebook ghi `/kaggle/working/results_<tên>.json` (tổng hợp, từng mẫu, kiểm tra, thời gian, lỗi).
- Tự kiểm bắt buộc ở đầu notebook; không qua thì bỏ các phép thử phụ thuộc.

## 5. Quy trình cho mỗi spec

1. Đọc kỹ `spec_*.md`; dùng lại mã đã có.
2. Viết `src/`, `tools/make_*.py`; sinh notebook.
3. **Chạy thử CPU trước khi đẩy**: worker thật, model ngẫu nhiên tí hon, tokenizer giả (đảo ngược được), dữ liệu tổng hợp, giả 2 GPU; phải ra tới file JSON.
4. Chọn account còn slot + quota; input cùng account.
5. `kaggle kernels push` → canh hàng đợi (mục 6).
6. Kiểm log một lần sau ~10–15 phút (cài đặt, tự kiểm, bước đầu); sau đó chỉ kiểm khi notebook dừng.
7. Tải output (bỏ file lớn), đọc JSON, báo bảng bằng tiếng Việt, ghi rõ dự phòng và cỡ mẫu.
8. Viết `results/KET_QUA_*.md`, chép mã + output vào repo, commit và push.

Chuỗi phụ thuộc: notebook sau lấy output notebook trước qua `kernel_sources`, chỉ đẩy khi notebook trước `COMPLETE`.

## 6. Canh hàng đợi

Quá **30 giây** vẫn `QUEUED` = kẹt → xoá và đẩy lại, lặp tới khi chạy; có thể sang account khác.

```bash
bash kaggle/tools/requeue.sh <owner>/<slug> $KAGGLE_API_TOKEN <thư mục push> 12 30 10
# số lần thử tối đa, số giây coi là kẹt, chu kỳ kiểm
```

## 7. Ước lượng quota GPU

CLI không trả quota. Cộng thời gian chạy (giá trị `time` cuối trong log) các notebook từ thứ Bảy gần nhất:

```bash
for k in $(kaggle kernels list --mine --page-size 50 -v | awk -F, 'NR>1 && $4>="<thứ Bảy gần nhất>" {print $1}'); do
  d=$(timeout 90 kaggle kernels logs $k | grep -o '"time":[0-9.]*' | tail -1 | cut -d: -f2); echo "$k ${d}s"; done
```

Là cận dưới (chỉ bản chạy cuối mỗi notebook). Chọn account có tổng nhỏ nhất.

## 8. Theo dõi trong phiên Claude Code cloud

- `setsid nohup … &` mất khi container khởi động lại → dùng Bash `run_in_background` (≤ 2 giờ); chờ lâu hơn thì hẹn `send_later`.
- Hẹn kiểm đúng lúc dự kiến xong, không hỏi liên tục.

## 9. Git và bảo mật

- Repo riêng tư `dh827958-create/mlcil-patch-readout` (dự án MLCIL). Dự án Mamba ở `dh827958-create/mamba-state-merge`: không trộn hai dự án.
- **Không commit token hay `KAGGLE_ACCESS.md`.** Trước commit: `grep -rn "KGAT_" .`.
- `.gitignore`: `KAGGLE_ACCESS.md`, `*.safetensors`, `*.bin`, `*.whl`, `ckpt_*/`, `wheels_*/`, `__pycache__`, `__MACOSX`. Checkpoint/wheel ở Kaggle; repo giữ metadata (`kaggle/datasets/`).
- File lớn push nhiều đợt ~100 MB; lỗi mạng thử lại tối đa 4 lần (2, 4, 8, 16 giây).

## 10. Thói quen làm việc người dùng muốn

- Trao đổi **tiếng Việt**; báo kết quả bằng bảng, nói rõ ý nghĩa thống kê, cỡ mẫu, các lần dự phòng.
- Được tự sửa lỗi và chạy lại không cần hỏi.
- **Giữ nguyên thuật toán đã kiểm**; chỉ đổi quy trình chạy khi được yêu cầu.
- Dùng cả 2 GPU; bước không cần GPU dùng accelerator None.
- Kẹt hàng đợi thì xoá và chạy lại ngay.
- Spec có chỗ không ổn (thư viện bỏ qua âm thầm, kết quả lạ) thì nói ra, đề xuất cách sửa, chờ người dùng quyết định trước khi chạy lại tốn quota.
