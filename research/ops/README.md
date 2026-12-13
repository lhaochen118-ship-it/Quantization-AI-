# research/ops — vận hành launcher Kaggle cho V17.5 / V17.6

Repo public: **không bao giờ** ghi token Kaggle/HF hay username tài khoản vào đây. Token chỉ truyền qua biến môi trường, gõ trực tiếp trên dòng lệnh. Tài khoản chỉ gọi bằng alias: k01–k10, t01.

## Thành phần
| File | Việc |
|---|---|
| `kq.py` | Launcher. `python3 research/ops/kq.py loop <plan...>` lấp mỗi tài khoản 2 GPU (+ CPU nếu cho phép) theo thứ tự, giãn cách API 1,6 s, gặp 429 thì chờ 90 s, phân loại lỗi (CODE_FAIL / INFRA_FAIL / NO_OUTPUT / PUSHFAIL), tải kết quả về `results_dir/<job>`, ghi `events.log` + state. |
| `start.sh.template` | Script khởi động tách rời (setsid nohup). Bản thật nằm ở scratchpad và chứa owner. |
| `events_anon.log` | Nhật ký sự kiện launcher 11–12/12 (PUSH / RUNNING / DONE / FAIL / 429), owner đã che. Dùng để đo thời gian xếp hàng (ví dụ E12: 1,4 giờ chờ trước khi RUNNING) và tần suất 429. |
| `state_anon.json` | Trạng thái job đã ẩn danh. Launcher tự ghi; commit là "ops: state snapshot". |
| `tools/hf_asset_dl.py` | Tải model HF + viết `qlab_assets_manifest.json` (revision). Xem QR-D01: lọc pattern để không tải `consolidated*`. |
| `tools/regen_registry.py` | Sinh lại `EXPERIMENT_REGISTRY.csv` + `GPU_RESOURCE_LEDGER.csv` của cả hai track từ state + plan. |

## Biến môi trường
| Biến | Ý nghĩa |
|---|---|
| `QR_ACC` | Danh sách token, cách bởi dấu cách, **theo thứ tự k01…k07**. Alias kNN gán theo vị trí. |
| `QR_ACC_T4` | Token tài khoản chỉ có T4 (t01). |
| `QR_RETIRE` | Alias đã trả lại chủ dự án, khoá cứng (mặc định `k08 k09 k10`). |
| `QR_NO_CPU=1` | Không mở phiên CPU (quy tắc chủ dự án từ 11/12). |
| `QR_CPU_ALIASES` | Chỉ giao CPU cho các alias đã probe được (QR-A01). |
| `QR_SHARED_DS` | Alias `@SHARED` → `<owner>/qlab-assets` (model wave 1 + dữ liệu C4 / GSM8K / code). |
| `QR_EXTRA_DS` | Alias `@EXTRA` → `<owner>/qr-assets-extra` (model bổ sung). |
| `QR_EVAL_DS` | Alias `@EVAL` → `<owner>/qr-eval-tasks` (split benchmark công khai; xem `../shared/eval_dataset/`). |
| `@OWN:<slug>` | → `<owner của QR_EVAL_DS>/<slug>`, ví dụ `qr-ho-mistral7b`, `qr-ho-olmo7b` (`../shared/heldout_assets/`). |
| `QR_WORK`, `QR_API_GAP` | Thư mục làm việc (events.log, kernels, state) và khoảng giãn API. |

Owner của mọi dataset là tài khoản k01.

## Quy trình chuẩn
1. **Sinh plan:** `python3 -I research/V17.6_CellGuard/code/make_plan_v176.py` (tương tự cho v175). Plan chỉ nạp lúc launcher khởi động, nên đổi plan phải khởi động lại. Job phụ thuộc tài sản mới bật bằng cờ môi trường (ví dụ `E12_OLMO_READY=1`) sau khi `kaggle datasets status` trả `ready` (QR-A05).
2. **Khởi động / khởi động lại:**
   ```
   pkill -f "kq.py loop"; QR_ACC="<k01> … <k07>" QR_ACC_T4="<t01>" bash <scratchpad>/ops/start.sh
   ```
   Launcher nạp lại state, không đẩy trùng.
3. **Watcher nền** (timeout tối đa 2 giờ): đợi đến khi số dòng `DONE|CODE_FAIL|INFRA_FAIL|NO_OUTPUT|PUSHFAIL` trong `events.log` tăng lên **hoặc** `pgrep -f "kq.py loop"` thất bại.
4. **Tác vụ hẹn giờ** đánh thức mỗi 2 giờ (≤ 1 giờ khi có wave chờ gate). Thứ tự: kiểm `pgrep` → đọc DONE mới → chạy `analyze_*` → cập nhật RESEARCH_FINDINGS + DECISION_LOG → commit (QR-P01, QR-P02).
5. **Commit:**
   - `git add -A research`, rồi kiểm diff không chứa token, username hay owner: grep `KGAT|hf_|<các username>` phải ra 0.
   - Commit có dòng attribution; chỉ push lên branch của phiên.
6. **Kaggle CLI thủ công:** `KAGGLE_API_TOKEN=<k01> kaggle datasets status <owner>/<slug>`. Che owner khi in ra: `sed "s/$O/<owner>/g"`.
