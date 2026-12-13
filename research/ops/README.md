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
4. **Tác vụ hẹn giờ** (của phiên 11–13/12 đã xoá ngày 13/12; phiên mới phải tự tạo) đánh thức mỗi 2 giờ (≤ 1 giờ khi có wave chờ gate). Thứ tự: kiểm `pgrep` → đọc DONE mới → chạy `analyze_*` → cập nhật RESEARCH_FINDINGS + DECISION_LOG → commit (QR-P01, QR-P02).
5. **Commit:**
   - `git add -A research`, rồi kiểm diff không chứa token, username hay owner: grep `KGAT|hf_|<các username>` phải ra 0.
   - Commit có dòng attribution; chỉ push lên branch của phiên.
6. **Kaggle CLI thủ công:** `KAGGLE_API_TOKEN=<k01> kaggle datasets status <owner>/<slug>`. Che owner khi in ra: `sed "s/$O/<owner>/g"`.

## Thời gian chạy thực tế theo gói (để lập kế hoạch; wall-time từ lúc launcher thấy RUNNING đến DONE, giờ)
| Track | Gói | Máy | n | min / trung vị / max |
|---|---|---|---|---|
| V17.5 | e00 (2 doc) | T4 / CPU | 1 / 2 | 0.33 / 0.67–1.12 |
| V17.5 | w1 (E01–E03, 12 doc) | RTX | 8 | 0.46 / 0.74 / 2.35 |
| V17.5 | e04 (streaming NLL, 24 doc) | RTX | 9 | 1.75 / 2.66 / 3.42 |
| V17.5 | e04m (ckvc_mix) | RTX | 9 | 4.58 / 4.66 / 5.24 |
| V17.5 | e05 (NIAH / GSM8K / wiki) | RTX | 6 | 2.02 / 2.09 / 2.84 |
| V17.5 | e05gdev (lưới τ) | RTX | 2 | 5.13 / 5.62 |
| V17.5 | e08 8K | RTX | 4 | 0.31 / 0.56 / 0.57 (16K: OOM ở 0.35) |
| V17.6 | e00 | T4 / CPU | 1 / 3 | 0.25 / 2.0–2.9 |
| V17.6 | w1 (E01, 8 layer) | RTX | 12 | 0.36 / 0.56 / 0.78 |
| V17.6 | e24 (E02 + E04) | RTX | 12 | 0.53 / 0.88 / 5.31 |
| V17.6 | e05c / e05d / e05e (down-only NLL) | RTX | 8 / 8 / 3 | 0.4–1.14 |
| V17.6 | e06a / e06b | RTX | 8 / 4 | 0.55 / 1.0 / 1.16 |
| V17.6 | e06c (lrot / flat / omni) | RTX | 4 | 0.73 / 1.67 / 1.73 |
| V17.6 | e07a / e07b (all-linear) | RTX | 4 / 4 | 0.92–1.82 / 1.17–2.6 |
| V17.6 | e10 (downstream, 3–4B) | RTX | 4 | 2.13 / 3.26 / 3.89 |
| V17.6 | e12 (all-linear 7B, 4 method × W6 / W4) | RTX | 6 | 6.77 / 6.78 / 7.29 (plan ước 8) |
| V17.6 | e12dn (downstream 7B) | RTX | 2 | 6.67 (plan ước 9) |

Thời gian chờ hàng đợi RTX: thường 1–10 phút; E12 khoảng 85 phút (QR-A06). Chi tiết từng job: `*/GPU_RESOURCE_LEDGER.csv`.
