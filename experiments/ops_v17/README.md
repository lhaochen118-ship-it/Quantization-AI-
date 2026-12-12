# ops_v17 — script vận hành đã dùng để chạy V17 (bản làm sạch, không chứa token/tên tài khoản)

Bản gốc nằm trong scratchpad của phiên và sẽ mất. Đây là bản đã thay đường dẫn cố định bằng biến môi trường. Bí mật **không bao giờ** đặt trong repo.

**Biến môi trường:**
- `REPO`: thư mục repo.
- `QLAB_SECRETS`: thư mục ngoài repo, chmod 700. Gồm:
  - `acc_u.tsv`: `user<TAB>token`;
  - `acc_map.tsv`: `user<TAB>accNN` (ánh xạ ẩn danh);
  - `keep_users.txt`: tài khoản được dùng;
  - `quota_by_user.tsv`: `user<TAB>giờ`.
- `QLAB_WORK`: thư mục làm việc của orchestrator (`state.json`, `assets.json`, `orch.out`, `stage/`).
- `PY`: Python có torch, dùng cho analyzer.

| Script | Việc | Kinh nghiệm liên quan |
|---|---|---|
| `start_v17.sh` | Khởi động `orchestrate.py` tách tiến trình. Token chỉ nằm trong env của tiến trình đó. Cần release xanh (`release/RELEASE_OK`) | QL-A57, A61 |
| `anon.sh` | Thay tên tài khoản thật bằng `accNN` trong `experiments/results/v17-*` | QL-A55, A68 |
| `commit_results.sh "msg"` | Ẩn danh, chạy analyzer, chỉ add thư mục có `orchestrator_meta.json`. **Chặn** commit nếu có file > 40 MB, tên thật, `KGAT_` hoặc `hf_`. Push lên các nhánh trong `BRANCHES` | QL-A64, A68, A69 |
| `watch.sh` | Chờ nền: sự kiện orchestrator mới (gom theo đợt, đợi 10 phút yên), kernel stage xong hoặc kẹt, orchestrator chết. Kiểm 5 phút/lần | QL-A60, A70, QL-G-V17-5 |
| `fetch_v17_dumps.sh` | Khôi phục dump V17 ngoài git (`fisher_seqZ`, `dr_curves`, `fisher_alt`) từ 2 Kaggle dataset public về đúng `experiments/results/...`, kiểm kích thước theo `MANIFEST.csv` | QL-A74 |
| `state_v17_anon.json` | Trạng thái 131 job lúc kết thúc (đã bỏ owner/slug/log): loại máy, est_h, retries, release | — |
| `stage_ready.py owner slug...` | Đăng ký model kernel public đã stage vào `assets.json` | QL-G-V17-4 |

**Stage model mới:**
- Dùng `experiments/qlab/stage_v15.py` với `QLAB_STAGE_PUBLIC=1`.
- Sửa metadata thành `enable_gpu=False`, `enable_internet=True` (CPU; T4 có thể kẹt hàng giờ).
- Push rồi chờ COMPLETE. Sau đó chạy `stage_ready.py`, thêm ánh xạ slug → HF id vào `M` nếu là model mới.
