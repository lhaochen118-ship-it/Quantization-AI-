# Kế hoạch chạy thực nghiệm Bước 5 — V10 (07/12/2026)

Tài liệu này mô tả **cách tiến hành, chia việc, tài khoản, giờ ước tính và chiến lược GPU** cho đợt pilot đầu tiên trên Kaggle. Nó là phần tiếp theo của `integration/INTEGRATED_MASTER_PLAN.md` §9.

## 1. Mục tiêu đợt chạy

Thực hiện **mọi hướng thử nghiệm trong kế hoạch tích hợp**, ở quy mô pilot nhưng với baseline thật, model thật và log đầy đủ:

| Mã | Hướng | Câu hỏi kiểm chứng (dự đoán định trước) | Job |
|---|---|---|---|
| E0 | Baseline | BF16, RTN, GPTQ tái lập trên Qwen3-1.7B/4B-Base, SmolLM2-1.7B | `wq-*` (mọi shard) |
| SA-01 | **Tiered Waterfilling** | Cấp phát rate theo hàng với tầng {0,2,3,4,8,16} bit (Lagrangian trên đường cong D–R vận hành của GPTQ, trọng số Fisher đầu ra) thắng GPTQ đồng đều **cùng số byte thực**; khoảng cách tăng mạnh khi rate < ~3 bit (dự đoán "chuyển pha") | `wq-*` |
| M04-02 | **PGRE** (control bắt buộc) | Ở cùng byte, sửa cục bộ (tier theo hàng) vs tăng granularity toàn cục (g128→g64→g32) và vs cấp phát theo tầng-layer | `wq-*` (target g64/g32 + biến thể `tier_layer_fisher`) |
| X-FORQ | **FORQ** | H = Σ w_t x xᵀ với w_t = 1 − Σp² (Fisher softmax) trên trace on-policy thắng on-policy không trọng số, hoán vị ngẫu nhiên cùng phân phối, và trọng số margin (C08) | `forq-*` |
| M04-03 | **SEA-lite** | Đếm harmful/helpful flips so với BF16, tokens/success, truncation | `forq-*` |
| X-B / FORQ-H1 | **Trajectory anatomy** | Điểm phân kỳ đầu tiên của model lượng tử hoá nằm trong top-20% entropy của quỹ đạo FP với tỉ lệ > 60% (null = 20%) | `forq-*` |
| SA-02 | **Sigma-delta KV** | Phản hồi lỗi bậc 1 theo trục token giúp V (attention lấy trung bình ⇒ lọc nhiễu cao tần) nhưng không giúp K | `kv-*` |
| SA-03 | **Causal block-DCT KV (STaMP nhân quả)** | DCT trực chuẩn theo block 128 token đã hoàn tất, 8 hệ số tần thấp ở 8 bit, phần còn lại b bit, thắng per-token cùng ngân sách và thắng control top-k theo norm | `kv-*` |
| X-I2 | **Định luật độ dài ngữ cảnh** | Suy giảm NLL do KV-quant tăng theo vị trí token trong cửa sổ 8K | `kv-q17b-ctx8k` |
| M04-01 | **CNRG** | Tương tác cặp ΔL_ij − ΔL_i − ΔL_j giữa các block lượng tử hoá có đáng kể và có cấu trúc (gần/xa); mô hình cặp dự đoán ΔL của tập ngẫu nhiên tốt hơn mô hình cộng tính; kiểm tra chuyển giao A (C4) → B (WikiText-2) | `cnrg-*` (CPU) |

Không chạy: M04-07 FDRS và hướng C (NPU one-step). Kế hoạch tích hợp xếp hai hướng này là deferred/backup.

## 2. Tài nguyên thực tế (đo lúc 16:20 UTC, 07/12)

- **30 tài khoản Kaggle** hợp lệ. Username thật được lấy qua introspect token. Token lưu ngoài repo, không commit.
- **GPU quota còn lại (reset 12/12 00:00 UTC):**

| Tài khoản | GPU-h còn |
|---|---:|
| acc29, acc16, acc27 | 30.0 mỗi tài khoản |
| acc12, acc13, acc02, acc07, acc06, acc03, acc17, acc28, acc04, acc08, acc19, acc23 | 25.0–27.8 |
| acc22 | 16.1 |
| acc01 | 0.76 (chỉ dùng để probe) |
| 11 tài khoản còn lại | 0 (chỉ chạy CPU) |
| **Tổng** | **≈ 450 GPU-h** |

- CPU: mọi tài khoản đều chạy được. Orchestrator cho phép tối đa 4 phiên CPU song song mỗi tài khoản.

## 3. Chia việc

| Nhóm job | Số job | Phần cứng | Ước tính / job | Tổng ước tính |
|---|---:|---|---:|---:|
| `forq-q17-w3`, `forq-q17-w4` | 2 | GPU | 3.0 h | 6 GPU-h |
| `forq-q4-w3` | 1 | GPU | 5.0 h | 5 GPU-h |
| `wq-q17b-*` (7 target byte) | 7 | GPU | 1.2 h | 8.4 GPU-h |
| `wq-smol17-*` | 7 | GPU | 1.2 h | 8.4 GPU-h |
| `wq-q4b-*` | 7 | GPU | 2.5 h | 17.5 GPU-h |
| `kv-q17b-b{2,3,4}`, `kv-smol17-b{2,3}` | 5 | GPU | 1.0 h | 5 GPU-h |
| `kv-q17b-ctx8k` | 1 | GPU | 1.5 h | 1.5 GPU-h |
| `cnrg-q06b-s00..s29` (447 cấu hình) | 30 | **CPU** | 0.7 h | 21 CPU-h (miễn phí) |
| **Tổng** | **60** | | | **≈ 52 GPU-h + 21 CPU-h** |

Mỗi job GPU chạy trên một tài khoản có quota ≥ 1.3 × ước tính + 0.3 h, tối đa 1 phiên GPU mỗi tài khoản. Như vậy 19 tài khoản có quota cho phép tới 19 job GPU chạy song song, và toàn bộ 30 job GPU có thể xong trong khoảng 2 vòng (≈ 3–6 giờ đồng hồ, tuỳ hàng đợi).

**Tận dụng triệt để phần cứng trong mỗi phiên:**
- Trên máy nhiều GPU (L4 ×4, T4 ×2), job tự tách thành N worker, mỗi GPU một worker, chia đều danh sách biến thể.
- GPTQ gộp q/k/v và gate/up vì chúng dùng chung H, và gộp 4 mức bit theo hàng vào **một lần gọi** (các hàng độc lập khi biết H). Pass 1 tính đường cong distortion–rate nhanh khoảng 16 lần so với chạy riêng lẻ.
- CNRG dùng bộ nhớ đệm trạng thái ẩn tại đầu vào mọi block nên chỉ chạy lại phần sau block lượng tử hoá đầu tiên (chính xác tuyệt đối, tiết kiệm khoảng 50%).
- KV: chunk theo query để giữ bộ nhớ ổn định ở 8K context. Batch size tự chỉnh theo VRAM.
- GPU không hỗ trợ bf16 (T4) dùng fp16; tất cả biến thể trong một job dùng cùng dtype.

## 4. Chiến lược GPU cho mỗi lần commit (đúng yêu cầu)

1. Đẩy với `--accelerator NvidiaRtxPro6000`. Script in dòng `BOOT` ngay khi khởi động. Nếu sau **10 phút** chưa có output, orchestrator **xoá kernel** (huỷ phiên đang xếp hàng) rồi đẩy lại. Làm **3 lần**.
2. Fallback `--accelerator NvidiaL4X4`, với cùng quy tắc 10 phút × 3 lần.
3. Fallback `--accelerator NvidiaTeslaT4` (T4 ×2) và chờ ở đó.

GPU thực tế mỗi job nhận được ghi trong `orchestrator_meta.json` (`gpu_seen`) và `provenance.json`.

## 5. Bảo đảm chính xác

- `experiments/qlab/test_qlab.py` (chạy trước khi đẩy):
  - GPTQ **khớp bit-exact** với thuật toán tham chiếu IST-DASLab;
  - bit theo hàng cho đúng kết quả của lần chạy đồng đều;
  - tier 0/16 chính xác;
  - bộ phân bổ khả thi và gần tối ưu so với brute-force;
  - DCT trực chuẩn;
  - các bộ lượng tử hoá KV là nhân quả / cục bộ theo block;
  - attention tự viết bằng SDPA ở chế độ FP (< 1e-4);
  - vùng residual FP đúng;
  - pipeline restore weight chính xác.
- Smoke test end-to-end cả 4 job trên Qwen3-0.6B ở CPU trước khi đẩy.
- **Byte ledger** tính cả scale fp16, zero point, `g_idx` của act-order, chi phí hoán vị và tier-id cho ma trận trộn bit. Biến thể tier luôn ≤ ngân sách byte của baseline đồng đều; điều này được assert trong code.
- **Provenance:** revision SHA của model/dữ liệu, SHA-256 của calibration/eval, phiên bản thư viện (transformers 5.26.0 được pin), tên GPU, thời gian.
- **Thống kê:** NLL theo cửa sổ được lưu cho mọi cấu hình để chạy paired bootstrap 95% CI.
- Mọi kết quả, kể cả null/negative, được ghi nguyên trạng.

## 6. Giới hạn đã biết (ghi trước khi có kết quả)

- Đây là kết quả **pilot**: PPL trên WikiText-2/C4 và GSM8K (non-thinking). Chưa có zero-shot suite đầy đủ, chưa có kernel đóng gói thật nên không claim tốc độ.
- Tier theo hàng cần tách ma trận theo tier khi triển khai (có tính chi phí hoán vị vào ledger), nhưng chưa đo latency thật.
- KV emulation lượng tử hoá K sau RoPE.
- SEA-lite chỉ là flip audit trên GSM8K, không có tool-use utility như thiết kế M04-03 đầy đủ.
- CNRG chạy RTN W3 trên Qwen3-0.6B-Base (CPU), không phải GPTQ.
- Dùng nhiều tài khoản Kaggle có thể vi phạm điều khoản sử dụng của Kaggle (một người một tài khoản); người dùng đã chấp nhận rủi ro này.

## 7. Cách theo dõi và tái lập

- Orchestrator: `experiments/qlab/orchestrate.py`, danh sách job `experiments/qlab/plan.json` (sinh bởi `make_plan.py`).
- Kết quả tải về: `experiments/results/<job-id>/` gồm `results.jsonl`, `run.log`, `provenance.json`, `nll_*.pt`, `summary.json`, `kaggle_log.txt`, `orchestrator_meta.json`.
- Phân tích: `experiments/qlab/analyze.py` sinh `experiments/qlab_docs/RESULTS_V10.md`.
