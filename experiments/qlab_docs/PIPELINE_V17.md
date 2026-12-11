# PIPELINE V17 — triển khai kế hoạch "Beyond Robust Fisher"

_Lập ngày 11/12/2026. Nguồn: `handoff/V17/` (PDF + `ideas.csv` + `experiments.csv`). Gate và DAG theo PDF §20, §23. Protocol của từng wave được đăng ký trước, file `PROTOCOL_V17_W*.md`._

## 0. Nguyên tắc tiết kiệm thời gian (áp dụng cho mọi wave)

1. **GPU chỉ làm việc bắt buộc phải có GPU:** backward lấy Fisher, GPTQ, đo NLL thật.
   - Mọi thứ còn lại chạy trên CPU từ các dump: estimator mới, phương án, regret proxy, contrast, bootstrap, chọn ứng viên.
   - Thứ tự ưu tiên CPU: CPU Kaggle trước, CPU container sau.
2. **Một lần dump, dùng nhiều lần:**
   - `fisher_seqZ__*.pt` (u_s bf16 + T_s) và `dr_curves.pt` (E, F) đủ để tính offline phương án của *mọi* estimator β, CIR, MoM, trimmed, directional median ở *mọi* ngân sách bit.
   - E và F không phụ thuộc ô W2/W3 (tier group 128), nên mỗi (model, seed) chỉ dump một lần.
3. **Một lượt backward cho mọi estimator:** `agg="multi"`.
4. **Ứng viên CPU chạy lại trên GPU qua `tierPlan__<name>`:** bitmap được đưa vào Kaggle dưới dạng dataset. Job GPU chỉ còn quantize + eval, không tính lại Fisher.
5. **Gộp thí nghiệm có chung bước đắt:** E01 + E02 + E03 nằm trong cùng job. Gate E01 vẫn xét trước khi dùng kết quả.
6. **Song song tối đa:** orchestrator lấp slot ngay khi trống (2 GPU + 5 CPU mỗi tài khoản), tải kết quả ở nền, không sleep/poll trong lượt chat. Kiểm tra định kỳ bằng lịch hẹn.
7. **Release xanh trước mỗi lần đẩy:** `release.py`, gồm `test_v17.py`.

## 1. DAG và wave

| Wave | Thí nghiệm | Dạng | Phụ thuộc | Gate |
|---|---|---|---|---|
| **W1-GPU** (đang chạy) | E01 + E02 + E03: 24 job, ~56 GPU-h | GPU | — | E01 parity → đọc E02/E03 |
| W1-CPU-a | E06 ngữ nghĩa estimator (Qwen3-0.6B/1.7B, ctx 128): proxy f·E vs token-diag vs sequence-coherent vs true-Fisher; phương án và NLL thật | **CPU Kaggle** (`job_estsem`) | — | phần chéo token có đổi quyết định không |
| W1-CPU-b | Prop. 1/2/3 trên dump thật: Cov(T,u) chiếu lên contrast, Δ_dec, ESS, biên quyết định, top-k margin; I01, I10, I17 | CPU (từ dump) | W1-GPU | H-E02, H-E02b |
| W1-CPU-c | E05 offline: nested 32/128/512, variance vs shift, bootstrap theo chuỗi | CPU (dump n512) | W1-GPU | n-scaling có thắng không |
| W1-CPU-d | E04 offline (bỏ / nhân đôi / tráo chuỗi T cao, cùng chủ đề và ngẫu nhiên) → sinh phương án ứng viên | CPU | W1-GPU | dấu hiệu theo dự đoán covariance |
| **W2-GPU** | E04 / E05 / E10 (CIR, directional median, group shrinkage) / DARQ: ứng viên CPU → NLL thật qua `tierPlan__` | GPU (chỉ quantize + eval) | W1-CPU-b/c/d | Gate A |
| W2-GPU | E11 finite-bit (α-sweep trên ≥ 20 move, Q4B/L8 W2/W3) | GPU | E01 | chế độ mà phần dư dự báo lỗi proxy |
| W2-GPU | E09 biên quyết định (2,3 / 2,6 / 3,15 / 4,15 bpw): phần lớn tính offline bằng `budget_add_bpw` + `tierPlan__` | GPU nhẹ | W1 | ≥ 15% cải thiện dự báo regret |
| W3-GPU | E12 FAR (sửa phương án bằng swap NLL thật), E13 2D exact bytes, E15 scenario regret, E16 GSM8K, E17 rate cliff, E20 kernel, E21 baseline frontier | GPU | Gate A | Gate B |
| W4-GPU | E18 họ model mới (Mistral-7B, Qwen2.5-7B, Llama-3.1-8B; cần stage offline trước), E19 70B, E23 xác nhận khoá, E24 tái lập | GPU | Gate B | Gate C/D |

E07 (cơ chế sink), E08 (Hessian × Fisher), E14 (quantizer khác) chen vào W2/W3 khi có slot trống, theo mức ưu tiên trong `experiments.csv`.

## 2. Luồng dữ liệu

```
make_plan_v17*.py → plan_v17*.json → release.py (test xanh) → orchestrate.py (Kaggle, nhiều tài khoản)
   → experiments/results/v17-*/{results.jsonl, nll_*.pt, alloc_*.pt, dr_curves.pt*, fisher_seqZ__*.pt*, fisher_sequence_diag.json}
   → analyze_v17.py (RESULTS_V17.md, results_v17.json)
   → analysis/v17/*.py (CPU: Prop. 1–3, DARQ/CIR, ứng viên → plan_*.pt → dataset Kaggle → wave sau)
(*) file lớn: gitignore; giữ trên Kaggle output (tải lại được) và trong scratch.
```

## 3. Chia việc CPU

- **CPU Kaggle** (tối đa 5 phiên mỗi tài khoản):
  - job cần model: E06, E07 bản nhỏ;
  - phân tích nặng trên dump lớn, đóng gói thành job `kind: cpu` có dump đính kèm dưới dạng dataset.
- **CPU container:** việc cần vòng lặp nhanh với người viết code: debug, test, `analyze_v17.py`, phân tích nhỏ trên kết quả JSON.

## 4. Nhịp vận hành

- Lịch kiểm tra mỗi giờ (lịch hẹn của phiên). Mỗi lần:
  - kiểm tra orchestrator còn sống, khởi động lại nếu chết (QL-A57);
  - chạy `analyze_v17.py`;
  - đọc gate;
  - commit kết quả và findings;
  - đẩy wave tiếp theo khi gate cho phép.
- Không sleep hay poll trong lượt chat (QL-A60).

## 5. Ngân sách

- **W1:** 56 GPU-h ước tính, giữ dự phòng ×1,3, tức khoảng 73 h.
- **W2:** khoảng 60–90 GPU-h. Phần lớn là quantize + eval các ứng viên; E11 khoảng 15 h.
- **W3–W4:** quyết định sau Gate A/B. Trần theo PDF: 2.160 h + 540 h dự phòng, chỉ dùng khi có nhu cầu chính đáng.
