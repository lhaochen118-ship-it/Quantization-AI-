# Quantization-AI — Chương trình nghiên cứu Quantization hướng tới NeurIPS

Repo này gom **toàn bộ** công việc nghiên cứu Quantization đã có, gồm ba nguồn:

| Nguồn | Nội dung | Vị trí |
|---|---|---|
| **Handoff V9.0** (zip, trạng thái V8.6) | Lộ trình 12 bước, Bước 1–5 đã thực hiện: 127 paper sàng lọc, 30 paper và 12 repo review sâu, 20 gaps, 34 ý tưởng, 7 methods, 3 pilot designs, CPU diagnostics, 6 vòng mở rộng giả thuyết (317 records) | [`handoff/`](handoff/) |
| **Nhánh `loving-galileo`** | Kế hoạch NeurIPS 2027 (23 tuần), bản đồ lĩnh vực 2026, hướng đề xuất **FORQ** (Fisher-weighted On-policy calibration cho reasoning LLM) | [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) · [PDF](docs/RESEARCH_PLAN.pdf) |
| **Nhánh `wonderful-volta`** | Khảo sát 5 lăng kính, Qualcomm/ex-VinAI, 10 đề tài, 3 deep dives (**Tiered Waterfilling**, Trajectory Anatomy, NPU one-step), idea bank 24 ý tưởng, protocol, templates, state | [`docs/00_overview.md`](docs/00_overview.md) … [`docs/07_idea_bank.md`](docs/07_idea_bank.md), [`state/`](state/), [`templates/`](templates/) |

👉 **Đọc trước:** [`integration/INTEGRATED_MASTER_PLAN.md`](integration/INTEGRATED_MASTER_PLAN.md) — bản đồ 12 bước × 3 nguồn, crosswalk landscape/gaps/ý tưởng, mâu thuẫn giữa các nguồn và cách giải quyết, trạng thái hợp nhất, hành động tiếp theo.

## Kế hoạch V1 → V2 → V3 (12–13/12/2026)

| Kế hoạch | Kết quả | Vị trí |
|---|---|---|
| V1 (SDV-KV, FRHTQ) | Loại do prior-art; falsifier SDV trượt trên 3 mô hình | [`plan_v1/`](plan_v1/) |
| V2 (A: Pareto byte-exact; B: tương quan lỗi KV) | F1/F2 → protocol + tool; G-B1 trượt; **R1 PASS**: dither V đóng 20–46% khoảng cách PPL 2-bit trên Qwen3.5 (lai) | [`plan_v2/STATUS_V2.md`](plan_v2/STATUS_V2.md) |
| **V3** (dither KV trên mô hình lai) | Đã soạn, chưa chạy | [`plan_v3/`](plan_v3/README.md) · tri thức tổng hợp [`plan_v3/KNOWLEDGE_BASE.md`](plan_v3/KNOWLEDGE_BASE.md) |

## Trạng thái hiện tại (07/12/2026)

| Hạng mục | Trạng thái |
|---|---|
| Bước 1 Research Landscape · 2 Deep Technical Review · 3 Gaps · 4 Ideas | CONDITIONAL |
| Bước 5 Exploratory Experiments | **BLOCKED cho LLM/GPU** (chỉ có CPU/synthetic diagnostics) |
| Bước 6–12 | NOT_STARTED |
| GPU-hours đã dùng | 0 (quota 900h/tuần do người dùng báo, chưa xác minh) |
| Main / backup | Chưa chọn. FORQ (loving-galileo) và Tiered Waterfilling (wonderful-volta) là **đề xuất chưa qua gate** |
| Pilot gốc được giữ | M04-03 SEA-PTQ → M04-02 PGRE → M04-01 CNRG, caps 12→36→72h |

Trạng thái gate theo handoff V8.6 là thẩm quyền; ứng viên mới từ hai nhánh cần scope amendment trước khi cấp GPU (xem `INTEGRATED_MASTER_PLAN.md` §1, §7, §9).

## Lộ trình 12 bước

1. Research Landscape → 2. Deep Technical Review → 3. Gap Discovery → 4. Idea Generation → **5. Exploratory Experiments (đang ở đây)** → 6. Direction Selection → 7. Scientific Discovery → 8. Method Development → 9. Iterative Optimization → 10. Validation → 11. Internal Review → 12. Paper & Deliverables.

## Kết luận chiến lược hợp nhất (các điểm cả ba nguồn đồng thuận)

1. Weight-only 4-bit gần bão hoà; đừng làm "rounding/transform tốt hơn" cho W4. Phần còn mở nằm ở mục tiêu tối ưu, chế độ ≤ 3 bit, activation/KV và ràng buộc định dạng phần cứng.
2. Generic rotation, cross-layer interaction, critical-token weighting và on-policy/counterfactual calibration **không đủ novelty tự thân** (CASA, OnPTQ, RSQ…).
3. Mọi claim triển khai phải dựa trên actual serialized bytes, legal packing và real kernel; báo task success, tokens/success và latency, không chỉ PPL.
4. Câu hỏi "khi nào rotation giúp/hại cho MXFP4 vs NVFP4" có rủi ro scoop cao.
5. Causal sequence transform cho KV cache (mở rộng STaMP của Qualcomm) được cả hai nhánh đề xuất độc lập → ứng viên chung X-01.

## Cấu trúc repo

```
README.md                          ← file này (hợp nhất)
integration/
  INTEGRATED_MASTER_PLAN.md        ← tài liệu tích hợp chính
  idea_crosswalk.csv               ← 41 ý tưởng/đề tài từ hai nhánh ↔ registry handoff
  FILE_INVENTORY.csv               ← mọi file trong repo + SHA-256 + nguồn
handoff/
  Quantization_AI_Full_Handoff_Phases_1-5_V9.0/   ← zip V9.0 đã giải nén, nguyên byte (304 file khớp manifest)
    MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md/.pdf/.docx
    AUDIT_REPORT_COMPLETENESS_V9.0.md, MANIFEST_SHA256_V9.0.txt
    MASTER_HYPOTHESIS_INDEX.csv, SOURCE_FILE_INVENTORY.csv, PROMPT_TIEP_TUC_CHAT_MOI.md
    Quantization_AI_Handoff_Step05_V8.6_original.zip
    COMPLETE_SOURCE_ARCHIVE_V8.6/  (01_PLAN, 02_RESEARCH_SEEDS, 03_EXECUTION, 04_TEMPLATES, 05_STATE,
                                    outputs/step_01…step_05, archive/V3…V8.5)
  original_upload/                 ← file zip gốc người dùng tải lên (nguyên byte)
docs/
  RESEARCH_PLAN.md/.pdf            ← nhánh loving-galileo
  00_overview.md … 07_idea_bank.md, 03_deep_dives/   ← nhánh wonderful-volta
state/                             ← trạng thái sống của nhánh wonderful-volta (+ D-003 ghép)
templates/                         ← templates của nhánh wonderful-volta
sources/branch_readmes/            ← README gốc của hai nhánh (nguyên văn)
```

## Thứ tự đọc

1. [`integration/INTEGRATED_MASTER_PLAN.md`](integration/INTEGRATED_MASTER_PLAN.md)
2. [`handoff/…/MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md`](handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md) và [`AUDIT_REPORT_COMPLETENESS_V9.0.md`](handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/AUDIT_REPORT_COMPLETENESS_V9.0.md)
3. `handoff/…/COMPLETE_SOURCE_ARCHIVE_V8.6/README_CHUYEN_GIAO.md`, `PROMPT_TIEP_TUC.md`, `HO_SO_CHUYEN_GIAO.md`, `05_STATE/RESEARCH_STATUS.json`, `05_STATE/decision_log.md`
4. [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md)
5. [`docs/00_overview.md`](docs/00_overview.md) → [`06_agent_operating_manual.md`](docs/06_agent_operating_manual.md) → [`state/STATUS.md`](state/STATUS.md)

## Nguyên tắc làm việc (giữ từ handoff)

- Phân biệt literature findings, hypotheses, CPU diagnostics và LLM-validated findings; không claim novelty đã được chứng nhận.
- Mọi thực nghiệm: preregistered hypothesis, prediction, strong baseline, controls, primary metrics, kill criteria, hashes, raw logs, GPU accounting, reproducibility check; ghi cả null/negative results.
- Không ghi đè dữ liệu lịch sử; mọi thay đổi tạo version mới và nối thêm vào decision log.
- Không chuyển Bước 6 cho tới khi người dùng yêu cầu và gate đạt.

## Kinh nghiệm kế thừa từ HMM-Develop
[`hmm_experience/`](hmm_experience/README.md): quy trình chạy, điều phối CPU/GPU trên Kaggle, chia luồng/chia việc, kinh nghiệm code, phương pháp nghiên cứu (protocol, thống kê, baseline, handoff) chọn lọc từ HMM-Develop (nhánh `hmm-core-localization`), kèm mức áp dụng cho dự án này.
