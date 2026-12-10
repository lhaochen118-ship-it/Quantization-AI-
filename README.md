# Quantization-AI — Chương trình nghiên cứu Quantization hướng tới NeurIPS

> **AI agent:** đọc [`CLAUDE.md`](CLAUDE.md) trước. File đó có các quy tắc bắt buộc và bảng tra cứu nhanh.
> **Người mới:** đọc [`docs/08_nhap_mon_quantization.md`](docs/08_nhap_mon_quantization.md) ([PDF](docs/08_nhap_mon_quantization.pdf)).

## Trạng thái (10/12/2026)

| Dòng nghiên cứu | Trạng thái | Kết luận chính | Đọc |
|---|---|---|---|
| **B — Vector search query-aware** (hướng chính, CPU) | Đang chạy E2 (DBpedia, MSMARCO) | **Dương:** E1 T2I 1M tăng 5–9 điểm recall@10 so với xoay ngẫu nhiên ở 2–4 bit | `handoff/HANDOFF_RESEARCH.md` §2 |
| **C — Tiered Waterfilling → c_Q** (hướng phụ, CPU) | Đang thu E2, E4 | Giả thuyết gốc **âm**; đã chuyển sang hướng c_Q | `handoff/HANDOFF_RESEARCH.md` §3 |
| **A — GPTQ = Babai nhiều layer** | Đã dừng | **Âm** về novelty | `handoff/HANDOFF_RESEARCH.md` §4 |
| **qlab V10–V14 — PTQ LLM phân bổ bit theo tier** (GPU) | Đã chạy xong V14 | Xem findings | `experiments/qlab_docs/HANDOFF.md` |
| **Lộ trình 12 bước (handoff V9.0)** | Bước 1–5 | Nền tảng khảo sát, ý tưởng, pilot CPU | `integration/INTEGRATED_MASTER_PLAN.md` |

> **Tên hướng A/B/C:** từ 10/12 dùng theo bảng trên (A = GPTQ-Babai, B = vector search, C = Tiered Waterfilling → c_Q). `docs/03_deep_dives/` và `state/STATUS.md` (05/12) dùng tên cũ: A = Tiered Waterfilling, B = Trajectory Anatomy, C = NPU one-step.

Kết quả rút gọn của mọi dòng nằm ở [`positive_findings/`](positive_findings/README.md) và [`negative_findings/`](negative_findings/README.md).

## Cấu trúc repo

```
CLAUDE.md                 ← điểm vào cho AI: quy tắc bắt buộc + tra cứu nhanh
README.md                 ← file này
quy_tac_van_hanh/         ← quy tắc vận hành Kaggle: vòng RTX/L4, tài khoản T4, slot GPU/CPU, dataset
quy_tac_toi_uu/           ← 7 quy tắc tối ưu (token Claude, code, giờ GPU/CPU, dataset public, lấp slot) + checklist
experience_faults/        ← lỗi đã mắc, theo chủ đề: code, GPU, CPU, accounts, threads, kaggle_platform, data, research_method, process
experience_good/          ← cách làm hay đã chứng minh, cùng các chủ đề
positive_findings/        ← kết quả dương, mỗi file một dòng nghiên cứu
negative_findings/        ← kết quả âm / null, mỗi file một dòng nghiên cứu
handoff/
  HANDOFF_WORK.md         ← việc đang chạy, tài khoản, dataset, bước tiếp (hướng B/C)
  HANDOFF_RESEARCH.md     ← giả thuyết, suy luận, findings hướng B/C/A
  Quantization_AI_Full_Handoff_Phases_1-5_V9.0/   ← handoff V9.0 gốc (nguyên byte, chỉ đọc)
experiments/              ← code + tài liệu + kết quả (chỉ mục: experiments/README.md)
  qlab/ qlab_docs/ analysis/ results/              ← dòng V10–V14 (GPU)
  vector_search/                                   ← hướng B
  direction_c/                                     ← hướng C
docs/                     ← khảo sát, chọn đề tài, deep dives, protocol, idea bank, kế hoạch NeurIPS, nhập môn
integration/              ← kế hoạch hợp nhất 12 bước × 3 nguồn, crosswalk ý tưởng, kiểm kê file
state/, templates/        ← trạng thái sống (STATUS, decision_log, gaps…) và template thẻ giả thuyết/thí nghiệm
sources/
  branch_readmes/         ← README gốc của hai nhánh ban đầu
  hmm_develop/            ← kinh nghiệm gốc từ dự án HMM-Develop (experience/, hmm_ref/), chỉ đọc
```

## Tra cứu theo câu hỏi

| Câu hỏi | Mở |
|---|---|
| Chạy job Kaggle thế nào, GPU nào, tài khoản nào? | `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` |
| Trước khi chạy cần kiểm tra gì để tiết kiệm? | `quy_tac_toi_uu/CHECKLIST.md` |
| Lỗi này đã từng gặp chưa? | `grep -rni "<từ khoá>" experience_faults/` |
| Có cách làm sẵn cho việc X không? | `grep -rni "<từ khoá>" experience_good/` |
| Giả thuyết H đã được kiểm chưa, kết quả ra sao? | `grep -rn "<H-ID>" positive_findings negative_findings` |
| Đang chạy gì, làm gì tiếp? | `handoff/HANDOFF_WORK.md` §4, §8 |
| Bối cảnh khảo sát, gaps, ý tưởng | `integration/INTEGRATED_MASTER_PLAN.md`, `docs/01_survey.md`, `docs/07_idea_bank.md` |

## Nguyên tắc nghiên cứu

- Phân biệt literature findings, hypotheses, CPU diagnostics và LLM-validated findings. Không claim novelty khi chưa được chứng nhận.
- Mọi thực nghiệm phải có:
  - giả thuyết đăng ký trước và dự đoán;
  - baseline mạnh và nhóm đối chứng;
  - metric chính và tiêu chí dừng;
  - hash, log thô, sổ GPU, kiểm tra tái lập.
  Ghi cả kết quả null và kết quả âm.
- Không ghi đè dữ liệu lịch sử. Mọi thay đổi tạo version mới và nối thêm vào decision log.
- Mọi kinh nghiệm hoặc finding mới phải ghi ngay vào đúng thư mục (xem `CLAUDE.md` §3).
