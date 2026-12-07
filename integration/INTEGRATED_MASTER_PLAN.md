# QUANTIZATION AI — HỒ SƠ TÍCH HỢP (V9.1-INTEGRATED)

**Ngày ghép:** 07/12/2026
**Phạm vi:** Ghép toàn bộ ba nguồn nghiên cứu vào nhánh `main` của repo mà **không xoá, không sửa, không rút gọn** bất kỳ nội dung gốc nào.
**Bản chất tài liệu:** tài liệu điều hướng + đối chiếu (crosswalk) + quy tắc hợp nhất. Nó **không thay thế** báo cáo gốc nào và **không tạo thêm kết quả thực nghiệm** nào.

---

## 0. Ba nguồn được ghép

| Mã nguồn | Nguồn gốc | Vị trí trong repo | Bước đã làm (theo lộ trình 12 bước) | Kiểm tra toàn vẹn |
|---|---|---|---|---|
| **[H]** Handoff V9.0 | File zip `Quantization_AI_Full_Handoff_Phases_1-5_V9.0_AUDITED.zip` do người dùng tải lên (trạng thái nguồn V8.6) | `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/` (đã giải nén) và `handoff/original_upload/` (zip gốc, nguyên byte) | Bước 1–4 CONDITIONAL, Bước 5 BLOCKED (chưa có kết quả LLM/GPU) | 304/304 file khớp `MANIFEST_SHA256_V9.0.txt` (sau khi chép vào repo); zip gốc SHA-256 `22a26d66fd2a0b35132f47974a47bd36d1006cee722e903af6ea3bfa42e2a9b8` |
| **[LG]** Nhánh `claude/loving-galileo-fk10wr` | Commit `eaeb744`, `f3fb30f` | `docs/RESEARCH_PLAN.md`, `docs/RESEARCH_PLAN.pdf`; README gốc ở `sources/branch_readmes/README_branch_loving-galileo-fk10wr.md` | Bước 1–2 (landscape, chấm đề tài) + đề xuất hướng FORQ, lịch 23 tuần | Merge git, giữ nguyên lịch sử commit |
| **[WV]** Nhánh `claude/wonderful-volta-3nknb6` | Commit `f2c9dc8`, `b34012d` | `docs/00_…07_*.md`, `docs/03_deep_dives/`, `state/`, `templates/`; README gốc ở `sources/branch_readmes/README_branch_wonderful-volta-3nknb6.md` | Bước 1–2 (khảo sát 5 lăng kính, Qualcomm/ex-VinAI, chọn đề tài) + idea bank vòng 2 (24 ý tưởng) | Merge git, giữ nguyên lịch sử commit |

Quy tắc bảo toàn:
1. Mọi file của [H] giữ nguyên byte (đã xác minh bằng SHA-256). Không file nào trong `handoff/` bị chỉnh.
2. Mọi file của [LG] và [WV] giữ nguyên nội dung; chỉ `README.md` gốc bị xung đột khi merge nên cả hai bản README được lưu nguyên văn ở `sources/branch_readmes/`, và `README.md` mới là bản hợp nhất.
3. Thay đổi mới chỉ nằm trong `integration/`, `README.md`, và **một dòng được nối thêm (append)** vào `state/decision_log.md` (D-003). Không dòng cũ nào bị sửa.
4. Danh mục đầy đủ mọi file và SHA-256 nằm ở `integration/FILE_INVENTORY.csv`.

---

## 1. Thẩm quyền trạng thái (ai là "nguồn sự thật")

| Câu hỏi | Nguồn có thẩm quyền | Lý do |
|---|---|---|
| Trạng thái gate Bước 1–5, GPU-hours đã dùng, ràng buộc ngân sách | **[H] V8.6** (`COMPLETE_SOURCE_ARCHIVE_V8.6/05_STATE/RESEARCH_STATUS.json`, `decision_log.md`) | Là chuỗi làm việc dài nhất, có gate, decision log D001–D020+, raw logs, manifest |
| Ứng viên phương pháp mới ngoài phạm vi M04 | [LG], [WV] (và Round 4–6 của [H]) | Đều là đề xuất **chưa có bằng chứng thực nghiệm**; theo [H] cần *scope amendment* + phê duyệt ngân sách trước khi cấp GPU |
| Khảo sát Bước 1 / review Bước 2 | **Hợp nhất cả ba** (mục 3–4 bên dưới) | Ba nguồn phủ các mảng khác nhau, bổ sung cho nhau |

Hệ quả: sau khi ghép, **dự án vẫn đang ở Bước 5 (BLOCKED cho LLM/GPU)**. Các đề xuất FORQ [LG], Tiered Waterfilling / Trajectory Anatomy / NPU one-step [WV], và 24 ý tưởng idea-bank [WV] được nhập vào hồ sơ dưới dạng **ứng viên cần scope amendment** (mục 7), không phải main/backup.

---

## 2. Bản đồ 12 bước × 3 nguồn

| Bước | Tên | [H] Handoff V9.0 | [LG] loving-galileo | [WV] wonderful-volta | Trạng thái hợp nhất |
|---|---|---|---|---|---|
| 1 | Research Landscape | `outputs/step_01/` — 127 paper sàng lọc, 29 repo, 4 cụm A–D, báo cáo Qualcomm | `RESEARCH_PLAN.md` §B1 (bản đồ 9 mảng 2026), Phụ lục danh sách đọc | `01_survey.md` (5 lăng kính, 10 nhận định), `01b_qualcomm_vinai.md` | **CONDITIONAL** (bổ sung nguồn từ LG/WV, xem §3) |
| 2 | Deep Technical Review | `outputs/step_02/` — 30 paper profiles, 12 repo profiles, khung toán học | §B1–B2, §C2 (lý thuyết KL chain rule/Fisher) | `01_survey.md` §2–7, `03_deep_dives/A,B,C` | **CONDITIONAL** |
| 3 | Gap Discovery & Novelty Audit | `outputs/step_03/` — 20 gaps G03-01…20, novelty matrix | 2 nhận định chiến lược §B1 | `01_survey.md` §8, `state/gaps.md` GAP-01…12, `01b` §4 Q1–Q10 | **CONDITIONAL** (crosswalk §5) |
| 4 | Idea Generation | `outputs/step_04/` — 34 ý tưởng I04, 7 methods M04, 3 pilots | §B2 (6 đề tài, chấm điểm), §B3 dự phòng | `02_topic_selection.md` (T1–T10), `07_idea_bank.md` (24 ý tưởng) | **CONDITIONAL** (crosswalk §6) |
| 5 | Exploratory Experiments | `outputs/step_05/` — CPU diagnostics V8, 6 vòng mở rộng (283 entries), 0 GPU-h | Pilot H1/H2 tuần 3–4 (kế hoạch) | Pilot 72 giờ (kế hoạch), `04_experimental_protocol.md` | **BLOCKED cho LLM/GPU** |
| 6 | Direction Selection | NOT_STARTED | TL;DR chọn FORQ (**chưa qua gate**) | D-001 chọn sơ bộ A (**chờ pilot, G2**) | **NOT_STARTED** — hai lựa chọn sơ bộ của LG/WV được ghi là *đề xuất*, không phải quyết định |
| 7 | Scientific Discovery | NOT_STARTED | §C1–C2 (H1–H5, Prop 1–3) | `03_deep_dives/A,B` (toán, giả thuyết) | NOT_STARTED (đã có thiết kế) |
| 8 | Method Development | NOT_STARTED | §C3 (thuật toán FORQ) | `03_deep_dives/A` (tiered waterfilling) | NOT_STARTED (đã có thiết kế) |
| 9 | Iterative Optimization | NOT_STARTED | §C4, §C6 | `06_agent_operating_manual.md` | NOT_STARTED |
| 10 | Validation | NOT_STARTED | §C4 (thiết kế thí nghiệm), §C5 | `04_experimental_protocol.md` | NOT_STARTED (đã có protocol) |
| 11 | Internal Review | NOT_STARTED | §C10 (rủi ro) | `05_paper_and_release.md`, `templates/reviewer_checklist.md` | NOT_STARTED |
| 12 | Paper & Deliverables | `04_TEMPLATES/MANUSCRIPT_AND_PROPOSAL.md` | §C8 (cấu trúc repo), §C9 (dàn ý paper) | `05_paper_and_release.md` | NOT_STARTED |

---

## 3. Bước 1 hợp nhất — Research Landscape

### 3.1. Đối chiếu bản đồ lĩnh vực

| Mảng | [H] (cụm A–D) | [LG] §B1 | [WV] §1 (10 nhận định) | Kết luận hợp nhất |
|---|---|---|---|---|
| Weight-only W4/W3 | Cụm A: function/geometry đã có nhiều đối thủ | "Gần bão hoà ở 4-bit" | NĐ1: W4 theo mục tiêu từng lớp gần giới hạn thông tin (~0.1 bit) | **Đồng thuận:** không làm "rounding tốt hơn" cho W4 |
| ≤3 bit / VQ / trellis | Round 6 nhóm AH (rate–distortion, coding) — chỉ giả thuyết; không claim generic trellis/entropy coding | QTIP SOTA 2-bit; rào cản cao | NĐ8: ≤3 bit là "pha" khác; GAP-01 | Mở, nhưng [H] đặt ranh giới novelty: phải khác WaterSIC/HRQMM-II và không chỉ là entropy coding |
| W4A4 / rotation | Cụm A; P043: rotation đổi dấu MXFP4 vs NVFP4 | "Rất đông" | NĐ2: FP4 không tự động hơn INT4 | **Đồng thuận:** tránh transform mới thuần tuý; câu hỏi "khi nào rotation giúp/hại" ([H] I04-29/M04-07 FDRS ≈ [LG] dự phòng C ≈ [WV] "tránh FP4 rotation") — **3 nguồn đều xếp rủi ro scoop cao** |
| KV cache | Cụm B; F04, G08, I04-26 | Còn cơ hội ở reasoning dài/agent | NĐ6: bão hoà về số lượng paper, sụp đổ chuỗi dài chưa giải thích | Chỉ giữ câu hỏi có cơ chế mới (vd. [WV] I-4 sigma-delta, [LG] Causal STaMP) |
| Recurrent state / hybrid | Cụm B: đã nhiều công trình (STEPQuant, LoReS, LRB/BDR) | — | NĐ7: đông — tránh (GAP-11) | **Đồng thuận:** tránh |
| Reasoning / decision | Cụm C: RSQ, FAIR-Calib, OnQ, LAQuant, **OnPTQ (2609.36828)** đã phủ | "Còn thưa", chữa ở gốc PTQ → FORQ | NĐ4–5: on-policy calibration đông từ 9–11/2026 (GAP-12 "rất đông — tránh") | **Mâu thuẫn** giữa [LG] và [H]/[WV] → xem §7.1 |
| Hardware / deployment | Cụm D: legal code/scale, packing, actual bytes | — | NĐ3, NĐ9: checkpoint low-bit gốc, khoảng cách paper–triển khai | Ràng buộc bắt buộc cho mọi claim (actual bytes, real kernel) |
| Đánh giá | Token inflation, time-to-solution | Meta 2606.00206 (NeurIPS'26 oral) | NĐ10: PPL chi phối, flip rate | Phải báo task success + tokens/success + latency, không chỉ PPL |

### 3.2. Qualcomm AI Research / Residency / ex-VinAI — hợp nhất

| Nội dung | [H] | [LG] | [WV] |
|---|---|---|---|
| Danh mục công trình | `outputs/step_01/qualcomm_research.md`, paper_database (vd. P003 STaMP) | §B1 dòng Qualcomm: AdaRound, DFQ, Oscillations-QAT, Quantizable Transformers, FP8-vs-INT8, GPTVQ, LR-QAT, FPTQuant, STaMP | `01b_qualcomm_vinai.md` §1–3 (nền tảng 2019–2024, giai đoạn 2025–2026, on-device, công cụ AIMET/AI Hub) |
| Ràng buộc NPU | Cụm D | — | Scale activation tĩnh per-tensor, INT8/INT16, Hexagon INT2/4/8 |
| Follow-up đề xuất | Không gán affiliation khi chưa có bằng chứng (Residency attribution chưa chứng minh — blocker #4) | Causal STaMP cho KV cache (dự phòng B) | Q1–Q10 (Q2 ≈ Causal STaMP của [LG]; Q3 → hướng A; Q7 → hướng C; Q8 → hướng B) |

Hợp nhất: **[LG] dự phòng B ≡ [WV] Q2 ≈ [WV] V-21** ("transform coding nhân quả cho KV"). Đây là ý tưởng duy nhất được hai nhánh đề xuất độc lập, nên được ghi một mục chung `X-01` trong crosswalk (§6).

### 3.3. Những gì Bước 1 vẫn thiếu sau khi ghép
- [H]: 61 index-only papers, 0 full-text review hoàn chỉnh, repo chưa pin commit.
- [LG]/[WV]: trích dẫn arXiv ID chưa được xác minh từng mục ([WV] `state/STATUS.md` việc #5: "xác minh mọi mục `[snip]`/`[unverified]`").
- Việc cần làm: hợp nhất danh sách đọc của [LG] Phụ lục và [WV] W1 #3 (WaterSIC 2603.04956, HRQMM-II 2605.13768, 2611.01669, Great Inversion 2608.25188, HIGGS 2411.17525, LLVQ 2603.11021, ONPTQ 2609.36828, ReQAT 2606.15682, 2502.01754) vào `paper_database.csv` **dưới dạng phiên bản mới**, không ghi đè bản V8.6. Kiểm tra nhanh trong repo cho thấy WaterSIC/2603.04956, LLVQ, 2510.25602 **chưa có** trong outputs/seeds của [H]; OnPTQ (2609.36828), RSQ, QuaRot **đã có**; 2606.00206 chỉ xuất hiện trong `round3/source_audit_round3.csv` (abstract mirror).

---

## 4. Bước 2 hợp nhất — Deep Technical Review

| Chủ đề | [H] `02_Deep_Technical_Review.md` | [LG] | [WV] |
|---|---|---|---|
| Khung toán học | ‖EX‖²_F = tr(E XXᵀ Eᵀ); upstream mismatch Q(W)X_q − WX; recurrent δ_t = A_t δ_{t−1} + e_t | §C2: KL chuỗi = Σ KL theo bước trên quỹ đạo model; xấp xỉ bậc hai → trọng số Fisher softmax 1 − Σp² | `03_deep_dives/A`: reverse waterfilling, R_crit; `B`: performance difference lemma, coupled sampling |
| Baseline admission | Tier 1: BF16, RTN, GPTQ, AWQ, QuaRot; Tier 2: WUSH/CAT/FPTQuant, Qronos/BoA/TurboBoA/DRQ, RSQ/LAQuant/OnQ; Tier 3: STEPQuant, LoReS, LRB/BDR, KIVI | GPTQ/GPTAQ/QuaRot/FlatQuant/MR-GPTQ + logit penalty Meta | `04_experimental_protocol.md` (E-A0: GPTQ, AWQ, QuaRot trên Llama-3.2-1B, Qwen3-1.7B; sai lệch ≤ 0.1 PPL) |
| Matching | Cùng checkpoint, tokenizer, format, group size, calib tokens, **actual bytes** | avg@k, template cố định | Đo phần cứng thật, thống kê |

Hợp nhất: dùng **baseline admission của [H] §4.4 làm danh sách tối thiểu**, bổ sung GPTAQ, FlatQuant, MR-GPTQ ([LG]) và logit penalty 2606.00206 ([LG] H5) cho mọi ứng viên thuộc cụm reasoning; bổ sung WaterSIC/HRQMM-II/QTIP/LLVQ cho mọi ứng viên thuộc ≤3 bit ([WV] A).

---

## 5. Bước 3 — Crosswalk gaps

| [H] G03 | [WV] GAP / Q | [LG] | Ghi chú hợp nhất |
|---|---|---|---|
| G03-02 linearization INT2/3; G03-18 weight-vs-activation | GAP-01 (≤3 bit trên định dạng chuẩn), Q3, Q4 | — | Liên quan hướng A [WV] |
| G03-04 functional-subspace vs global granularity; I04-05/M04-02 PGRE | GAP-01, IV-14 (waterfilling bộ nhớ toàn cục) | — | PGRE ("global granularity là control bắt buộc") là **control bắt buộc** cho Tiered Waterfilling |
| G03-07 token flip dài hạn; G03-08 state theo consequence; G03-11 | GAP-02 (độ có hại của rẽ nhánh) | H1 (phân kỳ tập trung ở token entropy cao) | [H] C08 ("low-margin high-consequence states quan trọng hơn high-entropy states nói chung") là **giả thuyết đối nghịch trực tiếp** với trọng số entropy của FORQ → phải đưa vào control |
| G03-10 token inflation; G03-19 latency đến task success | GAP-03 (chi phí mỗi câu trả lời đúng dưới SLO) | H4 (ít overthinking) | Đồng thuận metric: tokens/success, time-to-solution |
| G03-09 tool-call/action-chain | GAP-04 (agent nhiều lượt) | — | — |
| G03-15 KV/state coupling free-running | GAP-06 (on-device tĩnh KV), Q2, Q6 | Dự phòng B (Causal STaMP) | X-01 |
| G03-17 rotation sign FP4 | (tránh FP4 rotation) | Dự phòng C | Rủi ro scoop cao — 3 nguồn đồng thuận |
| G03-20 portable recipe/backend | GAP-05 (chuyển định dạng checkpoint), GAP-10 (benchmark W4A4 không so sánh được) | — | Track repo/kỹ thuật |
| G03-01 nonlocal residual (M04-01 CNRG); G03-03 regret; G03-06 sensitivity stability | GAP-07 (so sánh mục tiêu xuyên lớp) | — | CASA làm generic cross-layer mất novelty ([H] §5.2) |
| G03-12/13/14/16 (risk migration, tail-risk, stochastic rounding, bypass) | GAP-11 recurrent state (tránh) | — | — |
| — | GAP-08 (kiến trúc không outlier + FP4 training), GAP-09 (MoE 2–3 bit) | — | Đắt; ngoài ngân sách hiện tại |
| — | GAP-12 on-policy calibration (rất đông — tránh) | **Hướng chính FORQ** | Mâu thuẫn — §7.1 |

Không gap nào được chứng nhận là duy nhất trên toàn bộ literature (đồng thuận với [H] D012).

---

## 6. Bước 4 — Crosswalk ý tưởng (đề xuất của nhánh ↔ registry [H])

Danh sách đầy đủ, máy đọc được: `integration/idea_crosswalk.csv`.

| Mã hợp nhất | Ý tưởng (nguồn) | Gần nhất trong [H] | Rủi ro novelty theo bằng chứng đã có | Đề xuất xử lý |
|---|---|---|---|---|
| X-FORQ | FORQ — Fisher-weighted On-policy Reasoning Quantization ([LG] chính) | Cụm C; RSQ (token importance), OnPTQ 2609.36828 (on-policy), OnQ, LAQuant; I04-13/M04-03 SEA-PTQ; I04-34; C08; L01 | **Cao**: [H] D008 "không claim critical-token weighting / counterfactual calibration"; [WV] GAP-12 "rất đông" | Chỉ còn cửa nếu đóng góp là **định lý phân rã + trọng số Fisher bậc hai có dự đoán định lượng** và thắng control trọng số ngẫu nhiên/entropy/margin (C08) cùng budget; ghép như *ablation arm* vào pilot SEA-PTQ thay vì candidate riêng |
| X-A | Tiered Waterfilling ([WV] hướng A, T1, 4.30) | I04-05/M04-02 PGRE; Round 6 AH01–AH06, TRD-Q; G03-02 | Trung bình: WaterSIC/HRQMM-II có waterfilling (entropy-coded, rate cao); [H] cấm claim generic trellis/entropy coding | Ứng viên scope amendment SA-01; PGRE + global granularity + actual bytes là control bắt buộc; kill nếu R_crit < 1 bit |
| X-B | Trajectory Anatomy ([WV] hướng B, T2, 3.73; I-1 gộp) | I04-13 SEA, I04-14, I04-16 beneficial flip veto, I04-26 coupling; G03-07; C08 | Trung bình–cao: ONPTQ có khái niệm "fork" | Hợp nhất với pilot SEA-PTQ (M04-03) như *instrumentation* (coupled sampling, harmful/helpful flips) — không cần GPU thêm ngoài cap M04-03 |
| X-C | NPU one-step generator ([WV] hướng C, T5) | Round 6 nhóm AK (diffusion conditional dynamics), GCD-Q | Trung bình (MixDQ gần) | Dự phòng; cần scope amendment (ngoài PTQ-LLM mặc định D002) |
| X-01 | Causal STaMP / transform coding nhân quả cho KV ([LG] dự phòng B ≡ [WV] Q2, V-21) | P003 STaMP trong paper_database; G03-15; F04 | Trung bình; cần kernel Triton | Ứng viên scope amendment SA-03 |
| X-FDRS | Rotation thích ứng theo format ([LG] dự phòng C) | I04-29 / M04-07 FDRS (deferred) | Cao (3 nguồn đồng ý) | Giữ deferred như [H] |
| X-I4 | Sigma-delta KV theo trục token ([WV] I-4, 4.43, NOVEL theo kiểm tra nhanh) | Không có mục tương ứng ("sigma" không xuất hiện trong MASTER_HYPOTHESIS_INDEX) | Chưa audit full-text (WV ghi: đọc kỹ 2607.23390 trước) | Ứng viên scope amendment SA-02 (rẻ: 0.3–0.8k GPU-h theo WV) |
| X-I2 | Định luật precision theo độ dài ngữ cảnh ([WV] I-2, 4.18) | G08 (budget weight vs KV theo context length), V02, V06 | PARTIAL | Gộp với G08 |
| Các mục còn lại của [WV] idea bank (V-18, IV-17, II-6, I-3, V-19, III-10, IV-14, V-20, VI-22, IV-16, V-21, VI-23, II-7, III-12, II-8, I-5, II-9) | [WV] `07_idea_bank.md` | xem `idea_crosswalk.csv` | Theo verdict của WV | Đưa vào registry hợp nhất dưới namespace `WV-*`, trạng thái UNTESTED |
| Bị loại ([WV]: III-11, IV-15, III-13, VI-24 — SCOOPED) | [WV] D-002 | — | Đã scooped | Giữ trong log, không theo đuổi |
| [LG] đề tài 4–6 (QAT chống dao động NVFP4; KV mixed-precision cho agent nhiều lượt; pretrain dễ lượng tử hoá) | [LG] §B2 | Agent nhiều lượt ≈ G03-09/GAP-04; pretrain ≈ GAP-08 | — | Ghi nhận, không ưu tiên |

**Lưu ý quan trọng:** đây là crosswalk dựa trên tiêu đề/mô tả và tìm kiếm từ khoá trong repo, **không phải novelty audit full-text**. Mọi verdict NOVEL/PARTIAL của [WV] là kiểm tra nhanh 2–3 truy vấn; mọi điểm số của [LG]/[WV]/[H] là triage chủ quan.

---

## 7. Mâu thuẫn giữa các nguồn và cách giải quyết

### 7.1. Hướng chính: FORQ ([LG]) vs "tránh on-policy calibration" ([WV], [H])
- [LG] chọn FORQ vì reasoning-PTQ "còn thưa", lý thuyết gọn, rẻ.
- [WV] D-001 loại on-policy calibration vì "4+ paper 9–11/2026"; [H] Phase 3 nêu OnPTQ là phản chứng làm generic counterfactual calibration mất novelty, và RSQ đã dùng token importance.
- **Giải quyết:** không chọn hướng nào là main (đúng D016 của [H]). FORQ được giữ ở dạng *giả thuyết có thể bác bỏ* với control bắt buộc: (a) on-policy không trọng số (≈ OnPTQ), (b) trọng số RSQ, (c) trọng số ngẫu nhiên cùng phân phối, (d) trọng số theo margin/consequence (C08). Nếu (d) ≥ Fisher, FORQ H3 bị bác bỏ.

### 7.2. Lịch thời gian
- [H]: Master Plan 21 ngày + tuần 4 buffer; deadline NeurIPS 2027 **chưa xác nhận**.
- [LG]: 23 tuần (05/12/2026 → giữa 5/2027), phải kiểm tra lại ngày chính thức.
- [WV]: ~5 tháng, cổng G1–G4, G2 dự kiến ~08/01/2027.
- **Giải quyết:** lịch 21 ngày của [H] là kế hoạch nội bộ cho manuscript/proposal; lịch 23 tuần là cửa sổ đến deadline. Không chuyển Bước 6 khi gate chưa đạt, bất kể lịch nào.

### 7.3. Ngân sách GPU
- [H]: 30 tài khoản × 30 h/tuần = 900 GPU-h/tuần (**do người dùng báo, chưa xác minh**); 720 main + 180 reserve/tuần; M04 caps 12→36→72h/candidate; đã dùng **0**.
- [LG]: ~1.2K–1.5K H100-h cho toàn bộ paper FORQ.
- [WV]: 3,000–5,500 H100-equivalent (`state/budget.md`), đã dùng 0.
- **Giải quyết:** dùng ledger của [H] (`04_TEMPLATES/gpu_ledger.csv`, `outputs/step_05/gpu_ledger.csv`) làm ledger duy nhất. Ước tính của [LG]/[WV] chỉ là dự toán cho scope amendment.

### 7.4. Model/benchmark
- [H] pilot: Qwen3-1.7B, Llama-3.2-3B (A); Qwen3-4B, Llama-3.2-3B-Instruct (C); GSM8K, C4, WikiText-2.
- [LG]: Qwen3-1.7B/4B/8B, R1-Distill-7B, AIME/MATH avg@k, CoT 16K.
- [WV]: Llama-3.2-1B, Qwen3-1.7B (E-A0).
- **Giải quyết:** smoke test và baseline reproduction dùng giao của các nguồn: **Qwen3-1.7B** (cả ba nguồn đều có) + Llama-3.2-3B. Chưa pin checkpoint nào.

---

## 8. Trạng thái hợp nhất (snapshot 07/12/2026)

| Hạng mục | Giá trị |
|---|---|
| Bước 1–4 | CONDITIONAL |
| Bước 5 | BLOCKED đối với LLM/GPU validation |
| Bước 6–12 | NOT_STARTED |
| GPU-hours thực tế (cả 3 nguồn) | **0** |
| GPU quota/provider đã xác minh | Chưa |
| Official LLM pilots | 0 |
| Main / backup | Chưa chọn |
| Confirmed LLM findings | 0 |
| Novelty được chứng nhận | 0 |
| Hypothesis records [H] | 317 (34 Phase 4 + 283 Phase 5, có overlap) |
| Ý tưởng/đề tài từ nhánh | [LG] 6 đề tài + FORQ H1–H5; [WV] 10 đề tài T1–T10 + 24 ý tưởng idea bank + 3 deep dives |

---

## 9. Hành động tiếp theo (Bước 5, không nhảy bước)

Giữ nguyên thứ tự của [H] §14, bổ sung các điểm ghép:

1. Xác minh GPU provider/access/SKU/quota/concurrency/license ([H] 11.1).
2. Pin checkpoint/tokenizer/dataset/code revisions và split hashes — ưu tiên Qwen3-1.7B (chung cho 3 nguồn).
3. Dựng code base thực nghiệm: hợp nhất cấu trúc `qlab/` ([WV] `04_experimental_protocol.md` §1) với cấu trúc repo [LG] §C8; dùng template run card của [H] `04_TEMPLATES/` + `templates/experiment_card.md` [WV].
4. BF16 + RTN smoke test; reproduce GPTQ/AWQ/QuaRot (≤ 0.1 PPL theo [WV] E-A0).
5. Mở original M04 cheap tier 12h chỉ khi đủ admission (SEA-PTQ → PGRE → CNRG).
6. Trong pilot SEA-PTQ, ghi thêm instrumentation của X-B (coupled sampling) và arm X-FORQ (trọng số Fisher) **trong cùng cap 12h**, chỉ nếu được phê duyệt như một sửa đổi phạm vi nhỏ.
7. Soạn scope amendment cho SA-01 (Tiered Waterfilling), SA-02 (Sigma-delta KV), SA-03 (Causal STaMP KV) — mỗi cái kèm closest-work table, kill criteria, dự toán GPU; **chờ người dùng phê duyệt**.
8. Báo cáo raw logs, null/negative results, CI, actual GPU-hours.
9. Không chuyển Bước 6 cho tới khi người dùng yêu cầu và gate đạt.

---

## 10. Thứ tự đọc sau khi ghép

1. `README.md` (repo)
2. `integration/INTEGRATED_MASTER_PLAN.md` (tài liệu này)
3. `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md`
4. `handoff/.../AUDIT_REPORT_COMPLETENESS_V9.0.md`
5. `handoff/.../COMPLETE_SOURCE_ARCHIVE_V8.6/README_CHUYEN_GIAO.md`, `PROMPT_TIEP_TUC.md`, `HO_SO_CHUYEN_GIAO.md`, `05_STATE/RESEARCH_STATUS.json`, `05_STATE/decision_log.md`
6. `docs/RESEARCH_PLAN.md` ([LG])
7. `docs/00_overview.md` → `01_survey.md` → `01b_qualcomm_vinai.md` → `02_topic_selection.md` → `03_deep_dives/` → `07_idea_bank.md` → `04`, `05`, `06` ([WV]); `state/`, `templates/`
8. `integration/idea_crosswalk.csv`, `integration/FILE_INVENTORY.csv`

---

## 11. Prompt tiếp tục (chat mới) — phiên bản sau khi ghép

> Hãy đọc repo `Quantization-AI-` nhánh `main`. Bắt đầu từ `README.md` và `integration/INTEGRATED_MASTER_PLAN.md`, sau đó đọc `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md` và các file trạng thái trong `COMPLETE_SOURCE_ARCHIVE_V8.6/05_STATE/`, rồi `docs/RESEARCH_PLAN.md` và `docs/00_overview.md`…`07_idea_bank.md`.
>
> Trạng thái: Bước 1–4 CONDITIONAL; Bước 5 BLOCKED cho LLM/GPU; GPU-hours = 0; quota chưa xác minh; chưa có main/backup; Bước 6–12 NOT_STARTED. Trạng thái gate theo V8.6 là thẩm quyền; đề xuất của nhánh loving-galileo (FORQ) và wonderful-volta (Tiered Waterfilling, Trajectory Anatomy, NPU one-step, idea bank 24 ý tưởng) là ứng viên cần scope amendment.
>
> Tiếp tục Bước 5 theo `INTEGRATED_MASTER_PLAN.md` §9. Giữ nguyên M04 pilots và caps 12→36→72h. Không cấp thêm GPU hoặc mở candidate mới khi chưa có scope amendment được phê duyệt. Không chuyển Bước 6 cho tới khi tôi yêu cầu. Phân biệt literature findings, hypotheses, CPU diagnostics và LLM-validated findings; không claim novelty đã được chứng nhận. Mọi thực nghiệm cần preregistered hypothesis, prediction, strong baseline, controls, primary metrics, kill criteria, hashes, raw logs, GPU accounting, reproducibility check; ghi cả null/negative results. Mọi thay đổi tạo version mới, không ghi đè file cũ.
