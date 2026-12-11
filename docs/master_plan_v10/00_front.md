---
title: "Quantization AI — NeurIPS Breakthrough Research Master Plan"
subtitle: "Kế hoạch nghiên cứu tổng thể V10.0 · lượng tử hoá mô hình AI hướng tới NeurIPS"
date: "10/12/2026"
---

<div class="cover-meta">

**Phiên bản:** V10.0-plan (bản đầu tiên của kế hoạch tổng thể sau khi tiếp nhận toàn bộ repository).
**Ngày:** 10/12/2026.
**Nhánh làm việc:** `claude/focused-sagan-wln53f`.
**Phạm vi đã đọc:** nhánh `main` (handoff V9.0, nhánh tích hợp V9.1, `docs/`, `state/`, `integration/`, `sources/`, `templates/`, `hmm_experience/`) và nhánh `origin/gpu-tier-quant` (V10–V14, khoảng 280 job GPU).
**Người thực thi dự kiến:** một AI agent khác, dưới sự giám sát của chủ dự án.
**Tình trạng:** bản kế hoạch. Không có kết quả nào trong tài liệu được bịa ra. Mọi khẳng định đều được gắn nhãn bằng chứng (§0.3).

</div>

# Phần 0. Tóm tắt điều hành và cách đọc

## 0.1 Năm điều quan trọng nhất

1. **Trạng thái thật của dự án khác hẳn những gì nhánh `main` ghi.**
   - `main` (V9.1) ghi "0 GPU-giờ, Bước 5 BLOCKED, chưa có hướng chính".
   - Nhánh `origin/gpu-tier-quant` đã chạy khoảng 280 job GPU (V10–V14, 07–10/12/2026) với protocol khoá trước.
   - Kết quả trên nhánh này: phương pháp **tier_row_fisher_234** (phân bổ bit {2,3,4} theo từng hàng, dựa trên output-Fisher và đường cong distortion–rate đo được, có sổ byte thật) **thắng GPTQ tốt nhất ở cùng số byte** trong dải 2–3 bit, trên 7 họ mô hình đến Llama-3-70B.
   - Vì vậy kế hoạch này lấy nhánh GPU làm nguồn thẩm quyền cho dòng tier và coi `state/` của `main` là đã cũ (§I.3).
2. **Hướng chính đề xuất là "Hybrid".** Một bài phương pháp đã có bằng chứng mạnh (tier), được nâng lên bằng một **lý thuyết hai chế độ**:
   - **chế độ bậc hai (curvature):** ΔL ≈ ½ tr(GΔAΔᵀ), giải thích vì sao phân bổ theo output-Fisher thắng;
   - **chế độ vượt biên quyết định (margin-crossing):** giải thích vì sao 2 bit sụp và vì sao proxy bậc hai mất tác dụng ở đó.

   Tên làm việc của hướng này là **KRONOS-Tier** (Kronecker-factored, Output-curvature, Noise-aware Sensitivity tiers). Đây là [PM], chi tiết ở §V.1 và §VII.
3. **Hai chẩn đoán CPU mới chạy trong phiên này (Qwen3-0.6B-Base)** cho bằng chứng sơ bộ [PRE] cho cấu trúc Kronecker:
   - Độ nhạy theo từng phần tử s_rc gần như tách được thành "hàng × cột" trong không gian log: R² trung vị 0,965.
   - **Trục nào mang phương sai thì phụ thuộc loại module:**
     - q_proj chủ yếu theo hàng: phương sai log 2,13 so với 0,74.
     - o_proj và down_proj gần như **chỉ theo cột**: phương sai theo hàng chỉ 0,05.
   - Riêng k_proj và v_proj, dạng K-FAC "tích các biên" sai 4–7 lần. Nguyên nhân: khoảng **89–90% năng lượng gradient rơi vào token đầu tiên** (attention sink).
   - Đây là cơ sở cho hai ý tưởng mới: phân bổ 2-D theo trục phụ thuộc module, và phân bổ "tách sink" (§IV, A-06/A-07).
4. **Ba hướng cũ bị hạ cấp, có lý do:**
   - **FORQ:** null trên GPU (p ≥ 0,14). Ngoài ra, cơ chế đã bị QWER (arXiv 2612.01177, 01/12/2026), 2601.11663, RSQ và GuidedQuant phủ phần lớn.
   - **Sigma-delta KV:** K sụp, PPL khoảng 10⁴. Cơ chế đã xác minh là đuôi dương của sai số score.
   - **On-policy calibration tổng quát:** đông đúc (OnPTQ, QWER, OPD, RECAP).
5. **Rủi ro lớn nhất của bài chính là novelty so với mixed-precision** (OWQ, CLAQ, MixLLM, CMPQ, SliM-LLM, HAWQ) **và bốn control còn thiếu**: random-tier, shuffled-Fisher, module-heuristic, oracle. Kế hoạch đặt các control này ở đầu hàng đợi (E01) với kill criteria rõ ràng.

## 0.2 Lộ trình ngắn

| Giai đoạn | Thời gian (ước lượng) | Mục tiêu | Cổng quyết định |
|---|---|---|---|
| G-A: Củng cố | Tuần 1–3 (12/2026) | Control còn thiếu (E01), 70B ≥ 3 seed (E02), kiểm tra K-FAC trên GPU (E04), novelty baselines (E20) | Nếu random/shuffled-Fisher đạt ≥ 70% mức lợi thì tier mất luận điểm "Fisher"; chuyển sang câu chuyện "dispersion + ledger" (§VII.5) |
| G-B: Lý thuyết + mở rộng | Tuần 3–8 | Phân bổ 2-D theo module và tách sink (E05, E06), luật hoà vốn bit (E03), đánh giá sinh dài và lập luận (E07) | Chọn 1 trong 2 khung bài (§VIII.1) |
| G-C: Khám phá | Tuần 4–12 (song song) | Margin-crossing (E08–E10), đuôi K và luật độ dài (E11–E12) | Đạt hoặc không đạt H-M1..M4 |
| G-D: Phần cứng | Tuần 6–14 | Kernel M ≥ 8 (E15), tier định dạng MXFP/NVFP (E16) | Speedup thật hoặc rút claim tốc độ |
| G-E: Viết bài | Tuần 14–22 (deadline NeurIPS 2027 dự kiến giữa tháng 5; **cần xác minh** khi CFP ra) | Bản thảo, rebuttal pack, artifact | Checklist §VIII.7 |

## 0.3 Nhãn bằng chứng dùng trong toàn tài liệu (§12 của prompt)

| Nhãn | Nghĩa | Ví dụ trong tài liệu |
|---|---|---|
| **[VSF]** Verified Scientific Finding | Kết quả của chính dự án, protocol khoá trước, có kiểm định thống kê; ưu tiên có lặp lại (seed/mô hình) | tier thắng GPTQ ở 2–3 bit (V11 C2: 17/18 ô, p = 1,5e-4) |
| **[LIT]** Literature-supported Finding | Có trong tài liệu đã công bố, đã kiểm ID/tiêu đề | KIVI: K per-channel, V per-token |
| **[PRE]** Preliminary Evidence | Dữ liệu thật nhưng nhỏ, thăm dò, 1 seed, chưa khoá protocol, hoặc chỉ CPU/mô hình nhỏ | D-KFAC trên Qwen3-0.6B |
| **[MATH]** Mathematical Derivation | Suy ra từ giả định nêu rõ; đúng trong phạm vi giả định | ΔL ≈ ½ Σ_r f_r E_r khi G chéo |
| **[HYP]** Scientific Hypothesis | Có thể kiểm chứng, chưa kiểm | Luật độ dài N*(b) |
| **[PM]** Proposed Method | Phương pháp đề xuất, chưa chạy | KRONOS-Tier 2-D theo module |
| **[SPEC]** Speculative Research Idea | Ý tưởng sớm, rủi ro cao | Dither làm tăng trần test-time scaling |
| **[DIS]** Disconfirmed Hypothesis | Đã bị bác bỏ bởi dữ liệu | FORQ (V10), sigma-delta KV trên K |

Quy ước nguồn: **[H]** handoff V9.0; **[LG]** nhánh loving-galileo; **[WV]** nhánh wonderful-volta; **[GPU]** nhánh gpu-tier-quant (V10–V14); **[S10]** phiên này (10/12/2026). Mã arXiv có ghi **[V]** đã được agent tra cứu đối chiếu tiêu đề và ngày qua arXiv API. **[S]** là chỉ thấy qua snippet và cần xác minh. Không có mã nào được bịa ra. Mã nào không thể xác minh được ghi rõ là *cần xác minh*.

## 0.4 Cách đọc tài liệu

- **Chủ dự án:** đọc Phần 0, §I.3–I.6, Phần VII, §VIII.1–VIII.3.
- **Agent thực thi:** đọc Phần IX trước, rồi Phần VI. Phần V là tham chiếu toán và giả mã.
- **Reviewer nội bộ:** đọc Phần II, III, §VIII.5–VIII.6.

Mỗi thay đổi phạm vi so với kế hoạch cũ được ghi trong Phụ lục D (scope change log, §9 của prompt) kèm lý do.
