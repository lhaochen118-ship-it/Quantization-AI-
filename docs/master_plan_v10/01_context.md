# Phần I. Bối cảnh nghiên cứu

## I.1 Bản đồ repository và các nguồn

| Nguồn | Vị trí | Nội dung chính | Trạng thái |
|---|---|---|---|
| [H] Handoff V9.0 (Phase 1–5) | `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/` | 127 paper (P001–P127), 30 review, 20 gap G03-01..20, 34 ý tưởng I04, 7 phương pháp M04-01..07, pilot SEA-PTQ / PGRE / CNRG, 283 giả thuyết vòng 1–6, nhật ký quyết định D001–D020 | Gate V8.6: Bước 1–4 CONDITIONAL, Bước 5 BLOCKED (cho LLM) |
| [LG] loving-galileo | `docs/RESEARCH_PLAN.md(.pdf)` | FORQ: KL chain rule, Fisher-trace 1−‖p‖², weighted Hessian; H1–H5; lịch 23 tuần | Giả thuyết; đã test trên GPU ở V10 → null |
| [WV] wonderful-volta | `docs/00–07`, `state/` | 10 quan sát chiến lược, GAP-01..12, Tiered Waterfilling (H-A1..A8), Trajectory Anatomy (H-B1..B7), ngân hàng 24 ý tưởng, protocol thực nghiệm T0–T6 | Kế hoạch; một phần đã chạy ở nhánh GPU |
| Tích hợp V9.1 | `integration/INTEGRATED_MASTER_PLAN.md`, `FILE_INVENTORY.csv`, `idea_crosswalk.csv` | Crosswalk X-FORQ, X-A, X-B, X-C, X-01, X-FDRS, X-I4, X-I2; SA-01/02/03 | Viết **trước khi** đưa kết quả GPU vào → đã cũ |
| [GPU] gpu-tier-quant | `experiments/qlab/`, `experiments/qlab_docs/`, `positive_findings/`, `negative_findings/`, `CLAUDE.md` | Code qlab (GPTQ, AWQ, SliM, tier, tier_slim, KV, FORQ, CNRG, offload 70B, kernel Triton), protocol V11–V14, kết quả khoảng 280 job, 39 phát hiện dương, 34 phát hiện âm | **Nguồn thẩm quyền về thực nghiệm** |
| hmm_experience | `hmm_experience/` | Quy tắc vận hành Kaggle (tier GPU, guard, phân loại lỗi, hàng đợi động, giới hạn 12 giờ), quy tắc phương pháp (GO rule theo ΔNLL, kiểm tra "quá tốt", mức bằng chứng) | Áp dụng nguyên văn |

Quy tắc dự án phải tuân thủ (trích nguyên văn `CLAUDE.md` của nhánh GPU):

- "Token Kaggle không bao giờ ghi vào file, repo hay memory. Repo đang **public**."
- "Hỏi chủ dự án trước khi đổi hướng nghiên cứu, mở PR hoặc xoá dữ liệu."

Ngoài ra: không ghi đè dữ liệu lịch sử, mỗi thay đổi tạo phiên bản mới và nối thêm vào decision log, và không sang Bước 6 nếu chưa có phê duyệt (quy tắc handoff V8.6).

**Hệ quả với kế hoạch này.** Việc chọn hướng chính trong Phần VII là **đề xuất**, chưa phải quyết định. Chủ dự án phải xác nhận trước khi agent đổi hướng. Mục D-004 trong decision log được ghi ở trạng thái "Chờ người dùng".

## I.2 Kiểm kê bằng chứng: điều gì thực sự đã được chứng minh

### I.2.1 Kết quả GPU đã xác minh (dòng tier)

| # | Khẳng định | Số chính | Nhãn | Nguồn |
|---|---|---|---|---|
| 1 | tier_row_fisher_234 thắng best-GPTQ {act, noact} cùng byte ở 2–3 bit | V11 C2: 17/18 ô âm, trung vị ΔNLL −0,1055, sign test p = 1,45e-4 | [VSF] | [GPU] V11 |
| 2 | Llama-3-8B, 3 seed gộp | W2g64 185,0 → 73,7 PPL (ΔNLL −0,910); W3g128 9,04 → 7,85 (−0,136) | [VSF] | [GPU] V14 H-SEED8B |
| 3 | Lên được 70B | Llama-3-70B W3g128 5,276 → 4,560 (−0,146); zero-shot +2,70 điểm [+2,13; +3,28], thắng 6/6 tác vụ | [VSF], nhưng **1 seed** | [GPU] V14 H-70B |
| 4 | Chuyển thành độ chính xác zero-shot | V12 HZ: 7/8 ô thắng, +1,0 đến +3,9 điểm | [VSF] | [GPU] V12 |
| 5 | Trực giao với rotation và AWQ-RTN | 5/5 và 5/5; AWQ-GPTQ 5/6 (13B W4 thua +0,003) | [VSF] (có ngoại lệ) | [GPU] V13 |
| 6 | 2-D tier_slim thắng SliM-LLM | 4/4 ô, 3 seed; Llama-3-8B W2g64 50,53 → 20,25 | [VSF]; cùng byte có cảnh báo N9 | [GPU] V14 H-2D |
| 7 | Bộ phân bổ tối ưu đối với proxy của nó | Cách cận đối ngẫu ≤ 1,9e-6 trên 146 job | [MATH] + [VSF] | [GPU] T2 |
| 8 | Proxy dự đoán được ΔL | T1 ρ = 0,905; T3 proxy rời rạc ρ = 0,598 (p = 5e-5) | [PRE] (T1: thăm dò; T3: kiểm ngoài mẫu đã đăng ký nhưng chưa chạy trên job V14) | [GPU] |
| 9 | Phân tán của f không đổi dưới rotation | sd log f: 4,365 → 4,366 | [VSF]; đúng theo định nghĩa (tái tham số chính xác) | [GPU] T4 |
| 10 | Kernel ngang uniform ở M = 1 sau tối ưu | RTX 1,013 / 1,005; L4 1,043 / 1,000 | [PRE]: **sau khi khoá**; lần đăng ký trước trượt | [GPU] V14 N10 |
| 11 | Calibration cùng miền quan trọng cho lập luận | GSM8K Qwen3-1.7B W3: C4 0,265 (54% câu trả lời bị cắt) → GSM8K-calib khoảng 0,72 (bf16 0,821) | [VSF] cho hiệu ứng miền | [GPU] V10 FORQ |
| 12 | K nhạy hơn V; sai số K tăng theo vị trí | 2 bit: V +0,01–0,02; K +0,10 (per-channel) đến +0,56 (per-token); per-token 2 bit 0,34 → 1,22 nats từ [0,512) đến [4k,8k) | [VSF] / [PRE] | [GPU] V10 KV |
| 13 | CNRG: tương tác giữa các block gần cộng tính | R² 0,87–0,89; 0,99 khi thêm cặp; block cuối gấp 4× | [PRE] (1 mô hình, RTN) | [GPU] V10 |

### I.2.2 Kết quả âm, null và giới hạn (phải mang vào bài)

| # | Điều | Nhãn |
|---|---|---|
| N1 | Không có lợi ở 4 bit (hoà; 13B AWQ-GPTQ W4 thua +0,003) | [VSF] (giới hạn) |
| N2 | W2g128 là chế độ sụp; {2,3,4} không khả thi về ngân sách | [VSF] |
| N3 | SmolLM2 W2g64 thua +0,51; nguyên nhân là bất đối xứng act-order | [VSF] + chẩn đoán |
| N4 | `tier_row_mse` (trọng số MSE) sụp; `tier_layer_fisher` kém phân bổ theo hàng | [VSF] |
| N5 | H-SPEED đăng ký trước trượt ở W2g64 (1,216 / 1,241); ở M ≥ 8 tier chậm hơn 6–18% | [VSF] (âm) |
| N6 | T1 cross-row 0,32 > 0,2: giả định các hàng độc lập chỉ đúng về thứ hạng | [DIS] (phần độ lớn) |
| N7 | log(AM/GM) dạng đóng không dự đoán mức lợi (ρ = 0,065) | [DIS] |
| N8 | FORQ null (mọi p ≥ 0,14) | [DIS] |
| N9 | Sigma-delta KV: K sụp (PPL khoảng 10⁴), cơ chế là đuôi dương của sai số score; V không thắng | [DIS] |
| N10 | H-A4 đảo chiều (tier 0 vô ích); H-A5 lẫn lộn | [DIS] / [PRE] |
| N11 | Thiếu control: random-tier, shuffled-Fisher, module-heuristic, oracle | Lỗ hổng |
| N12 | 70B mới có 1 seed; Fisher lệch sau AWQ (trung vị L1 tương đối 0,50, lớn nhất 11,2); GPTQ trên nền rotation ở 70B kém bất thường (7,25 so với 5,28) | Chưa giải thích |
| N13 | PPL ≠ lập luận (TQ-X6); chưa có đánh giá sinh dài cho tier | Lỗ hổng |
| N14 | Cặp AWQ-RTN 70B: thắng trên WikiText2 (−0,035) nhưng **thua trên C4** (8,656 → 8,739) | [VSF] (mâu thuẫn giữa hai bộ đánh giá) |
| N15 | 2-D ở W2g64 chưa cùng byte (2,32–2,34 so với 2,29 bpw) | Cảnh báo |

### I.2.3 Kết quả chỉ trên CPU, đồ chơi hoặc tổng hợp (từ [H])

- Kết quả của pilot SEA-PTQ, PGRE và CNRG trong handoff Phase 1–5 đều là **CPU/toy** với tín hiệu lẫn lộn hoặc âm.
- Chúng **không** được dùng làm bằng chứng cho LLM, chỉ làm động lực [PRE] ở mức yếu.
- Danh sách "không được claim" của handoff (§Steps 3–5) vẫn giữ hiệu lực.

### I.2.4 Chẩn đoán CPU mới của phiên này [S10]

Chi tiết ở Phụ lục E. Các con số dưới đây đều là [PRE]: một mô hình 0,6B, 8 × 512 token WikiText-2 train, chỉ CPU.

| Chẩn đoán | Câu hỏi | Kết quả chính |
|---|---|---|
| D-KFAC | s_rc = Σ_t g_tr² x_tc² có tách được thành hàng × cột không? | R² log-cộng tính trung vị **0,965** (min 0,840). Dạng K-FAC plug-in f_r·a_c/T: trung vị 0,904 nhưng **k_proj 0,525, v_proj 0,215**. Tỉ số thiệt hại (sep/exact): k 3,9×, v 7,0×; các module khác khoảng 1,0 |
| D-KFAC theo module | Phương sai log theo hàng / theo cột | q: 2,13 / 0,74; k: 0,78 / 0,83; v: 0,64 / 0,84; **o: 0,05 / 1,07**; gate: 0,99 / 1,10; up: 0,97 / 1,11; **down: 0,05 / 0,95** |
| D-KTOK | Vì sao K-FAC plug-in sai ở k/v? | **Năng lượng gradient đầu ra của k_proj và v_proj: 89% và 90% nằm ở token 0** (attention sink). Năng lượng input của token 0 thấp hơn trung bình khoảng 3,9×. Ở các module khác, tỷ lệ của token 0 ≤ 0,2% |
| D-KTAIL | Lượng tử K (2/3 bit, V giữ FP16): ΔNLL, đuôi score, TV attention theo vị trí | ΔNLL K2: per-token +8,39 (sụp), per-channel +0,459, clip 0,9 +0,401, **query-metric +0,292**. K3: +7,72 / +0,052 / +0,075 / **+0,036**. Max sai số score dương mà mỗi query thấy tăng khoảng 1,5× từ vị trí [0,128) đến [1024,2048), gần √(2 ln N) (dự đoán 1,33×) |

## I.3 Hiệu chỉnh quan trọng: `main` đã cũ

- `integration/INTEGRATED_MASTER_PLAN.md` (V9.1, 07/12/2026) và `state/STATUS.md` mô tả dự án ở trạng thái "0 GPU-giờ, chưa có main/backup".
- Nhánh GPU (HEAD `d5c1cee`) có V10–V14, chạy 07–10/12/2026. Chỉ riêng V14 đã dùng khoảng 32 GPU-giờ cho các job kết quả, cộng khoảng 9,7 giờ cho phần phụ.
- Theo nhánh GPU, Bước 6–10 của hướng A (tier) đã đi qua bằng các protocol khoá trước; Bước 11–12 chưa bắt đầu.

**Đề xuất [S10]** (chờ chủ dự án duyệt, ghi D-004):

1. Ghép các tài liệu kết quả của nhánh GPU vào `main` dưới dạng tài liệu tham chiếu, chỉ đọc, không ghi đè.
2. Cập nhật `state/STATUS.md` bằng một phiên bản mới.
3. Giữ nguyên lịch sử gate V8.6 như một bản ghi lịch sử.

Tài liệu này không tự thực hiện việc ghép. Theo quy tắc "hỏi trước khi đổi hướng hoặc xoá dữ liệu", nó chỉ thêm file mới.

## I.4 Đánh giá phê bình những gì kế thừa

| Thành phần | Giữ, sửa hay thay | Lý do |
|---|---|---|
| tier_row_fisher_234 | **Giữ, nâng cấp** | Bằng chứng [VSF] mạnh. Cần control, lý thuyết đúng (Kronecker, không chỉ chéo theo hàng) và khung "chế độ" để giải thích vì sao 4 bit không lợi |
| Lý thuyết waterfilling liên tục (log AM/GM) | **Thay** | [DIS] (T3 ρ = 0,065). Thay bằng lý thuyết phân bổ **rời rạc có kẹp** và **luật hoà vốn** (§V.1.4) |
| Phân bổ chỉ theo hàng | **Sửa** | D-KFAC: với o_proj và down_proj, phương sai nằm gần như hoàn toàn theo **cột**, nên phân bổ theo hàng hầu như không có gì để khai thác. Đây có thể là lý do 2-D vượt SliM |
| Fisher của k/v | **Sửa** | Bị chi phối bởi token sink (89–90%). Phân bổ cho k/v thực chất đang đo độ nhạy của token sink. Nếu bảo vệ KV của sink riêng (như IntactKV), có thể giải phóng bit (A-07) |
| FORQ | **Hạ cấp xuống "arm calibration"** | [DIS] trên GPU. Bị QWER, 2601.11663, RSQ, GuidedQuant phủ. Bài học "calibration cùng miền" vẫn giữ |
| Sigma-delta KV | **Thay** bằng câu hỏi "đuôi score" | [DIS] trên K. Phát hiện cơ chế (đuôi dương 4–13×) là đóng góp có giá trị cho bài KV/luật độ dài |
| Trajectory Anatomy (H-B1..B7) | **Giữ, tái cấu trúc** thành lý thuyết margin-crossing | Có [PRE] (73–94% fork đầu tiên nằm ở top-20% entropy). Cần phân biệt với 2608.06564 (margin shrinkage) và 2604.19884 (gate flip) |
| CNRG đứng riêng | **Bỏ làm bài riêng**, giữ làm công cụ | R² 0,87–0,89, có tương tác cặp: tốt cho chẩn đoán, không đủ làm bài |
| SA-03 Causal STaMP | **Hoãn** | Chưa chạy. STaMP (2510.26771) đã chiếm phần lớn không gian biến đổi theo trục token |
| On-policy calibration tổng quát | **Bỏ** | GAP-12 đã cảnh báo; 2026 có OnPTQ, QWER, OPD, OnQ, RECAP, SelfQuant |
| Quy tắc vận hành Kaggle và thống kê | **Giữ nguyên văn** | Đã được kiểm chứng qua khoảng 280 job |

## I.5 Tài nguyên và ràng buộc

- **GPU:** Kaggle, nhiều tài khoản. Theo [H], người dùng báo khoảng 30 tài khoản × 30 GPU-giờ/tuần, **chưa xác minh**.
  - Theo [GPU] §11, quota thực tế tại 10/12 còn: 2 tài khoản bận dự án khác (khoảng 26 giờ mỗi tài khoản), một số tài khoản 2,9–3,8 giờ, 5 tài khoản 0,25–0,9 giờ, phần còn lại 0. Quota làm mới hàng tuần.
  - GPU: RTX PRO 6000 (96 GB, Blackwell), L4 (24 GB), T4 ×2. Phiên 12 giờ.
- **Chi phí đã biết:** 70B mỗi job 1–4 giờ (offload, 188 GB RAM). 8B mỗi job dưới 1 giờ. Pass D-R + Fisher tốn khoảng 1–2× thời gian GPTQ.
- **Ngân sách đề xuất cho kế hoạch này:** trần khoảng **460 GPU-giờ** cho 23 thí nghiệm. Chi tiêu kỳ vọng khoảng **420 GPU-giờ** trong 14 tuần, vì các thí nghiệm P3 chỉ chạy khi điều kiện đạt (§VI.2), tức khoảng 30 GPU-giờ/tuần. Đây là mức an toàn so với quota đã quan sát. Nếu quota thực tế lớn hơn, tăng số seed trước, không mở thêm hướng mới.
- **Thời hạn:** NeurIPS 2027. Deadline dự kiến giữa tháng 5/2027, **cần xác minh** khi CFP được công bố. Từ hôm nay còn khoảng 22 tuần.

## I.6 Quyết định kế thừa

1. **Kế thừa trọn vẹn:** code qlab, quy trình khoá protocol (PROTOCOL_V1x), thống kê (paired bootstrap theo cửa sổ, Holm, sign test, DerSimonian–Laird, ≥ 3 seed), sổ byte thật, Fisher tất định, quy tắc vận hành Kaggle.
2. **Kế thừa có phê bình:** lý thuyết waterfilling (thay dạng liên tục bằng dạng rời rạc), Trajectory Anatomy (đổi khung thành margin), hướng KV (đổi từ "noise shaping" sang "đuôi score / luật độ dài").
3. **Thay thế:** FORQ làm hướng chính, sigma-delta KV, on-policy calibration tổng quát.
4. **Mới:** lý thuyết Kronecker theo module và hiệu ứng sink (D-KFAC/D-KTOK), luật hoà vốn bit, lý thuyết margin-crossing hợp nhất, câu hỏi về độ bền của RL-delta và trần TTS.
