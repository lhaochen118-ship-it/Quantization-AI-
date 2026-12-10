# Kết quả dương — Dòng qlab V10–V14: PTQ LLM phân bổ bit theo tier (GPU)

> Định dạng: [`README.md`](README.md). Tổng: 39 mục.

> **Kết luận lớn nhất:** phân bổ bit theo hàng bằng Fisher đầu ra (`tier_row_fisher_234`) thắng GPTQ ở **cùng số byte thực** trong dải 2–3 bit trên 7 họ mô hình (Qwen3, Qwen2.5, Phi-3.5, Llama-3.2-3B, Llama-3-8B, Llama-2-13B, Llama-3-70B); V11 C2: 17/18 ô âm, p = 1,5e-4.
> Lợi thế lên tới 70B (W3g128 5,276 → 4,560, ΔNLL −0,146; zero-shot +2,70 điểm, 6/6 tác vụ) và chuyển thành độ chính xác tác vụ (V12 HZ 7/8 ô).
> tier thắng baseline trên mọi nền (rotation 5/5, AWQ-RTN 5/5, 70B 4/4); phân bổ 2-D `tier_slim` vượt SliM-LLM 4/4 ô (Llama-3-8B W2g64 50,5 → 20,3).
> Bộ phân bổ tối ưu chứng minh được cho proxy (cách cận đối ngẫu ≤ 1,9e-6); proxy rời rạc dự đoán đúng thứ hạng mức lợi (ρ = 0,60) — nhưng T2–T4 vẫn là thăm dò.
> Giới hạn quan trọng (xem file negative): không lợi ở 4 bit, 70B chỉ 1 seed, thiếu control random-tier/shuffled-Fisher/theo module.

### TQ-P1 — tier thắng GPTQ ở cùng byte trong dải 2–3 bit, trên nhiều họ mô hình
- **Bằng chứng:** Qwen3, Qwen2.5, Phi-3.5, Llama-3.2-3B, Llama-3-8B, Llama-2-13B, Llama-3-70B; calibration C4 128 × 2048, đánh giá WikiText2-test, bootstrap ghép cặp 10k + Holm. Llama-3-8B W3g128 −0,136 (3 seed), W2g64 −0,91 (3 seed); 70B W3g128 PPL 5,28 → 4,56 (thu hẹp ~30% khoảng cách tới bf16 2,86, 1 seed). Sổ byte tính scale, zero, `g_idx`, 16 bit/hàng hoán vị + 4 bit/hàng tier id; sai lệch bpw − ngân sách tối đa −0,00008.
- **Độ tin cậy:** cao cho 3B–8B (protocol khóa, 3 seed); trung bình cho 13B/70B (1 seed).
- **Hàm ý:** claim chính của bài; luôn kèm C4 và các control còn thiếu (random-tier, shuffled-Fisher, theo module).
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §3 mục 1, §2

### TQ-P2 — Lợi thế không giảm khi lên 70B; ở W3 còn lớn hơn ở 13B
- **Bằng chứng:** ΔNLL W3g128: −0,020 (Llama-2-13B), −0,136 (Llama-3-8B, 3 seed), −0,146 (Llama-3-70B). Không đơn điệu theo kích thước, phụ thuộc họ (Llama-3 khó lượng tử hơn Llama-2).
- **Độ tin cậy:** trung bình (13B/70B 1 seed; không claim quy luật theo kích thước).
- **Hàm ý:** đủ để nói "lên được 70B", không đủ để nói "tăng theo kích thước".
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §3 mục 2, §6 mục 7

### V10-WQ — Pilot V10: tier thắng best-GPTQ ở 2–3 bit trên Qwen3-1.7B (7/7) và Qwen3-4B (5 thắng, 2 hòa)
- **Bằng chứng:** ΔNLL WikiText2 (Qwen3-1.7B / Qwen3-4B): W2g64 −0,37 / −0,23; W2g32 −0,54 / −0,35; W3g128 −0,081 / −0,025; W3g64 −0,052 / −0,021; W3g32 −0,049 / −0,024; W4g128 −0,012 / ≈0. Biến thể tier chọn trên C4, best-GPTQ chọn trên WikiText2 trong {act on/off, fp16/fp32, damping} (có lợi cho baseline). V11 lặp lại 3 seed: cùng dấu ở mọi ô (vd Qwen3-1.7B W2g64 pooled −0,376 [−0,399; −0,354]; Qwen3-4B W2g64 −0,352).
- **Độ tin cậy:** trung bình–cao (V10 là dev, 1 seed, biến thể `_234` post-hoc; độ bền seed được xác nhận ở V11).
- **Hàm ý:** giá trị chính nằm ở 2–3 bpw; mức thắng giảm khi tăng bit.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §A; `RESULTS_V11.md` (Seed robustness)

### V10-CNRG — (phần dương) Tổn hại lượng tử giữa các block phần lớn cộng tính; block cuối chi phối
- **Bằng chứng:** Qwen3-0.6B-Base, RTN W3, 447 tập con block: mô hình cộng tính R² = 0,87–0,89; thêm tương tác cặp R² = 0,99. Block cuối (27) ΔL 0,19, gấp ~4× block thứ hai. Chuyển giao C4 → WikiText2: Spearman 0,66 (ΔL đơn), 0,52 (tương tác cặp).
- **Độ tin cậy:** thấp–trung bình (1 mô hình nhỏ, RTN, dev).
- **Hàm ý:** phân bổ theo lớp nên xử lý riêng block đầu/cuối hoặc dùng mô hình cặp.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §D; `HANDOFF.md` §2, §14.1
- Xem thêm: V10-CNRG (phần âm)

### V10-FORQ — (phần dương) Calibration cùng miền tăng mạnh độ chính xác GSM8K
- **Bằng chứng:** Qwen3-1.7B W3g128, GSM8K: calibration C4 acc 0,265 (54% câu trả lời bị cắt cụt, trung bình 709 token so với 301 ở bf16) → ~0,72 khi calibration GSM8K (FORQ 0,721; onpolicy 0,723; random 0,716; margin 0,716; bf16 0,821). Qwen3-1.7B W4: 0,769 → 0,80–0,82; Qwen3-4B W3: 0,792 → 0,886–0,899. McNemar cùng miền vs C4: p < 0,001 (2/3), p = 0,003. Lật đáp án so với bf16: C4 746 hại / 13 lợi; cùng miền ~190–200 hại / 53–70 lợi.
- **Độ tin cậy:** cao về hướng hiệu ứng (n = 1319, McNemar), 1 seed calibration.
- **Hàm ý:** miền dữ liệu calibration chi phối f_r, E_r hơn mọi cách chọn mẫu; nên thêm đánh giá sinh dài cho tier.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §B; `RESULTS_V10.md` §B; `HANDOFF.md` §3 mục 11, §15.5a
- Xem thêm: V10-FORQ (phần âm)

### TQ-X1 — Điểm rẽ nhánh đầu tiên sau lượng tử rơi vào token entropy cao
- **Bằng chứng:** Qwen3-1.7B/4B trên GSM8K (V10 X-B): 73–94% điểm rẽ nhánh đầu tiên so với bf16 nằm trong 20% token có entropy cao nhất (vd `gptq_w3g128_c4` 0,732; `forq_fisher` 0,920).
- **Độ tin cậy:** thấp–trung bình (thăm dò, 1 seed, mô tả).
- **Hàm ý:** bằng chứng ban đầu cho hướng B (giải phẫu quỹ đạo) và ý tưởng phân bổ bit theo entropy token (III-12).
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §15.5a; `RESULTS_V10.md` §B

### V10-KV — (phần dương) Key nhạy hơn value nhiều; K per-channel (kiểu KIVI) tốt nhất; sai số K tăng theo vị trí
- **Bằng chứng:** Qwen3-1.7B 2 bit, mô phỏng causal chính xác, residual FP 128 token: chỉ lượng tử V ΔNLL +0,01–0,02; lượng tử K +0,10 (per-channel) đến +0,56 (per-token). DCT theo khối và top-k kém per-channel. ctx 8k: K per-token 2 bit sai số 0,34 → 1,22 nats giữa [0, 512) và [4k, 8k); K per-channel 0,10 → 0,17; V gần như phẳng.
- **Độ tin cậy:** trung bình (1–2 mô hình nhỏ, dev).
- **Hàm ý:** ngân sách bit cho K nên tăng theo độ dài ngữ cảnh (ý tưởng I-2), phân bổ theo head bằng Fisher.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §C; `HANDOFF.md` §3 mục 12
- Xem thêm: V10-KV (phần âm)

### V11-C2 — HOLDS: trung vị ΔNLL gộp < 0 trên 18 ô xác nhận
- **Bằng chứng:** Llama-3.2-3B, Qwen2.5-3B, Phi-3.5-mini × 6 ô, 3 seed, DerSimonian–Laird: trung vị −0,1055, 17/18 ô âm, sign test p = 1,45e-4.
- **Độ tin cậy:** cao (protocol khóa, mô hình chưa từng nhìn, 3 seed; tái phân tích có tương quan giữ nguyên kết luận).
- **Hàm ý:** bằng chứng tổng hợp chính cho tính tổng quát.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md`; `HANDOFF.md` §2

### V11-C1 — (phần dương) Qwen2.5-3B và Phi-3.5 đạt C1: 5/6 ô thắng có ý nghĩa, 0 thua
- **Bằng chứng:** pooled 3 seed: Qwen2.5-3B W2g32 −0,62; W2g64 −0,42; W3g128 −0,082; W3g64 −0,047; W3g32 −0,054. Phi-3.5 W2g64 −1,66; W2g32 −1,12; W3 −0,05 đến −0,06. W4 hòa ở cả hai.
- **Độ tin cậy:** cao.
- **Hàm ý:** tier đứng vững trên họ mô hình mới ở W2/W3.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md` (Confirmation, C1)
- Xem thêm: V11-C1 (phần âm)

### V11-C4 — Metric phụ C4 cùng dấu với WikiText2 ở mọi ô W2/W3 của V11
- **Bằng chứng:** pooled ΔNLL C4, vd Llama-3.2-3B W2g32 −0,56; Qwen2.5-3B W2g64 −0,30; Phi-3.5 W2g64 −1,51; mọi W4 ≈ 0.
- **Độ tin cậy:** trung bình–cao (metric phụ, không dùng làm claim theo protocol).
- **Hàm ý:** lợi thế không đặc thù cho WikiText2 ở chế độ không sụp.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md` (Secondary metric); `HANDOFF.md` §14.2

### V11-AUDIT — Không có bug làm đổi số; tái phân tích có tương quan giữ nguyên C1/C2; bất đối xứng sổ byte không đáng kể
- **Bằng chứng:** kiểm tra GPTQ port, RTN, sổ byte, bộ phân bổ, Fisher, eval, provenance mọi job V11. Seed dùng chung cửa sổ đánh giá (tương quan −0,3…0,9); tái phân tích có tương quan: thắng có ý nghĩa Llama 2/6, Qwen2.5 5/6, Phi-3.5 5/6, 0 thua. `g_idx` tính cho baseline no-act cho tier thêm ~0,004–0,01 bpw (~0,3% ngân sách W3), hiệu ứng ước tính ≲ 0,002 nats.
- **Độ tin cậy:** cao (audit code + tính lại).
- **Hàm ý:** công khai bất đối xứng `g_idx` và tương quan seed trong bài.
- **Nguồn:** `experiments/analysis/V11_AUDIT.md`
- Xem thêm: V11-AUDIT (phần âm)

### V12-HZ — HOLDS: lợi thế PPL chuyển thành độ chính xác zero-shot (7/8 ô)
- **Bằng chứng:** trung bình 6 tác vụ, tier − best GPTQ: Llama-3.2-3B W2g64 +2,07, W3g128 +2,03; Qwen2.5-3B +3,80 / +1,82; Phi-3.5 W2g64 +2,84 (W3g128 −0,10 n.s.); Llama-3-8B +3,93 / +1,00. 7 thắng có ý nghĩa, 0 thua. Lợi lớn nhất ở LAMBADA W2 (Llama-3-8B 8,1 → 20,6; Qwen 8,3 → 16,0), tiếp theo HellaSwag.
- **Độ tin cậy:** cao (protocol khóa; bộ chấm trùng lm-eval từng mẫu), 1 seed.
- **Hàm ý:** claim tác vụ được, nhưng chưa có đánh giá sinh dài.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V12.md` (HZ); `HANDOFF.md` §14.3
- Xem thêm: V12-HZ (phần âm)

### V12-H8 — (phần dương) Llama-3-8B: tier thắng lớn ở W2g64 và W3g128
- **Bằng chứng:** seed 0: W2g64 123,9 → 75,2 (−0,50 [−0,67; −0,34]); W3g128 10,42 → 7,85 (−0,283); bf16 6,138. C4 cùng chiều (79,7 → 49,9; 13,6 → 12,2).
- **Độ tin cậy:** trung bình (1 seed; seed 0 là seed may mắn, pooled 3 seed ở V14 W3g128 chỉ −0,136).
- **Hàm ý:** dùng số pooled H-SEED8B làm số chính.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V12.md` (H8)
- Xem thêm: V12-H8 (phần âm), H-SEED8B

### H-ORTH-ROT — HOLDS: tier cộng thêm được trên nền rotation (5/5)
- **Bằng chứng:** Qwen2.5-3B W2g64 36,2 → 28,2 (−0,248, 3 seed), W3g128 −0,049 (3 seed); Llama-3-8B W2g64 96,8 → 39,9 (−0,885), W3g128 −0,038; Llama-2-13B W3g128 −0,023. Cùng bpw.
- **Độ tin cậy:** cao cho Qwen (3 seed), trung bình cho Llama (1 seed).
- **Hàm ý:** tier là bổ sung, không thay thế, cho rotation (QuaRot/QuIP-like).
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-ORTH-ROT)

### H-ORTH-RTN — HOLDS: tier_rtnq thắng AWQ-RTN (5/5; 13B W4 hòa)
- **Bằng chứng:** Qwen2.5-3B W2g64 143,6 → 35,0 (−1,41, 3 seed), W3g128 −0,072; Llama-3-8B W2g64 AWQ-RTN sụp 1,4e6 → 31,2 (ΔNLL −10,7), W3g128 −0,038; Llama-2-13B W3g128 −0,0095; W4g128 +0,0000 (p = 0,42).
- **Độ tin cậy:** cao (Qwen 3 seed) / trung bình (Llama 1 seed).
- **Hàm ý:** tier_rtnq cứu được AWQ-RTN ở 2 bit.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-ORTH-RTN); `HANDOFF.md` §14.4

### H-ORTH-AWQ — (phần dương) tier trên nền AWQ-GPTQ thắng 5/6 ô
- **Bằng chứng:** Qwen2.5-3B W2g64 42,1 → 24,5 (−0,542, 3 seed), W3g128 −0,062; Llama-3-8B W2g64 35,9 → 20,7 (−0,549), W3g128 −0,029; Llama-2-13B W3g128 −0,009.
- **Độ tin cậy:** trung bình–cao.
- **Hàm ý:** lợi ích còn trên AWQ ở 2–3 bit; ô 4 bit thua (xem phần âm).
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-ORTH-AWQ)
- Xem thêm: H-ORTH-AWQ (phần âm)

### T4 — Độ phân tán Fisher đầu ra mà tier khai thác còn nguyên sau rotation và tăng sau AWQ
- **Bằng chứng:** sd log f: rotation không đổi (Qwen2.5-3B 4,365 → 4,366; Llama-2-13B 2,263 → 2,263; Llama-3-8B 2,553 → 2,548); AWQ tăng (Qwen 4,37 → 4,7–4,9; L3-8B 2,55 → 2,7–2,9, do hàng v/up bị scale s²). sd log c tăng dưới rotation (vd Qwen 1,33 → 1,68). sd log f nói chung 2,3–4,4.
- **Độ tin cậy:** trung bình (thăm dò trên 146 job cũ; kiểm tra ngoài mẫu trên job V14 chưa chạy).
- **Hàm ý:** giải thích cơ chế vì sao tier trực giao với rotation/AWQ.
- **Nguồn:** `experiments/analysis/THEORY_V14_EXPLORATORY.md` §T4; `HANDOFF.md` §6 mục 1, 4

### H-13B — HOLDS: Llama-2-13B tier thắng best GPTQ (2/2)
- **Bằng chứng:** W2g64 11,30 → 9,54 (−0,169, ref GPTQ no-act); W3g128 5,43 → 5,32 (−0,020). 1 seed.
- **Độ tin cậy:** trung bình (1 seed, nhưng CI hẹp, p rất nhỏ).
- **Hàm ý:** tier giữ được ở họ Llama-2 lớn hơn, mức lợi W3 nhỏ.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-13B); `HANDOFF.md` §12.5

### H-DET — HOLDS: Fisher tất định trùng từng bit
- **Bằng chứng:** 34/34 job probe trùng từng bit (max rel diff 0); cặp DET tier PPL 505,968 = 505,968. Fisher tích lũy fp32 (`fisher_det`).
- **Độ tin cậy:** cao.
- **Hàm ý:** loại bỏ nguồn phương sai chính ở Llama (A35); bắt buộc dùng từ V13.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-DET); `HANDOFF.md` §1.1

### VAL — Tái lập được số công bố của Llama-3-8B (V13) và Llama-3-70B (VAL-70B, V14); bộ chấm zero-shot trùng lm-eval
- **Bằng chứng:** V13 (calibration WikiText2, g128; công bố → của mình): SliM W3 7,70 → 7,52; SliM W2 39,7 → 29,4; GPTQ W3 8,20 → 7,88; AWQ-RTN W3 8,20 → 8,20. VAL-70B (C4 calib): bf16 2,856 ∈ [2,80; 2,95]; GPTQ W3g128 5,276 ≤ 6,5; AWQ-RTN 4,786 ≤ 6,0 — đạt cả 3. ZS_CHECK: `zeroshot_eval` so với lm-eval 0.4.13 trên SmolLM2-135M, 0/150 sai khác mỗi tác vụ ở 6 tác vụ.
- **Độ tin cậy:** cao.
- **Hàm ý:** baseline đáng tin; số tuyệt đối dùng calibration C4 nên cao hơn bảng công bố (calib WikiText2).
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (VAL); `RESULTS_V14.md` (VAL-70B); `experiments/analysis/ZS_CHECK.md`

### H-70B — HOLDS: Llama-3-70B W3g128, tier thắng 4/4 cặp, 0 thua
- **Bằng chứng:** cùng bpw 3,1513 (3,1484 cặp RTN): GPTQ 5,276 → tier 4,560 (−0,146 [−0,166; −0,128]); nền rotation 7,249 → 4,623 (−0,450); nền AWQ-GPTQ 5,296 → 4,718 (−0,115); nền AWQ-RTN 4,786 → 4,622 (−0,035 [−0,048; −0,020], p Holm 1,4e-6). C4 cùng chiều ở 3/4 cặp (vd 9,202 → 8,268). Phân bổ: 2 bit 12%, 3 bit 76%, 4 bit 12%.
- **Độ tin cậy:** trung bình–cao (protocol khóa, CI hẹp; 1 seed; cặp AWQ-RTN ngược chiều trên C4).
- **Hàm ý:** claim 70B được, kèm cảnh báo cặp AWQ-RTN và 1 seed.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-70B); `HANDOFF.md` §5
- Xem thêm: H-70B (phần âm)

### H-70B-ZS — HOLDS: zero-shot 70B tier hơn GPTQ +2,70 điểm, thắng 6/6 tác vụ
- **Bằng chứng:** Llama-3-70B W3g128, 6 tác vụ: +2,70 [+2,13; +3,28]. ARC-e 0,796 → 0,843 (+4,7), ARC-c 0,554 → 0,601 (+4,7), HellaSwag 0,819 → 0,833, PIQA 0,816 → 0,836, WinoGrande 0,776 → 0,796, LAMBADA 0,766 → 0,779 (bf16 trung bình cao hơn).
- **Độ tin cậy:** trung bình–cao (1 seed; deviation: bộ chấm per-choice V12, ngân sách token 65 536).
- **Hàm ý:** lợi thế 70B chuyển thành độ chính xác tác vụ.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-70B-ZS)

### H-SEED8B — HOLDS: Llama-3-8B, 3 seed gộp
- **Bằng chứng:** W2g64 185,0 → 73,7 (−0,910 [−1,081; −0,738], p 8,7e-25); W3g128 9,04 → 7,85 (−0,136 [−0,190; −0,091], p 9,7e-8). C4 cùng chiều (94,8 → 56,5; 13,2 → 12,1). Bootstrap chung cửa sổ giữa các seed.
- **Độ tin cậy:** cao.
- **Hàm ý:** số chính cho Llama-3-8B (thay seed 0 may mắn của V12).
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-SEED8B)

### H-2D — HOLDS: `tier_slim` (tier × SliM, 2-D) vượt SliM-LLM ở cả 4 ô
- **Bằng chứng:** 3 seed, cùng bpw: Qwen2.5-3B W2g64 27,40 → 18,18 (−0,410); W3g128 10,26 → 9,36 (−0,092, tg64) / 9,42 (−0,086, tg128); Llama-3-8B W2g64 50,53 → 20,25 (−0,910); W3g128 8,69 → 7,76 (−0,113, tg64) / 7,74 (−0,115, tg128). C4 cùng chiều. Ở W3 tg64 ≈ tg128.
- **Độ tin cậy:** cao.
- **Hàm ý:** đảo ngược thất bại H-SLIM của V13; phân bổ 2-D là đóng góp phương pháp mạnh nhất ở 2 bit.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-2D); `HANDOFF.md` §3 mục 5, §14.5

### H-2D-b — (phần dương) `tier_slim` thắng tier đơn 4/4; ở W3g128 thắng dù dùng ít byte hơn
- **Bằng chứng:** W3g128: Qwen2.5-3B 9,462 → 9,363 (−0,0105; 3,1484 so với 3,1580 bpw); Llama-3-8B 7,849 → 7,742 (−0,0137; 3,1483 so với 3,1541). W2g64: −0,729 (Qwen), −1,269 (Llama) nhưng chưa cùng byte.
- **Độ tin cậy:** cao cho W3 (3 seed, ít byte hơn); thấp cho W2g64 (lệch byte).
- **Hàm ý:** trục nhóm cột đóng góp thật; ở W3 phần thắng không do byte.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-2D-b); `HANDOFF.md` §14.5
- Xem thêm: H-2D-b (phần âm)

### H-SPEED — (phần dương, sau khi khóa) Kernel bit trộn ngang uniform ở M = 1
- **Bằng chứng:** sau 2 vòng tối ưu (deviation, áp dụng cả cho uniform): tier/best-uniform thời gian lớp RTX W3g128 1,013, W2g64 1,005; L4 1,043 / 1,000. Trước khóa W3g128 đã đạt (RTX 1,001; L4 1,022). E2E (trước khóa, Llama-3-8B): tier nhanh hơn fp16 1,6–2,5× ở mọi M; ở M = 1 W3 tier/uni 1,00 (RTX), 1,08 (L4). Kernel đúng số học: `test_speed.py` 176 trường hợp, sai số tương đối tối đa 3,9e-4.
- **Độ tin cậy:** trung bình (kết quả đạt là sau khóa; chỉ M = 1, chưa đo lại E2E).
- **Hàm ý:** phụ phí bit trộn ở decode batch 1 gần như bằng 0; cần kernel GEMM tensor core cho M lớn.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-SPEED); `HANDOFF.md` §15.1, §15.5
- Xem thêm: H-SPEED (phần âm)

### T1 — (phần dương) Thứ hạng ΔL đo được khớp với ½ Σ f_r E_r
- **Bằng chứng:** Llama-3-8B seed 1, RTN từng ma trận, 32 cửa sổ: Spearman ρ = 0,905 (ngưỡng ≥ 0,8 đạt).
- **Độ tin cậy:** trung bình–cao (đăng ký trước; một mô hình).
- **Hàm ý:** proxy đúng thứ hạng, dùng được cho phân bổ.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (T1)
- Xem thêm: T1 (phần âm)

### T2 — Bộ phân bổ tối ưu chứng minh được cho mục tiêu proxy của nó
- **Bằng chứng:** 146 job V10–V13: lời giải cách cận đối ngẫu Lagrangian tối đa 1,9e-6, trung vị 4,6e-7 (tương đối); 146/146 khả thi; giá trị mục tiêu tính lại lệch tối đa 9e-16.
- **Độ tin cậy:** cao (chứng minh số học; dữ liệu cũ nhưng là kiểm chứng tối ưu, không phải dự đoán).
- **Hàm ý:** mọi sai lệch còn lại nằm ở proxy, không ở thuật toán tối ưu.
- **Nguồn:** `experiments/analysis/THEORY_V14_EXPLORATORY.md` §T2

### T3 — (phần dương) Proxy rời rạc dự đoán được thứ hạng mức lợi giữa các job
- **Bằng chứng:** tỷ số Σ f E(tier) / Σ f E(uniform), 43 job (chỉ ô có g = nhóm tier): Spearman ρ = 0,598 với ΔNLL đo được, permutation p = 5e-5.
- **Độ tin cậy:** trung bình–thấp (thăm dò trên dữ liệu đã định hình phương pháp; kiểm tra ngoài mẫu trên V14 chưa chạy).
- **Hàm ý:** có thể dùng làm tiêu chí trên CPU để quyết định dùng tier cho một ô/mô hình; lợi ích do phân bổ rời rạc có kẹp {2,3,4}.
- **Nguồn:** `experiments/analysis/THEORY_V14_EXPLORATORY.md` §T3
- Xem thêm: T3 (phần âm)

### H-A2 — (gián tiếp) Proxy phân bổ dự đoán được sai số
- **Bằng chứng:** chưa kiểm tra đúng dạng D_unif/D_wf theo lớp (ρ ≥ 0,7); gián tiếp: T1 ρ = 0,90 theo ma trận; T3 ρ = 0,60 theo job.
- **Độ tin cậy:** thấp (gián tiếp, không đúng giả thuyết gốc).
- **Hàm ý:** cần kiểm tra trực tiếp nếu muốn claim H-A2.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.1

### H-A3 — (phần dương) 2-D thu hẹp ≥ 30% khoảng cách tới FP16 so với GPTQ ở 2 bit
- **Bằng chứng:** tính trên ln PPL: Llama-3-8B W2g64 `tier_slim` 65% (tier đơn 27%); 70B W3 tier 24% (30% nếu tính trên PPL thường).
- **Độ tin cậy:** trung bình.
- **Hàm ý:** ngưỡng 30% của giả thuyết gốc chỉ đạt với phân bổ 2-D.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.1
- Xem thêm: H-A3 (phần âm)

### H-A5 — (phần dương) Ở 70B W3, tier không rotation thắng rotation + tier và rotation + GPTQ
- **Bằng chứng:** 70B W3g128: tier 4,56 < rotation + tier 4,62 < rotation + GPTQ 7,25. Ngược lại ở 8B W2g64 (xem phần âm). Chưa có KLT.
- **Độ tin cậy:** thấp (1 seed, 1 ô, kết quả lẫn lộn).
- **Hàm ý:** không claim H-A5; chỉ ghi nhận.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.1
- Xem thêm: H-A5 (phần âm)

### V11-DEV1 — (thăm dò, phần dương) Trong cùng chế độ act-order, tier thắng gần như mọi ô; `tier_noact` thắng best-GPTQ 6/6 ô SmolLM2
- **Bằng chứng:** V11 deviation 1, seed 0. SmolLM2: tier_noact − best GPTQ W2g32 −0,68, W2g64 −0,43, W3g128 −0,09 (6/6 ô âm, W4g128 −0,0017); tier_act − GPTQ_act −2,68 / −1,32 / −0,67. Qwen2.5-3B tier_noact − best W2g64 −0,30, W3g128 −0,064. Phi-3.5 W2g64 tier_noact −1,01.
- **Độ tin cậy:** thấp (thăm dò, 1 seed, sau khi xem kết quả).
- **Hàm ý:** cho tier chọn act/no-act theo mô hình (theo C4, giống baseline); đăng ký trước + 3 seed trên SmolLM2 và Llama-3.2-3B.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md` (Exploratory deviation 1); `HANDOFF.md` §12.1
- Xem thêm: V11-DEV1 (phần âm)

### V11-TG — (thăm dò, phần dương) Nhóm tier = nhóm lượng tử cho lợi lớn ở W2 với Llama và Qwen
- **Bằng chứng:** seed 0, ΔNLL tg128 → tg = g: Llama-3.2-3B W2g64 −1,06 → −2,83; W2g32 −0,93 → −1,18; W3g64 −0,37 → −0,50; Qwen2.5-3B W2g64 −0,36 → −0,93. W3 thay đổi nhỏ (±0,02–0,16).
- **Độ tin cậy:** thấp (thăm dò, 1 seed).
- **Hàm ý:** ứng viên biến thể mặc định, nhưng phải hiểu ca Phi-3.5 sụp trước.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md` (Exploratory tier_group = g); `HANDOFF.md` §12.2
- Xem thêm: V11-TG (phần âm)

### SMOL-H4c — Nguyên nhân SmolLM2 thua: tier bị cố định act-order trong khi baseline là best-of {act, noact}
- **Bằng chứng:** phân rã ΔNLL(tier − best) = [tier − GPTQ_act] + [act handicap]: W2g64 −1,319 + 1,831 = +0,512; W3g64 −0,627 + 0,635 = +0,008. Phạt act-order end-to-end trên SmolLM2: W3 +0,54 đến +0,64, W2g64 +1,83, W2g32 +2,28; trên Qwen3 ≤ 0. Trong cùng họ act-order tier thắng mọi ô SmolLM2 (−0,04 đến −2,7). Chỉ thua ở g64 vì bước 128 → 64 là bước tăng độ mịn hiệu quả nhất trên mỗi byte (0,77 nats/bpw cho GPTQ so với 0,72 cho tier); 64 → 32 bão hòa (0,39 so với 0,45) nên tier lại thắng.
- **Độ tin cậy:** trung bình–cao (phân tích offline CPU trên kết quả có sẵn; kiểm chứng gián tiếp bởi V11-DEV1).
- **Hàm ý:** thất bại SmolLM2 là do chọn baseline/quantizer, không do bộ phân bổ; báo cáo thêm cột "so với GPTQ cùng act-order".
- **Nguồn:** `experiments/analysis/SMOL_DIAGNOSIS.md` §0, §4, §6; `HANDOFF.md` §6 mục 6, §14.6

### TQ-X2 — Mẫu phân bổ bit ở 70B rất ổn định giữa các nền: v_proj ~4 bit, q_proj ~2,2 bit
- **Bằng chứng:** Llama-3-70B W3g128, số bit trung bình theo module (none / rot / awq / awq-rtn): q 2,23 / 2,21 / 2,25 / 2,31; v 3,99 / 4,00 / 3,98 / 3,99; down 3,15–3,25; tỷ lệ trọng số 2/3/4 bit ~12/76/12%. Trên mô hình nhỏ (SMOL_DIAGNOSIS) ở ngân sách g64 tier cũng chủ yếu nâng ~10% trọng số, phần lớn `v_proj`.
- **Độ tin cậy:** cao (mô tả trực tiếp), nhưng ý nghĩa nhân quả chưa kiểm tra.
- **Hàm ý:** phải thêm control phân bổ theo module ở đúng số bit trung bình này trước khi viết bài.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.2; `experiments/analysis/SMOL_DIAGNOSIS.md` §3

### TQ-X3 — Chi phí tier chấp nhận được: thời gian GPTQ bằng GPTQ, phụ phí D-R + Fisher 1,5–3 phút ở 3B–8B
- **Bằng chứng:** V11/V12 trung vị quant s tier = GPTQ (vd Llama-3-8B 195 s / 195 s; Qwen2.5-3B 117 / 117). Phụ phí D-R + Fisher: Llama-3.2-3B 93 s, Qwen2.5-3B 122 s, Phi-3.5 109 s, Llama-3-8B 204 s (~1–2× thời gian GPTQ). Bộ nhớ đỉnh cao hơn ~15–40% (vd 8B 22,6 → 25,9 GB). 70B: Fisher 128 mẫu 13 phút, pass 1 ~30 phút, mỗi job 1–4 giờ trên 1 GPU 96 GB + 188 GB RAM.
- **Độ tin cậy:** cao (đo trực tiếp).
- **Hàm ý:** chi phí lượng tử không phải rào cản thực dụng.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V12.md` (Costs); `HANDOFF.md` §10, §11, §12.5

### TQ-X4 — Offload engine và nạp theo lớp cho kết quả trùng từng bit, đủ chạy 70B trên một GPU
- **Bằng chứng:** gate trên Qwen2.5-3B trùng từng bit với chạy toàn GPU. Dry-run 70B: 141,1 GB đọc trong 124,5 s (1,13 GB/s, 16 luồng); 29/80 lớp thường trú GPU; prefetch trúng 347/357 lần (97%); GPU đỉnh 95,7 GB, RSS đỉnh 138 GB. Chạy đồng thời 2 job 3B/8B tốn 1,15× thời gian một job, kết quả trùng từng bit.
- **Độ tin cậy:** cao.
- **Hàm ý:** hạ tầng tái dùng được cho mô hình 70B mới (ước tính thời gian từ số đo đơn vị).
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §1.3, §3 mục 10, §14.5, §16.3

### TQ-X5 — Baseline: AWQ giúp GPTQ rất mạnh ở Llama-3-8B W2g64; SliM thắng GPTQ lớn ở W2; rotation giúp GPTQ ở 8B/13B
- **Bằng chứng:** Llama-3-8B W2g64 GPTQ 123,9 → AWQ-GPTQ 35,9; rotation-GPTQ 96,8 (W3g128 10,42 → 7,91). SliM − GPTQ act-order (mô tả): W2 −0,81 (Qwen), −0,88 (8B), −0,36 (13B); W3 Llama-3-8B −0,20 (lưu ý SliM dùng nhiều byte hơn ở W2g64: 2,32 so với 2,29).
- **Độ tin cậy:** trung bình (mô tả, không hiệu chỉnh, phần lớn 1 seed).
- **Hàm ý:** các baseline mạnh đều được đưa vào so sánh; tier vẫn thắng trên nền của chúng.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (Descriptive SliM vs GPTQ, H-ORTH-*); `HANDOFF.md` §14.4
