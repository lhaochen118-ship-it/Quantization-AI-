# Kết quả âm / null — Dòng qlab V10–V14: PTQ LLM phân bổ bit theo tier (GPU)

> Định dạng: [`README.md`](README.md). Tổng: 34 mục.

> **Kết luận lớn nhất:** tier **không có lợi ở 4 bit** (hòa ở mọi mô hình; Llama-2-13B AWQ W4 thua +0,003) và W2g128 là chế độ sụp, nên claim chỉ giới hạn ở dải 2–3 bit.
> Bốn giả thuyết đã khóa không đạt: V11 C1 (Llama-3.2-3B 2/6), V12 H8 (Llama-3-8B 2/4), V13 H-ORTH-AWQ (5/6), V13 H-SLIM (tier đơn thua SliM Qwen2.5-3B W2g64 +0,32); H-SPEED đăng ký trước trượt ở W2g64 (1,216 / 1,241).
> Phản ví dụ thật: SmolLM2 W2g64 thua +0,51 (3 seed, pooled +0,36) do bất đối xứng act-order; proxy theo hàng chỉ đúng thứ hạng (T1 cross-row 0,32 > 0,2), dạng đóng log(AM/GM) không dự đoán được lợi (ρ = 0,07).
> Null/âm khác: FORQ null (mọi p ≥ 0,14), sigma-delta KV làm K sụp (PPL 10⁴); 70B chỉ 1 seed, cặp AWQ-RTN ngược chiều trên C4, Fisher sau AWQ lệch chưa giải thích; ở 70B AWQ/rotation không cộng thêm lợi cho tier.

### TQ-N1 — SmolLM2-1.7B: tier thua best-GPTQ ở W2g64 (+0,51) và W3g64 (+0,008)
- **Bằng chứng:** V10 seed 0: W2g64 +0,51 [+0,23; +0,74], W3g64 +0,008 [+0,004; +0,013]; W2g128 cả hai sụp (PPL 1938 / 28 871). V11 3 seed: W2g64 dương cả 3 seed (+0,51 / +0,45 / +0,16; pooled +0,363 [+0,133; +0,593]) → thua thật; W3g64 pooled −0,004 (hòa, dấu không nhất quán). Trên C4, W2g64 không có ý nghĩa (+0,10 [−0,23; +0,37]); W2g64 là dịch chuyển đồng đều (89% cửa sổ dương), cả hai mô hình đều sụp (PPL 1034 / 620; bf16 8,1). Nguyên nhân: bất đối xứng act-order (xem SMOL-H4c trong file positive).
- **Độ tin cậy:** cao (3 seed).
- **Hàm ý:** báo cáo SmolLM2 như phản ví dụ kèm chẩn đoán; W2g64 thuộc chế độ sụp.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §4 mục 1; `RESULTS_V10_INTERPRETATION.md` §A; `RESULTS_V11.md`; `experiments/analysis/SMOL_DIAGNOSIS.md` §5

### QL-C4 — GPTQ act-order hỏng trên SmolLM2: GPTQ W3g128 kém cả RTN
- **Bằng chứng:** SmolLM2-1.7B W3g128 WikiText2: GPTQ act-order 22,67 > RTN 18,67 (W4g128 thì GPTQ 9,14 < RTN 9,46). Chẩn đoán: fp32 23,05 (không phải fp16), damp 0,1 25,17 (không cứu), tắt act-order 12,07. Lợi thế tier ở W3g128 giảm từ −0,67 (so với GPTQ act) xuống −0,040 (so với best GPTQ).
- **Độ tin cậy:** cao (3 job chẩn đoán `diag-gptq-smol17-w3g128-{fp32,damp10,noact}`).
- **Hàm ý:** luôn so với baseline mạnh nhất (best-of {act, noact}); từ đó mọi ô có baseline no-act.
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §C mục 4; `HANDOFF.md` §14.1

### SMOL-H1 — Bị bác: SmolLM2 thua vì thiếu độ phân tán Fisher khai thác được
- **Bằng chứng:** Gini toàn cục marginal value/bit 0,739 (SmolLM2) so với 0,745 / 0,736 (Qwen3-1.7B / 4B); mức giảm proxy W3g64 −1,06 so với −1,03 (Qwen3-4B, vẫn thắng mọi ô g64). Chỉ trong từng ma trận o/gate/up/down Gini F thấp hơn.
- **Độ tin cậy:** trung bình–cao (offline, CPU).
- **Hàm ý:** độ phân tán Fisher không phải tiêu chí loại mô hình.
- **Nguồn:** `experiments/analysis/SMOL_DIAGNOSIS.md` §1, §6

### SMOL-H3-H4a-H4b-H5 — Bị bác: phân bổ bệnh lý, bug sổ byte g64, outlier trong hàng, đuôi cửa sổ
- **Bằng chứng:** H3: ô thua là `_234`, không hàng 0 bit, phân bố bit ở g64 trùng Qwen. H4a: bpw khớp ngân sách tới 7e-4, luôn về phía tier dùng ít hơn. H4b: ln MSE g128/g64 0,204 / 0,206 / 0,201 (b2; SmolLM2 / Q-1.7B / Q-4B); kurtosis hàng 3,47 / 3,55 / 4,23. H5: W2g64 89% cửa sổ dương, top-5 cửa sổ chỉ chiếm 10%.
- **Độ tin cậy:** trung bình–cao.
- **Hàm ý:** không cần sửa bộ phân bổ hay sổ byte cho SmolLM2.
- **Nguồn:** `experiments/analysis/SMOL_DIAGNOSIS.md` §3–§6

### SMOL-H2 — Proxy theo lớp đoán sai dấu tác động của act-order so với end-to-end
- **Bằng chứng:** SmolLM2: ở cấp lớp (đầu vào FP) act-order giảm distortion (ln D act/noact −0,15 / −0,20) nhưng end-to-end W3g128 +0,63; Qwen3-1.7B ngược lại (proxy +3,25, end-to-end −0,25). κ_act / κ_noact = 2,6 (SmolLM2, 1,81 / 0,70) so với 1,0 (Qwen3-4B). Proxy không có `pred_uniform` khi g ≠ 128.
- **Độ tin cậy:** trung bình (probe CPU 16 × 512 token, 2 mô hình).
- **Hàm ý:** chọn act/no-act phải bằng tiêu chí end-to-end (vd ΔNLL trên 8 mẫu calibration), không bằng proxy theo lớp.
- **Nguồn:** `experiments/analysis/SMOL_DIAGNOSIS.md` §2, §6; `HANDOFF.md` §14.6

### TQ-N2 — Không có lợi ở 4 bit
- **Bằng chứng:** W4 hòa ở mọi mô hình: V10 Qwen3-1.7B −0,012, Qwen3-4B ≈0, SmolLM2 ≈0; V11 Llama-3.2-3B +0,008, Qwen2.5-3B −0,0008, Phi-3.5 −0,0003 (đều hòa); Llama-3-8B W4g128 +0,0005 (p = 0,54); Llama-2-13B AWQ-GPTQ W4 +0,003 (có ý nghĩa, thua); AWQ-RTN W4 +0,0000. T3: ΔNLL trung bình W2 −0,71, W3 −0,10, W4 +0,002. Nguyên nhân: E(b) giảm ~4×/bit, không còn gì để phân bổ lại nhưng vẫn trả phụ phí sổ byte.
- **Độ tin cậy:** cao.
- **Hàm ý:** giới hạn claim ở 2–3 bit; dự đoán [Giả thuyết] ngưỡng hòa vốn ~3,5–3,8 bpw, chưa đo.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §4 mục 2, §6 mục 2; `RESULTS_V11.md`; `RESULTS_V12.md`; `RESULTS_V13.md`

### TQ-N3 — W2g128 là chế độ sụp; thắng ở đây vô nghĩa và WikiText2/C4 ngược chiều
- **Bằng chứng:** mọi phương pháp PPL hàng trăm–nghìn (V10 Qwen3-1.7B tier 90 / GPTQ 270; SmolLM2 1938 / 28 871). {2,3,4} không khả thi về ngân sách (A34). Llama-3-8B W2g128 với tập dự phòng {0,2,3,4,8,16}: WikiText2 809 → 711 (−0,13 [−0,46; +0,18], n.s.) nhưng C4 376 → 806 (xấu hơn).
- **Độ tin cậy:** cao về tính sụp; thăm dò (deviation V12, 1 seed) cho ô dự phòng.
- **Hàm ý:** tách các ô có PPL GPTQ > 100 thành "chế độ sụp", không dùng làm claim.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §4 mục 3, §12.4; `RESULTS_V12.md` (Deviation 1)

### TQ-N4 — Trọng số MSE thay Fisher thì sụp; phân bổ theo lớp kém theo hàng; `kcal` không thắng ô nào
- **Bằng chứng:** V10: `tier_row_mse` sụp ở mọi ô; `tier_layer_fisher` kém phân bổ theo hàng ở hầu hết ô; `kcal` (hiệu chỉnh κ) 0/14 ô thắng (q17b, smol17) nên bị bỏ.
- **Độ tin cậy:** trung bình (dev V10, 1 seed, không có bảng số đầy đủ trong tài liệu tổng hợp).
- **Hàm ý:** Fisher đầu ra theo hàng là thành phần cần thiết (một phần thay control shuffled-Fisher, nhưng vẫn phải chạy control đó).
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §0, §A; `HANDOFF.md` §4 mục 4

### V11-C1 — (phần âm) Llama-3.2-3B không đạt C1: 2/6 ô thắng
- **Bằng chứng:** pooled 3 seed: W3g64 −0,39, W3g32 −0,13 thắng; W2g32 −0,78 [−2,13; +0,58] và W2g64 −0,55 [−1,29; +0,18] hòa do τ² lớn (1,42; 0,41), có seed dương (+0,51; +0,18); W3g128 −0,26 (p Holm 0,11) hòa; W4 hòa. Nguyên nhân: Fisher không tất định làm phân bổ nhảy (A35: Fisher dao động 2% làm 0,01–0,03% hàng đổi bit, PPL 12,6 → 14,6).
- **Độ tin cậy:** cao (protocol khóa).
- **Hàm ý:** đã sửa bằng Fisher tất định (H-DET) nhưng chưa chạy lại Llama-3.2-3B; [Suy] thêm ràng buộc bảo vệ hàng then chốt.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md`; `HANDOFF.md` §4 mục 5, §6 mục 8

### V11-AUDIT — (phần âm) Với Student-t k = 3 seed, đa số ô mất ý nghĩa thống kê
- **Bằng chứng:** pooling DL giả định seed độc lập dù dùng chung cửa sổ, nên p-value khóa quá nhỏ; t-test bảo thủ với 3 seed làm hầu hết ô mất ý nghĩa (kết luận C1/C2 giữ nguyên với tái phân tích có tương quan).
- **Độ tin cậy:** cao (giới hạn công suất).
- **Hàm ý:** nêu rõ giới hạn 3 seed trong bài; V14 đã dùng bootstrap chung giữa các seed.
- **Nguồn:** `experiments/analysis/V11_AUDIT.md`; `HANDOFF.md` §14.2

### V12-H8 — (phần âm) Llama-3-8B không đạt ≥ 3/4 ô; seed 0 phóng đại mức lợi
- **Bằng chứng:** 2 thắng; W4g128 hòa (+0,0005, p = 0,54); W2g128 không khả thi với {2,3,4} (A34). W3g128 seed 0 −0,283 so với pooled 3 seed (V14) −0,136.
- **Độ tin cậy:** cao.
- **Hàm ý:** kiểm tra tính khả thi ngân sách trước khi khóa ô; không báo cáo số 1 seed làm số chính.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V12.md` (H8); `HANDOFF.md` §2, §14.3

### V12-HZ — (phần âm) Ngoại lệ zero-shot: Phi-3.5 W3g128 không cải thiện; Llama-3-8B W3 giảm trên ARC
- **Bằng chứng:** Phi-3.5 W3g128 −0,10 [−0,90; +0,69] (p = 0,8) dù PPL thắng. Llama-3-8B W3g128: ARC-e 70,8 → 69,9, ARC-c 45,1 → 43,8 dù trung bình +1,0. ARC-c thường không cải thiện ở W2 (gần mức ngẫu nhiên).
- **Độ tin cậy:** trung bình (1 seed).
- **Hàm ý:** PPL thắng không bảo đảm thắng từng tác vụ; báo cáo theo tác vụ.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V12.md` (HZ per task); `HANDOFF.md` §4 mục 7

### TQ-X6 — PPL không phản ánh độ chính xác lập luận
- **Bằng chứng:** Qwen3-1.7B W3g128 GSM8K: calibration C4 cho PPL WikiText2 tốt nhất (20,9) nhưng accuracy tệ nhất (0,265); calibration cùng miền PPL tệ hơn (24,6–27,1) nhưng accuracy ~0,72.
- **Độ tin cậy:** trung bình (1 mô hình, 1 seed).
- **Hàm ý:** claim tier hiện chỉ dựa trên PPL và zero-shot log-likelihood; cần thêm đánh giá sinh dài (GSM8K, code).
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §15.5a; `RESULTS_V10.md` §B

### H-ORTH-AWQ — (phần âm) Không đạt: thua ở Llama-2-13B AWQ W4
- **Bằng chứng:** Llama-2-13B W4g128 trên nền AWQ: 4,977 → 4,992, ΔNLL +0,0030 [+0,0020; +0,0040], p Holm 2,6e-9 → 5 thắng, 1 thua.
- **Độ tin cậy:** cao (1 seed nhưng CI hẹp).
- **Hàm ý:** nhất quán với TQ-N2; không dùng tier ở 4 bit.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-ORTH-AWQ)

### H-SLIM — Không đạt: tier đơn thua SliM-LLM ở Qwen2.5-3B W2g64
- **Bằng chứng:** Qwen2.5-3B W2g64 27,40 → 37,69 (+0,319 [+0,286; +0,350], 3 seed); Llama-3-8B W2g64 hòa (+0,011, p = 0,87). Thắng 4 ô còn lại (Qwen W3 −0,081; 8B W3 −0,091; 13B −0,018 / −0,014). Trục nhóm cột quan trọng ở Qwen.
- **Độ tin cậy:** cao.
- **Hàm ý:** phân bổ 2-D (H-2D) sửa được; tier đơn không đủ ở 2 bit trên mọi mô hình.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (H-SLIM); `HANDOFF.md` §4 mục 6, §14.4

### H-2D-b — (phần âm) Ở W2g64, so sánh tier_slim vs tier đơn chưa cùng byte; tier đơn ở byte của SliM vẫn thua SliM trên Qwen
- **Bằng chứng:** W2g64 tier_slim 2,32–2,34 bpw so với tier đơn 2,29. V13 deviation 1 (tier đơn ở 2,321 bpw = byte SliM): Qwen2.5-3B vẫn thua SliM +0,158 (tg64) / +0,248 (tg128), 3 seed, có ý nghĩa; Llama-3-8B −0,079 / −0,115, p = 0,15 (n.s.). [Suy] ~0,03 bpw dư không đủ giải thích 2-D vượt SliM; trục cột là thành phần thật.
- **Độ tin cậy:** trung bình (deviation thăm dò).
- **Hàm ý:** chạy H-2D-b cùng byte ở W2g64 (~6 job nhỏ, tái dùng D-R).
- **Nguồn:** `experiments/qlab_docs/RESULTS_V13.md` (Deviation 1); `RESULTS_V14.md` (H-2D-b); `HANDOFF.md` §4 mục 9

### TQ-N14 — Nhóm tier 64 không khả thi ở W2g64
- **Bằng chứng:** `tier_slim_tg64_at_w2g64` bị bỏ trong job vì phụ phí vượt ngân sách ở cả Qwen2.5-3B và Llama-3-8B; ô được quyết bằng tg128.
- **Độ tin cậy:** cao.
- **Hàm ý:** kiểm tra khả thi ngân sách theo tg trước khi khóa.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-2D ghi chú); `HANDOFF.md` §4 mục 14

### H-SPEED — (phần âm) Lần đăng ký trước trượt ở W2g64; ở M ≥ 8 tier chậm hơn uniform
- **Bằng chứng:** trước khóa tier/best-uniform W2g64: RTX 1,216, L4 1,241 (ngưỡng ≤ 1,05). Chỉ đạt sau 2 vòng tối ưu sau khóa (~4,2 GPU-giờ). V13 kernel fused chậm hơn uniform 1,18× (W3) / 1,43× (W2) ở M = 1, 1,30–1,75× ở M = 8. E2E trước khóa: ở M ≥ 8 tier chậm hơn uniform 6–18% (W2 tier/uni 0,82–0,88); thời gian lớp RTX M32 1,41 / 1,54. Băng thông ở M = 1 sau tối ưu: RTX 32–35% đỉnh, L4 54–57%. M = 8/32, 13B/70B, E2E chưa đo lại sau khóa.
- **Độ tin cậy:** cao.
- **Hàm ý:** công khai deviation; cần kernel GEMM tensor core cho batch lớn.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-SPEED); `RESULTS_V13.md` (SPEED); `HANDOFF.md` §4 mục 10, §15.1

### T1 — (phần âm) Xấp xỉ các hàng độc lập sai về độ lớn: cross-row 0,32 > 0,2
- **Bằng chứng:** Llama-3-8B seed 1, RTN từng ma trận: trung vị tỷ phần cross-row 0,318 (ngưỡng ≤ 0,2 trượt), dù ρ = 0,90 đạt. CNRG V10 cũng thấy tương tác dương có hệ thống.
- **Độ tin cậy:** trung bình–cao (đăng ký trước, 1 mô hình).
- **Hàm ý:** trình bày mục tiêu như heuristic đúng thứ hạng; [Suy] Fisher theo khối (per-head) có thể tốt hơn ở 2 bit.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (T1); `HANDOFF.md` §4 mục 11, §6 mục 3

### T3 — (phần âm) Dạng đóng liên tục log(AM/GM) không dự đoán được mức lợi
- **Bằng chứng:** 106 job: Spearman ρ = 0,065, permutation p = 0,51; log(AM/GM) trung bình ~1,4–1,5 ở mọi bit trong khi ΔNLL trung bình −0,71 (W2), −0,10 (W3), +0,002 (W4).
- **Độ tin cậy:** trung bình (thăm dò trên dữ liệu cũ).
- **Hàm ý:** không dùng lý thuyết waterfilling liên tục high-rate để giải thích lợi ích; dùng proxy rời rạc.
- **Nguồn:** `experiments/analysis/THEORY_V14_EXPLORATORY.md` §T3

### TQ-X7 — Proxy Fisher đường chéo + hàng độc lập thất bại trên smoke calibration nhỏ
- **Bằng chứng:** smoke ban đầu (calibration 4 × 128 token): `tier_row_fisher` PPL 163,5 so với GPTQ đều 54,8. Hessian bậc thấp nên smoke không đại diện cho 128 × 2048.
- **Độ tin cậy:** thấp (smoke, không đại diện; ở cấu hình thật tier thắng).
- **Hàm ý:** kiểm định proxy (ΔNLL dự đoán vs đo, `kappa.pt`) trước khi dùng; không kết luận từ smoke.
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §C mục 1, 3; `HANDOFF.md` §14.1

### H-A4 — Ngược giả thuyết: tier 0 bit không đóng góp phần lớn lợi ích
- **Bằng chứng:** `_234` (không tier 0) gần như luôn được chọn trên C4 và tốt hơn; κ(tier-full) ≈ 1,4–2,2 × κ(tier-234) ở mọi mô hình (proxy định giá thấp thiệt hại hàng 0 bit).
- **Độ tin cậy:** trung bình–cao.
- **Hàm ý:** bỏ hoặc phạt tier 0; chỉ dùng làm phương án dự phòng khi ngân sách quá thấp.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.1; `experiments/analysis/SMOL_DIAGNOSIS.md` §2

### H-A3 — (phần âm) tier đơn không đạt ngưỡng thu hẹp 30% khoảng cách tới FP16
- **Bằng chứng:** trên ln PPL: Llama-3-8B W2g64 tier 27%; 70B W3 24% (30% trên PPL thường).
- **Độ tin cậy:** trung bình.
- **Hàm ý:** ngưỡng 30% chỉ đạt với 2-D.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.1

### H-A5 — (phần âm) Ở Llama-3-8B W2g64, rotation + tier thắng tier không rotation
- **Bằng chứng:** seed 0: rotation + tier 39,9 < tier 75,2, ngược H-A5 (khác với 70B W3).
- **Độ tin cậy:** thấp (1 seed, kết quả lẫn lộn).
- **Hàm ý:** không claim H-A5.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §16.1

### H-70B — (phần âm) Cặp AWQ-RTN ngược chiều trên C4 và có mức lợi nhỏ nhất
- **Bằng chứng:** Llama-3-70B W3g128: awq_rtn → tier_rtnq WikiText2 4,786 → 4,622 (−0,035) nhưng C4 8,656 → 8,739 (xấu hơn); 1 seed. Là cặp duy nhất hai bộ đánh giá ngược chiều.
- **Độ tin cậy:** trung bình (1 seed).
- **Hàm ý:** báo cáo trung thực; liên quan TQ-N15.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (H-70B); `HANDOFF.md` §5

### TQ-X8 — Ở 70B, AWQ và rotation không cộng thêm lợi cho tier
- **Bằng chứng:** Llama-3-70B W3g128: tier không biến đổi 4,560 là tốt nhất; tier trên rotation 4,623; tier trên AWQ-GPTQ 4,718; tier_rtnq trên AWQ 4,622. AWQ cũng không giúp GPTQ ở 70B W3 (5,276 → 5,296).
- **Độ tin cậy:** trung bình (1 seed).
- **Hàm ý:** "trực giao" chỉ có nghĩa tier thắng trên mọi nền, không có nghĩa kết hợp tốt hơn tier đơn.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §14.4, §14.5

### TQ-N15 — Fisher 70B sau AWQ lệch nhiều trên hàng q/k/gate (chưa giải thích)
- **Bằng chứng:** hàng q/k/gate (đầu ra không đổi dưới AWQ và rotation, kỳ vọng Fisher gần bằng): `v14-l70-a` n = 240, sai khác L1 tương đối trung vị 0,50, lớn nhất 11,16; `v14-l70-r` 0 / 0.
- **Độ tin cậy:** cao về số đo; nguyên nhân chưa rõ (clipping AWQ đổi hàm, hoặc lỗi đường offload + phát lại AWQ).
- **Hàm ý:** so f giữa L70-A và L70-G; nếu là lỗi thì sửa và chạy lại L70-A.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V14.md` (70B Fisher consistency); `HANDOFF.md` §4 mục 15

### TQ-N16 — GPTQ trên nền rotation ở 70B kém bất thường
- **Bằng chứng:** Llama-3-70B W3g128: rotation + GPTQ 7,249 so với GPTQ 5,276; ở 8B và 13B rotation giúp GPTQ (8B W3g128 10,42 → 7,91).
- **Độ tin cậy:** trung bình (1 seed); nguyên nhân chưa rõ ([Giả thuyết]: rotation ngẫu nhiên không hợp act-order + g128 ở chiều 8192/28672, hoặc `percdamp`).
- **Hàm ý:** thử Hadamard có cấu trúc hoặc tắt act-order với rotation; thắng −0,450 của tier trên nền này phần lớn do baseline yếu.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §4 mục 16, §6 mục 11

### TQ-X9 — Mô thức WikiText2 và C4 ngược chiều ở chế độ sụp hoặc trên nền AWQ
- **Bằng chứng:** 3 trường hợp: SmolLM2 W2g64 (V10: WikiText2 +0,51, C4 +0,10 n.s.); Llama-3-8B W2g128 dự phòng (V12: 809 → 711 nhưng C4 376 → 806); 70B tier_rtnq trên AWQ (V14: 4,786 → 4,622 nhưng C4 8,656 → 8,739).
- **Độ tin cậy:** thấp–trung bình (mô thức hậu kiểm, 3 trường hợp 1 seed).
- **Hàm ý:** mọi claim chính kèm C4; [Giả thuyết] quá khớp vào vài hàng then chốt, cần kiểm tra.
- **Nguồn:** `experiments/qlab_docs/HANDOFF.md` §14.7

### V11-DEV1 — (thăm dò, phần âm) Cố định no-act làm hỏng tier ở Llama-3.2-3B
- **Bằng chứng:** seed 0, tier_noact − best GPTQ (best = act): W3g128 +1,35, W3g64 +1,64, W3g32 +2,13, W4g128 +2,38, W2g32 +0,08 (n.s.). Chọn sai chế độ act-order gây hỏng nặng hơn mọi lợi ích của tier.
- **Độ tin cậy:** thấp (thăm dò, 1 seed).
- **Hàm ý:** act/no-act phải chọn theo từng mô hình (theo C4), không cố định.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md` (Exploratory deviation 1); `HANDOFF.md` §12.1

### V11-TG — (thăm dò, phần âm) Nhóm tier = nhóm lượng tử làm Phi-3.5 W2 sụp
- **Bằng chứng:** seed 0, ΔNLL tg128 → tg = g: Phi-3.5 W2g32 −1,19 → +1,51; W2g64 −1,66 → +1,21. [Giả thuyết] Phi-3.5 dùng qkv/gate_up gộp (A29), nhóm tier nhỏ cắt ngang ranh giới q/k/v.
- **Độ tin cậy:** thấp (thăm dò, 1 seed, nguyên nhân chưa kiểm tra).
- **Hàm ý:** chưa dùng tg = g làm mặc định.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V11.md` (Exploratory tier_group = g); `HANDOFF.md` §12.2

### V10-FORQ — NULL: chọn calibration theo Fisher-output không hơn ngẫu nhiên, margin hay on-policy
- **Bằng chứng:** GSM8K, Qwen3-1.7B W3/W4, Qwen3-4B W3: mọi p ≥ 0,14; FORQ thấp hơn onpolicy ở cả 3 trường hợp (vd 0,721 vs 0,723; 0,886 vs 0,899); so với random/margin chênh ≤ 0,011.
- **Độ tin cậy:** trung bình–cao (n = 1319, McNemar; 1 seed).
- **Hàm ý:** không claim FORQ; lợi ích đến từ miền dữ liệu.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §B; `HANDOFF.md` §4 mục 8

### V10-KV — Âm: sigma-delta (noise shaping) cho KV làm K sụp, trên V không thắng per-token
- **Bằng chứng:** PPL với K sigma-delta: Qwen3-1.7B `sd` 2 bit 10 540, 4 bit 2 046 (per-token 16,4 / 9,97); SmolLM2 `sd` 2 bit 41 501; bản clip `sdc` 14 188 / 6 407 / 1 471 (2/3/4 bit). V: `sd` 9,57, `sdc` 9,56 so với per-token 9,52 (FP 9,39); ΔNLL V +0,019 so với +0,014. Cơ chế (Qwen3-0.6B, q/k/v thật): đuôi dương sai số score tăng 4–13× (sd chỉ tăng 1,5–3×); `sdc` dồn 0,93–1,00 softmax mass vào key đã lượng tử (FP 0,21–0,79) ở lớp 0, 7, 27; max/median |k| theo kênh 26–284. Bác bỏ: lan truyền lỗi từ sink token, mất mức zero.
- **Độ tin cậy:** cao (hiệu ứng rất lớn, cơ chế xác minh bằng probe).
- **Hàm ý:** noise shaping theo trục token không tương thích với bộ nhớ địa chỉ softmax trừ khi chặn sai số score (feedback có trọng số query, chặn q·e); phân tích MSE/phương sai bỏ sót chế độ hỏng này.
- **Nguồn:** `experiments/qlab_docs/KV_SD_MECHANISM.md`; `RESULTS_V10_INTERPRETATION.md` §C; `HANDOFF.md` §4 mục 13, §14.1

### V10-CNRG — (phần âm) Giả thuyết cộng tính chỉ đúng một phần: tương tác cặp có hệ thống và dương
- **Bằng chứng:** Qwen3-0.6B, RTN W3: cộng tính R² 0,87–0,89, thêm tương tác cặp 0,99; 74–80% tương tác cặp mang dấu dương (hỏng chồng hỏng).
- **Độ tin cậy:** thấp–trung bình (1 mô hình nhỏ, RTN).
- **Hàm ý:** phân bổ giữa lớp cần mô hình cặp; cùng hướng với T1 cross-row.
- **Nguồn:** `experiments/qlab_docs/RESULTS_V10_INTERPRETATION.md` §D; `HANDOFF.md` §2

### MP-N1 — D-VNS: noise shaping cho V cache (TV-NS, từ V10-PROPOSAL) làm HẠI trên LLM thật
- **Bằng chứng:** Qwen3-0.6B-Base, WikiText-2 3 × 2048, chỉ lượng tử V, block B = 32. ΔNLL theo α: 2 bit 0,326 (α=0) → 0,341 (α=0,5) → 0,703 (α=1); 3 bit 0,034 → 0,043 → 0,069. Per-channel không feedback: 0,378 (2 bit), 0,028 (3 bit).
- **Độ tin cậy:** trung bình (một mô hình nhỏ, 3 chuỗi, nhưng đơn điệu ở cả 2 mức bit).
- **Hàm ý:** lợi 98% MSE trên attention tổng hợp trơn không chuyển sang LLM thật (attention nhọn/xen kẽ). TV-NS đã hạ cấp thành một ô trong E11; không đầu tư thêm.
- **Nguồn:** `experiments/analysis/master_plan_diag/vns.py`, `vns_B32.json`; `docs/master_plan_v10/10_merge.md`.
