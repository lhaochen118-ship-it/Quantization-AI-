# Phần VI. Kế hoạch thực nghiệm tổng thể

## VI.1 Nguyên tắc chung (áp dụng cho mọi thí nghiệm)

1. **Khoá protocol trước khi chạy.** Mỗi họ giả thuyết có một file `protocols/PROTOCOL_V15_Px.md` ghi giả thuyết, ngưỡng, ô, seed và phân tích. File này được commit **trước** job đầu tiên, theo đúng cách làm V11–V14. Sửa sau khi chạy phải ghi là deviation.
2. **Sổ byte thật.** Mọi so sánh "cùng byte" dùng bpw tính từ checkpoint đóng gói, gồm scale, zero, chỉ số tier, hoán vị và sink FP16. Sai khác cho phép là ±0,002 bpw. Không khớp thì báo cáo dạng Pareto.
3. **Thống kê.**
   - PPL: ΔNLL theo cửa sổ, paired bootstrap 10k, Holm trong họ giả thuyết, sign test giữa ô, gộp seed bằng DerSimonian–Laird (có cảnh báo tương quan cửa sổ, xem N trong V11_AUDIT).
   - Accuracy: McNemar ghép cặp, bootstrap theo câu.
   - Seed calibration tối thiểu: 3.
   - **Lực thống kê** (lấy từ V10-PROPOSAL §18): với hiệu ứng 2 điểm và tỉ lệ bất đồng khoảng 0,20, cần khoảng 3 900 cặp câu độc lập để đạt power 0,8 ở α = 0,05. Vì vậy mọi claim accuracy ±2 điểm trên GSM8K (1 319 câu) chỉ đủ lực khi gộp nhiều tác vụ hoặc nhiều seed. Phải báo cáo MDE (minimum detectable effect).
4. **Kiểm tra "quá tốt"** (hmm_experience). Mọi cải thiện > 50% so với baseline mạnh phải được tái lập bằng một seed và một mô hình khác trước khi ghi nhận.
5. **Không đổi checkpoint, dữ liệu hay baseline âm thầm.** Thiếu baseline trung thực thì ghi BLOCKED.
6. **Hợp đồng đầu ra cho mỗi run** (gộp quy ước qlab với V10-PROPOSAL §20):
   - `results/<job>/`: `config.json`, `env.json` (GPU, driver, CUDA, torch, transformers), `split_hashes.json`, `metrics.jsonl`, `stdout.log`, `ledger.csv`, `decision.md`, `sha256.txt`;
   - một dòng registry gồm status, git SHA, model SHA, config hash, seed, GPU-h thực, parent, claim_ids.

## VI.2 Bảng tổng hợp và ưu tiên

Ưu tiên được xếp theo **thông tin thu được / chi phí**:

- **P0:** bắt buộc, chạy trong 3 tuần đầu. Quyết định số phận của luận điểm chính.
- **P1:** lõi của bài.
- **P2:** mở rộng hoặc dự phòng.
- **P3:** rủi ro cao, hoặc chỉ chạy khi điều kiện trước đạt.

| ID | Pha | Ưu tiên | Câu hỏi (rút gọn) | Thông tin thu được | GPU-h | Phụ thuộc |
|---|---|---|---|---|---|---|
| E00 | G-A | P0 | Pipeline hiện tại (release qlab nhánh GPU) có tái lập đúng số V14 không? | Cao (điều kiện cho mọi thứ) | 3 | — |
| E01 | G-A | P0 | Lợi ích của tier đến từ *output-Fisher* hay chỉ từ việc 'có phân bổ không đều' + sổ byte? | Rất cao (quyết định luận điểm 'Fisher') | 24 | E00 |
| E02 | G-A | P0 | Kết quả Llama-3-70B W3g128 có lặp lại qua seed calibration không? | Cao (claim 70B hiện chỉ 1 seed) | 18 | E00, E17 |
| E03 | G-A | P0 | Vì sao 4 bit không lợi, và dịch tập bit có khôi phục lợi không? | Cao / rẻ (CPU trước) | 8 | E00 (pha GPU) |
| E04 | G-A | P0 | Cấu trúc Kronecker theo module (D-KFAC) và hiệu ứng sink (D-KTOK) có lặp lại ở mô hình lớn hơn không? | Cao / rẻ | 6 | E00 |
| E17 | G-A | P0 | Fisher lệch sau AWQ (N15) và GPTQ+rotation 70B kém bất thường (N16) là lỗi pipeline hay hiện tượng thật? | Cao (độ tin cậy 70B) | 8 | E00 |
| E20 | G-A | P0 | (a) Chỉ xét quy tắc phân bổ (cùng backend GPTQ, cùng sổ byte): output-Fisher + D–R có thắng các quy tắc của FIGFLEX, … | Rất cao (định vị bài) | 50 | E01 |
| E05 | G-B | P1 | Chọn trục theo module (KRONOS-2D auto) có bằng/hơn 2-D đầy đủ và tier đơn ở cùng byte không? Lợi của 2-D có nằm ở o/d… | Cao | 30 | E01, E04 |
| E06 | G-B | P1 | Bảo vệ KV của sink có giảm Fisher hiệu dụng của k/v và giải phóng bit hữu ích không? | Cao / rẻ | 10 | E04 (GPU) |
| E07 | G-B | P1 | Lợi của tier có chuyển sang lập luận sinh dài khi calibration đúng miền không? | Rất cao (lập luận là trọng tâm 2027) | 45 | E01 |
| E08 | G-C | P1 | Các sự kiện vượt biên (logit, attention, gate, router, cam kết) có dự đoán thiệt hại lập luận tốt hơn KL/Fisher không? | Rất cao (bài khám phá) | 20 | E00; E07 (dùng lại trace FP16) |
| E09 | G-C | P1 | Xác suất lật ở vị trí cam kết có theo luật vách đá ln P ∝ −4^b không? Thứ hạng tier/uniform có đảo giữa KL và lật ở 2… | Cao / rẻ | 12 | E08 |
| E10 | G-C | P2 | Độ chính xác giảm theo exp(−N ρ(b)) theo độ dài chuỗi lập luận không? | Cao | 25 | E08 |
| E11 | G-C | P2 | Thước đo nào (MSE, đuôi score, TV/KL attention) dự đoán đúng thứ hạng ΔNLL giữa các KV quantizer? | Trung bình–cao / rẻ | 12 | E00 |
| E12 | G-C | P2 | ln N*_attn có tăng ≈ 4× mỗi bit K (Gauss) và chậm hơn với quantizer đuôi nặng không? Lật attention dưới lượng tử trọn… | Cao | 30 | E11 |
| E15 | G-D | P2 | Kernel tier có đạt ≤ 1,05× uniform ở M ∈ {8, 32} và E2E không? | Trung bình (bắt buộc cho claim tốc độ) | 15 | E05 |
| E19 | G-B | P2 | Chọn act/noact bằng validation E2E nhỏ có loại được thua SmolLM2 không? | Thấp–trung bình (vệ sinh) | 4 | E00 |
| E13 | G-D | P3 | Tier trong cơ sở riêng của G (v→o, residual) có sửa cross-row và cải thiện ΔNLL không? | Trung bình | 12 | E05 |
| E14 | G-D | P3 | MA-Tier có giảm fork và tăng độ chính xác ở 2,5–3 bit so với tier cùng byte không? | Cao nếu E08/E09 đạt | 30 | E08, E09, E07 |
| E16 | G-D | P3 | Tier định dạng gốc (NVFP4/MXFP6/MXFP8, theo cột) có cải thiện so với NVFP4 đồng nhất + byte tương đương không, và chạ… | Trung bình–cao nếu đạt | 20 | E05 |
| E18 | G-C | P3 | Mô hình lượng tử có trần majority vote thấp hơn do bias chung không, và dither/seed calibration có nâng trần không? | Cao nếu D-02 dương | 30 | E00 |
| E21 | G-D | P3 | Delta RL có sống sót kém hơn delta SFT dưới W3/W4/NVFP4 không, và hành vi có hồi quy về base không? | Thấp–trung bình | 15 | E00 |
| E22 | G-D | P3 | Tier có tổng quát sang MoE (Qwen3-30B-A3B) và giảm lật route không? | Trung bình | 30 | E05 |

**Tổng ngân sách:** khoảng 457 GPU-h (P0: 117, P1: 117, P2: 86, P3: 137). Thêm 15% dự phòng cho lỗi, OOM và chạy bù, ra khoảng 525 GPU-h. P3 chỉ chạy khi điều kiện đạt, nên chi tiêu kỳ vọng thực tế vào khoảng 422 GPU-h.

## VI.3 Đồ thị phụ thuộc

![Đồ thị phụ thuộc của các thí nghiệm. Màu viền: đỏ P0, cam P1, xanh P2, xám P3. Mũi tên A → B nghĩa là B cần kết quả của A.](dep_graph.svg)

Đọc theo tầng. Tầng 0 chỉ có E00. Tầng 1 là các thí nghiệm chỉ cần E00, chạy **song song** trên nhiều tài khoản. Các tầng sau mở ra khi cổng của tầng trước đạt.

## VI.4 Cổng quyết định toàn cục (kill criteria)

| Cổng | Thời điểm | Điều kiện | Nếu đạt | Nếu không đạt |
|---|---|---|---|---|
| **K1: Fisher có thật** | Sau E01 | Shuffled-Fisher giữ < 70% lợi ở ≥ 4/6 ô và random-tier < 50% | Giữ claim "output-Fisher" | Đổi claim thành "phân tán + ledger"; A-01 thành phân tích |
| **K2: Novelty phân bổ** | Sau E20(a) | Tier thắng mọi quy tắc phân bổ khác ở ≥ 2/3 ô mỗi đối thủ | Bài chính đi tiếp | Bài chính chuyển sang khung lý thuyết + phân tích, hoặc chuyển trọng tâm sang bài khám phá (§VII.5) |
| **K3: Backend mạnh** | Sau E20(b) | Lợi W3 còn có ý nghĩa trên OmniQuant/TesseraQ-lite | Claim "trực giao với backend" | Giới hạn claim vào backend kiểu GPTQ; nêu rõ trong limitations |
| **K4: Lập luận** | Sau E07 | H-RS đạt | Bài chính có bảng lập luận | Bài chính chỉ claim PPL/zero-shot; hạ kỳ vọng xuống "accept" thay vì "spotlight" |
| **K5: Lý thuyết biên** | Sau E08 + E09 | H-M1 và H-M2a đạt | Mở E10, E14; bài khám phá thành ứng viên chính thứ hai | Gộp phần biên vào bài chính như mục phân tích; dừng E14 |
| **K6: KV** | Sau E11 + E12 | H-C1 (chỉnh) và H-C2 đạt | Bài KV (dự phòng 1) | Dừng hướng KV; ghi negative |
| **K7: Tốc độ** | Sau E15 | H-SP | Claim tốc độ ở batch | Chỉ claim M = 1 |

## VI.5 Chi tiết từng thí nghiệm (20 trường)

### E00 · P0 · G-A · khoảng 3 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E00 |
| 2. Câu hỏi nghiên cứu | Pipeline hiện tại (release qlab nhánh GPU) có tái lập đúng số V14 không? |
| 3. Giả thuyết | Tái lập Llama-3-8B W3g128 seed 0: tier 7,85 ± 0,02 PPL, GPTQ 9,04 ± 0,05; Fisher trùng từng bit (H-DET). |
| 4. Động lực | Mọi kết luận sau phụ thuộc pipeline; repo public, nhiều nhánh. |
| 5. Kết quả dự đoán (trước khi chạy) | Đạt (đã có H-DET 34/34). |
| 6. Mô hình / phiên bản | meta-llama/Meta-Llama-3-8B (revision ghi SHA) |
| 7. Dataset / split | WikiText-2 test; calib C4 train 128 × 2048 (seed 0) |
| 8. Cấu hình lượng tử | W3g128, tier_row_fisher_234; best-GPTQ {act, noact} |
| 9. Baseline / control | GPTQ act/noact (cùng release) |
| 10. Biến độc lập | Không |
| 11. Siêu tham số | percdamp 0,01; blocksize 128; ledger 20 bit/hàng |
| 12. Metric | PPL, ΔNLL, bpw thật, SHA Fisher |
| 13. Seed | 0 |
| 14. Quy trình từng bước | 1) build release từ `qlab/release.py`; 2) chạy job `wq` một ô; 3) so với `results_v14.json`; 4) chạy `test_*.py`. |
| 15. CPU / GPU / VRAM / thời gian | RTX PRO 6000 hoặc L4; < 24 GB; khoảng 1,5 h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: sai khác PPL ≤ 0,5%, SHA Fisher trùng. Thất bại: dừng mọi GPU job, chẩn đoán môi trường (phiên bản torch/transformers). |
| 17. Phân tích thống kê | So sánh số trực tiếp. |
| 18. Bước tiếp theo theo kết quả | Đạt → mở hàng đợi P0. Không đạt → khoá phiên bản thư viện, chạy lại. |
| 19. Artifact | `results/v15-e00-*`, log, meta (phiên bản thư viện) |
| 20. Phụ thuộc | — |

</div>

### E01 · P0 · G-A · khoảng 24 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E01 |
| 2. Câu hỏi nghiên cứu | Lợi ích của tier đến từ *output-Fisher* hay chỉ từ việc 'có phân bổ không đều' + sổ byte? |
| 3. Giả thuyết | H-CTL: tier thắng (a) random-tier (cùng histogram bit mỗi ma trận, hàng ngẫu nhiên), (b) shuffled-Fisher (hoán vị f trong ma trận), (c) module-heuristic (bit cố định theo loại module, khớp mẫu 70B: v 4, q 2,3, …) với p (Holm) < 0,01 ở ≥ 5/6 ô; oracle-Fisher (Fisher tính trên tập đánh giá) chỉ hơn tier ≤ 20% mức lợi. |
| 4. Động lực | N11: reviewer quantization sẽ hỏi đầu tiên. |
| 5. Kết quả dự đoán (trước khi chạy) | (a), (b) mất ≥ 70% lợi; (c) giữ 20–50% (vì phần lợi giữa module là thật); oracle gần tier. |
| 6. Mô hình / phiên bản | Llama-3-8B; Qwen2.5-3B; Qwen3-4B |
| 7. Dataset / split | WikiText-2 test, C4-val; calib C4 128 × 2048 |
| 8. Cấu hình lượng tử | W3g128 và W2g64 (bpw khớp sổ byte của tier) |
| 9. Baseline / control | GPTQ best; tier; 4 control (a)–(d) |
| 10. Biến độc lập | Loại phân bổ |
| 11. Siêu tham số | Như V14; random-tier: 3 hoán vị ngẫu nhiên khác nhau |
| 12. Metric | ΔNLL so với GPTQ; tỉ lệ lợi giữ lại = ΔNLL_ctl/ΔNLL_tier |
| 13. Seed | Calib seed 0,1,2 |
| 14. Quy trình từng bước | 1) Thêm `alloc_mode ∈ {fisher, random, shuffled, module, oracle}` vào job `wq` (chỉ đổi vector trọng số trước knapsack, module-heuristic: giải knapsack với ω bằng hằng số theo loại module bằng trung bình f của loại đó); 2) khoá protocol V15-P1 (giả thuyết + ngưỡng) TRƯỚC khi chạy; 3) chạy 3 mô hình × 2 ô × 5 chế độ × 3 seed (GPTQ & tier dùng lại nếu đã có seed tương ứng); 4) analyze_v15. |
| 15. CPU / GPU / VRAM / thời gian | 8B: khoảng 1 h/job trên RTX; 3B/4B khoảng 0,4 h; tổng khoảng 24 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-CTL đạt. Thất bại (kill cho luận điểm Fisher): shuffled-Fisher giữ ≥ 70% lợi ở ≥ 4/6 ô ⇒ viết lại claim thành 'phân bổ theo phân tán + ledger', hạ A-01 xuống thành phần phụ. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird; báo cáo tỉ lệ lợi giữ lại với KTC 95%. |
| 18. Bước tiếp theo theo kết quả | Đạt → E05, E20. Module-heuristic giữ > 50% ⇒ nhấn mạnh phần 'giữa module' và kiểm tra trong-module riêng. |
| 19. Artifact | `protocols/PROTOCOL_V15_P1.md`, `results/v15-e01-*`, `RESULTS_V15_E01.md` (do script sinh) |
| 20. Phụ thuộc | E00 |

</div>

### E02 · P0 · G-A · khoảng 18 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E02 |
| 2. Câu hỏi nghiên cứu | Kết quả Llama-3-70B W3g128 có lặp lại qua seed calibration không? |
| 3. Giả thuyết | H-70B-S: ΔNLL tier − GPTQ < 0 ở cả seed 1 và 2, DL-pooled KTC 95% không chứa 0; zero-shot ≥ 0. |
| 4. Động lực | N12; reviewer LLM sẽ hỏi. |
| 5. Kết quả dự đoán (trước khi chạy) | ΔNLL khoảng −0,14 ± 0,02. |
| 6. Mô hình / phiên bản | meta-llama/Meta-Llama-3-70B |
| 7. Dataset / split | WikiText-2 test, C4-val, 6 tác vụ zero-shot (như V14) |
| 8. Cấu hình lượng tử | W3g128 |
| 9. Baseline / control | GPTQ (best act), tier (seed 1, 2) |
| 10. Biến độc lập | Seed |
| 11. Siêu tham số | Như V14 (offload engine) |
| 12. Metric | PPL, ΔNLL, zero-shot avg |
| 13. Seed | 1, 2 |
| 14. Quy trình từng bước | 1) Chạy sau E17 (để chắc offload/AWQ không lỗi); 2) 4 job (2 seed × 2 phương pháp), mỗi job 1–4 h; 3) gộp với seed 0. |
| 15. CPU / GPU / VRAM / thời gian | RTX PRO 6000 96 GB + 188 GB RAM; khoảng 18 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-70B-S. Thất bại: một seed thắng một seed hoà ⇒ báo cáo trung thực, giảm claim 70B xuống 'thường thắng'. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | Đạt → bảng chính bài. Không → điều tra phương sai Fisher 70B (số mẫu calibration). |
| 19. Artifact | `results/v15-e02-*` |
| 20. Phụ thuộc | E00, E17 |

</div>

### E03 · P0 · G-A · khoảng 8 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E03 |
| 2. Câu hỏi nghiên cứu | Vì sao 4 bit không lợi, và dịch tập bit có khôi phục lợi không? |
| 3. Giả thuyết | H-BE1/BE2 (§II.8, Mệnh đề V.4). |
| 4. Động lực | N1; mở rộng phạm vi lên W4. |
| 5. Kết quả dự đoán (trước khi chạy) | Proxy ratio W4{3,4,5,6} ≈ W3{2,3,4}; ΔNLL 8B W4 khoảng −0,02 đến −0,04. |
| 6. Mô hình / phiên bản | Pha CPU: 146 job đã lưu `dr_curves.pt`; pha GPU: Llama-3-8B, Qwen3-4B |
| 7. Dataset / split | WikiText-2 test, C4-val |
| 8. Cấu hình lượng tử | W4g128 với 𝓑 ∈ {{2,3,4}, {3,4,5}, {3,4,5,6}} |
| 9. Baseline / control | GPTQ W4g128 best |
| 10. Biến độc lập | Tập bit 𝓑 |
| 11. Siêu tham số | Như V14; D–R cần thêm 5, 6 bit |
| 12. Metric | Proxy ratio Σ fE(tier)/Σ fE(uni); ΔNLL; bpw |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | 1) CPU: tính lại proxy và cận đối ngẫu trên 146 job với 𝓑 dịch (chỉ có D–R 2–4: ngoại suy 5, 6 bằng 4^{-b} để dự báo — ghi rõ là dự báo); 2) khoá dự báo; 3) GPU: đo D–R thật 2–6 bit và chạy tier với 𝓑 dịch; 4) so dự báo. |
| 15. CPU / GPU / VRAM / thời gian | CPU vài giờ; GPU khoảng 8 h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: ΔNLL W4 < 0 có ý nghĩa ở ≥ 3/4 ô với {3,4,5,6}. Thất bại: hoà ⇒ chốt phạm vi 2–3 bit với giải thích Mệnh đề V.4. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird; hồi quy ΔNLL theo 4^{-b̄}. |
| 18. Bước tiếp theo theo kết quả | Đạt → thêm cột W4 vào bảng chính; cần kernel 5/6 bit (E15 mở rộng). |
| 19. Artifact | `analysis/breakeven_v15.py`, `results/v15-e03-*` |
| 20. Phụ thuộc | E00 (pha GPU) |

</div>

### E04 · P0 · G-A · khoảng 6 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E04 |
| 2. Câu hỏi nghiên cứu | Cấu trúc Kronecker theo module (D-KFAC) và hiệu ứng sink (D-KTOK) có lặp lại ở mô hình lớn hơn không? |
| 3. Giả thuyết | H-K0: R² log-cộng tính trung vị ≥ 0,9; var hàng của o/down < 0,2 × var cột; năng lượng gradient token 0 của k/v ≥ 50% — trên ≥ 3/4 mô hình. |
| 4. Động lực | Nền cho A-01, A-04, A-07 trước khi đầu tư. |
| 5. Kết quả dự đoán (trước khi chạy) | Lặp lại ở Llama (sink mạnh), có thể yếu hơn ở Phi. |
| 6. Mô hình / phiên bản | Qwen3-4B, Llama-3-8B, Qwen2.5-3B, Phi-3.5-mini; Llama-3-70B (4 lớp mẫu) |
| 7. Dataset / split | WikiText-2 train 32 × 2048 + C4 32 × 2048 |
| 8. Cấu hình lượng tử | Không lượng tử (chẩn đoán); damage ratio dùng RTN 3 bit g128 |
| 9. Baseline / control | — |
| 10. Biến độc lập | Mô hình, miền, độ dài chuỗi (512/2048) |
| 11. Siêu tham số | Như `kfac_sep.py`/`kfac_tok.py` (Phụ lục E) |
| 12. Metric | R²_add, R²_kfac, var hàng/cột, damage ratio, Jaccard top-12%, share_g_tok0, vị trí các sink khác (top-5 token theo năng lượng g) |
| 13. Seed | 0,1 |
| 14. Quy trình từng bước | 1) Port `kfac_sep.py` sang qlab job `diag_kfac` (GPU, bf16 forward, fp32 tích luỹ); 2) 70B: chỉ lớp 0, 20, 40, 79; 3) báo cáo theo module. |
| 15. CPU / GPU / VRAM / thời gian | L4 đủ cho ≤ 8B; 70B trên RTX; khoảng 6 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-K0. Thất bại: cấu trúc không lặp lại ⇒ bỏ chế độ `auto` của A-01, giữ tier_slim thực nghiệm. |
| 17. Phân tích thống kê | Thống kê mô tả theo module; bootstrap theo lớp. |
| 18. Bước tiếp theo theo kết quả | Đạt → E05, E06. Sink ở nhiều vị trí ⇒ A-07 dùng phát hiện sink theo năng lượng. |
| 19. Artifact | `results/v15-e04-*`, `analysis/KFAC_V15.md` |
| 20. Phụ thuộc | E00 |

</div>

### E05 · P1 · G-B · khoảng 30 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E05 |
| 2. Câu hỏi nghiên cứu | Chọn trục theo module (KRONOS-2D auto) có bằng/hơn 2-D đầy đủ và tier đơn ở cùng byte không? Lợi của 2-D có nằm ở o/down không? |
| 3. Giả thuyết | H-K1, H-K2 (A-01). |
| 4. Động lực | Cơ chế cho [VSF] H-2D; sửa cảnh báo N15 (chưa cùng byte). |
| 5. Kết quả dự đoán (trước khi chạy) | auto ≈ grid (±0,01), cả hai < tier; ≥ 60% phần giảm proxy ở o/down. |
| 6. Mô hình / phiên bản | Llama-3-8B, Qwen2.5-3B, Qwen3-4B |
| 7. Dataset / split | WikiText-2 test, C4-val, zero-shot 6 tác vụ |
| 8. Cấu hình lượng tử | W3g128, W2g64; bpw khớp chính xác (sửa ledger để mọi phương pháp ±0,002 bpw) |
| 9. Baseline / control | GPTQ, SliM-LLM, tier, tier_slim (grid), KRONOS-auto, KRONOS-col-only (o/down) + row (phần còn lại) |
| 10. Biến độc lập | Phương pháp phân bổ |
| 11. Siêu tham số | τ_hi = 4, τ_lo = 1/4 (khoá trước) |
| 12. Metric | ΔNLL, bpw thật, đóng góp proxy theo module |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | 1) Cài chế độ `auto` trong `tier_slim.py`; 2) protocol V15-P2 khoá; 3) chạy; 4) phân rã proxy theo module. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 30 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: auto không kém grid quá 0,01 và thắng tier ở ≥ 5/6 ô cùng byte. Thất bại: grid thắng rõ ⇒ dùng grid, bỏ claim 'trục theo module' khỏi phương pháp (giữ làm phân tích). |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | Đạt → A-06 (E16) có cơ sở. Phân rã module xác nhận ⇒ hình 'where the bits go'. |
| 19. Artifact | `results/v15-e05-*` |
| 20. Phụ thuộc | E01, E04 |

</div>

### E06 · P1 · G-B · khoảng 10 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E06 |
| 2. Câu hỏi nghiên cứu | Bảo vệ KV của sink có giảm Fisher hiệu dụng của k/v và giải phóng bit hữu ích không? |
| 3. Giả thuyết | H-S2 (A-07): Fisher k/v (trừ sink) giảm ≥ 5×; tier tái phân bổ cho ΔNLL thấp hơn ≥ 0,02 ở W3 cùng byte; bonus: KV K2 + sink FP16 giảm ΔNLL ≥ 30%. |
| 4. Động lực | D-KTOK [PRE] 89–90%. |
| 5. Kết quả dự đoán (trước khi chạy) | Giảm Fisher 5–10×; lợi 0,01–0,04. |
| 6. Mô hình / phiên bản | Pha CPU: Qwen3-0.6B/1.7B; GPU: Llama-3-8B, Qwen3-4B |
| 7. Dataset / split | WikiText-2 test (cửa sổ có token đầu cố định = BOS nếu tokenizer có), C4-val |
| 8. Cấu hình lượng tử | W3g128, W2g64; KV K2V4 per-channel |
| 9. Baseline / control | tier (Fisher đầy đủ); tier-sinkmask không có sink FP16 (control: phải *xấu đi*); IntactKV-style cho KV |
| 10. Biến độc lập | sink_protect on/off; số sink (1, 4) |
| 11. Siêu tham số | Sink = token có năng lượng g k/v lớn nhất (thường token 0) |
| 12. Metric | Fisher share, bit trung bình k/v, ΔNLL, bpw (kèm 128 KB sink) |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | 1) CPU: tái phân bổ trên 0,6B/1,7B; 2) GPU: cài mask sink trong `output_fisher` + precompute sink KV; 3) đánh giá với sink FP16 chèn vào cache. |
| 15. CPU / GPU / VRAM / thời gian | CPU vài giờ; GPU khoảng 10 h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-S2. Control (mask không có sink FP16) phải xấu đi ≥ 0,05 (kiểm tra cơ chế). Thất bại: lợi < 0,01 ⇒ giữ như quan sát. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | Đạt → thành phần của phương pháp chính + một hình cơ chế. |
| 19. Artifact | `results/v15-e06-*` |
| 20. Phụ thuộc | E04 (GPU) |

</div>

### E07 · P1 · G-B · khoảng 45 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E07 |
| 2. Câu hỏi nghiên cứu | Lợi của tier có chuyển sang lập luận sinh dài khi calibration đúng miền không? |
| 3. Giả thuyết | H-RS (A-10): tier thắng GPTQ cùng calibration, cùng byte trên GSM8K và MATH-500 ở W3g128 ≥ 2 điểm (pooled), không thua ở mô hình nào. |
| 4. Động lực | N13, TQ-X6; FORQ V10 cho thấy miền calibration quyết định. |
| 5. Kết quả dự đoán (trước khi chạy) | +1 đến +4 điểm; tỉ lệ cắt cụt giảm. |
| 6. Mô hình / phiên bản | Qwen/Qwen3-4B (non-thinking, CoT prompt), Qwen/Qwen3-8B, deepseek-ai/DeepSeek-R1-Distill-Qwen-7B |
| 7. Dataset / split | GSM8K test 1319; MATH-500; calib: (i) C4, (ii) GSM8K/MATH train, (iii) trace tự sinh bởi FP16 (256 trace) |
| 8. Cấu hình lượng tử | W3g128 (chính), W4g128 (sanity) |
| 9. Baseline / control | GPTQ, AWQ, tier; mỗi phương pháp × 3 calibration |
| 10. Biến độc lập | Phương pháp × calibration |
| 11. Siêu tham số | Greedy và T = 0,6 (4 mẫu); max_new 2048 (Qwen3) / 8192 (R1-Distill); prompt GSM_SUFFIX của qlab |
| 12. Metric | Acc, tỉ lệ cắt cụt, độ dài trung bình, first-fork vị trí (với E08) |
| 13. Seed | Calib 0,1,2 |
| 14. Quy trình từng bước | 1) Sinh trace FP16 (calibration iii) một lần, lưu; 2) protocol V15-P3; 3) chạy; 4) trích đáp án bằng `extract_answer`. |
| 15. CPU / GPU / VRAM / thời gian | Sinh dài tốn: R1-Distill 7B 8k token × 500 câu khoảng 3 h/job trên RTX; tổng khoảng 45 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-RS. Thất bại: tier ≈ GPTQ khi calibration đúng miền ⇒ claim bài chỉ ở PPL/zero-shot; chuyển trọng tâm sang bài khám phá. |
| 17. Phân tích thống kê | Độ chính xác theo câu; McNemar ghép cặp; bootstrap theo câu (10k); 3 seed lấy mẫu; Holm |
| 18. Bước tiếp theo theo kết quả | Đạt → bảng lập luận trong bài chính. Cắt cụt chiếm phần lớn lỗi ⇒ B-05. |
| 19. Artifact | `results/v15-e07-*`, trace FP16 (không đưa vào repo nếu > 50 MB; ghi SHA) |
| 20. Phụ thuộc | E01 |

</div>

### E08 · P1 · G-C · khoảng 20 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E08 |
| 2. Câu hỏi nghiên cứu | Các sự kiện vượt biên (logit, attention, gate, router, cam kết) có dự đoán thiệt hại lập luận tốt hơn KL/Fisher không? |
| 3. Giả thuyết | H-M1 (B-01) + H-M5 (B-05) + H-T4 (D-04). |
| 4. Động lực | Lý thuyết hai chế độ §II.5; 2608.06564 đã có phần token. |
| 5. Kết quả dự đoán (trước khi chạy) | MCC ρ ≈ 0,8; KL ρ ≈ 0,5 với Δacc; lật ở token cam kết cao gấp 3×. |
| 6. Mô hình / phiên bản | Qwen3-4B, Llama-3-8B-Instruct (meta-llama/Meta-Llama-3-8B-Instruct); MoE phụ: Qwen3-30B-A3B nếu E22 chạy |
| 7. Dataset / split | GSM8K test 500 câu (tập con cố định, hash), MATH-500 200 câu |
| 8. Cấu hình lượng tử | 12 cấu hình: {RTN, GPTQ, tier} × {W2g64, W3g128, W4g128} × 2 mô hình − (RTN W2 sụp, thay bằng W2,5 tier) |
| 9. Baseline / control | FP16 |
| 10. Biến độc lập | Cấu hình |
| 11. Siêu tham số | Teacher forcing trên trace FP16 greedy; ghép Gumbel cho free-running (seed 0..3) |
| 12. Metric | π_τ, c_τ, σ_τ, p_τ(0), KL, TV, first-fork, Δacc |
| 13. Seed | 4 seed lấy mẫu |
| 14. Quy trình từng bước | 1) Viết `qlab/probes/mcc.py` (hook ghi top-2 logit, top-1 key + biên mỗi head, dấu gate, router top-k); 2) protocol V15-P4 khoá trọng số MCC = hồi quy trên 8 cấu hình, đánh giá 4 cấu hình giữ lại (cố định trước); 3) chạy; 4) leave-one-config-out. |
| 15. CPU / GPU / VRAM / thời gian | Forward-only; khoảng 20 GPU-h (lưu trace nén) |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-M1 (khoảng cách ρ ≥ 0,2, KTC bootstrap loại 0). Thất bại: KL ≥ MCC ⇒ báo cáo 'proxy bậc hai đủ cho dự đoán' (củng cố bài chính), hạ B-04. |
| 17. Phân tích thống kê | Spearman với KTC bootstrap theo cấu hình (n = 12, nhỏ ⇒ thêm Kendall và leave-one-out); hồi quy logistic theo vị trí. |
| 18. Bước tiếp theo theo kết quả | Đạt → E09, E10, E14. Gate flip chi phối ⇒ kết nối 2604.19884. |
| 19. Artifact | `results/v15-e08-*` (trace nén, ≤ 50 MB/cấu hình, ngoài repo nếu lớn) |
| 20. Phụ thuộc | E00; E07 (dùng lại trace FP16) |

</div>

### E09 · P1 · G-C · khoảng 12 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E09 |
| 2. Câu hỏi nghiên cứu | Xác suất lật ở vị trí cam kết có theo luật vách đá ln P ∝ −4^b không? Thứ hạng tier/uniform có đảo giữa KL và lật ở 2 bit (Bổ đề V.5) không? |
| 3. Giả thuyết | H-M2a, H-M2b (B-02); H-M2c: ở W3 tier tốt hơn uniform theo cả KL và lật; ở W2 tier tốt hơn theo KL nhưng khoảng cách theo lật thu hẹp ≥ 50%. |
| 4. Động lực | Lời giải thích định lượng cho vách đá 2 bit. |
| 5. Kết quả dự đoán (trước khi chạy) | Độ dốc gần ln 4 trên vị trí biên lớn; c(b) giảm nhanh dưới 3 bit. |
| 6. Mô hình / phiên bản | Qwen3-1.7B, Qwen3-4B, Llama-3-8B |
| 7. Dataset / split | Trace FP16 của E07/E08 (teacher forcing) |
| 8. Cấu hình lượng tử | b ∈ {2; 2,5; 3; 3,5; 4; 5; 6} uniform qua random-tier (bit phân số), RTN và GPTQ |
| 9. Baseline / control | FP16 |
| 10. Biến độc lập | b, phương pháp |
| 11. Siêu tham số | Nhóm 128 |
| 12. Metric | P_flip theo bin biên; c(b), σ(b); độ dốc hồi quy |
| 13. Seed | 0,1 |
| 14. Quy trình từng bước | 1) Lượng tử từng b; 2) teacher-forced forward; 3) fit m' = c m + β + σ ξ theo bin; 4) kiểm định độ dốc. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 12 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: KTC độ dốc chứa ln 4 ở ≥ 2/3 mô hình và dự báo 3 bit từ 4 bit sai < 2×. Thất bại: luật khác (báo cáo dạng thực nghiệm). |
| 17. Phân tích thống kê | Hồi quy có trọng số; bootstrap theo câu. |
| 18. Bước tiếp theo theo kết quả | Đạt → mục lý thuyết trung tâm bài khám phá; E14. |
| 19. Artifact | `results/v15-e09-*` |
| 20. Phụ thuộc | E08 |

</div>

### E10 · P2 · G-C · khoảng 25 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E10 |
| 2. Câu hỏi nghiên cứu | Độ chính xác giảm theo exp(−N ρ(b)) theo độ dài chuỗi lập luận không? |
| 3. Giả thuyết | H-M3 (B-03), H-M7 (B-07). |
| 4. Động lực | Luật N* cho chọn bit theo độ dài. |
| 5. Kết quả dự đoán (trước khi chạy) | Tuyến tính trong log với R² ≥ 0,8; ρ(b) giảm mạnh theo b. |
| 6. Mô hình / phiên bản | Qwen3-4B, Llama-3-8B-Instruct |
| 7. Dataset / split | Tác vụ tổng hợp (truy vết biến k bước, cộng dồn k bước; sinh bằng script có seed 101/202/303 cho train/dev/final) + GSM8K chia theo số bước tham chiếu |
| 8. Cấu hình lượng tử | W3g128, W4g128, W2,5 (tier); GPTQ và tier |
| 9. Baseline / control | FP16 |
| 10. Biến độc lập | k ∈ {2,4,8,16,32,64}, b |
| 11. Siêu tham số | Greedy; max_new theo k |
| 12. Metric | acc(k, b); ρ(b); N* |
| 13. Seed | 3 seed dữ liệu |
| 14. Quy trình từng bước | 1) `qlab/tasks/synth_chain.py`; 2) chạy lưới; 3) fit. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 25 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-M3 ở cả hai mô hình. Thất bại: đường cong phẳng rồi gãy (tự sửa sai) ⇒ báo cáo cơ chế tự sửa. |
| 17. Phân tích thống kê | Hồi quy phi tuyến, bootstrap theo bài. |
| 18. Bước tiếp theo theo kết quả | Đạt → hình 'N*(b)' trung tâm. |
| 19. Artifact | `results/v15-e10-*`, bộ tác vụ tổng hợp (có seed) |
| 20. Phụ thuộc | E08 |

</div>

### E11 · P2 · G-C · khoảng 12 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E11 |
| 2. Câu hỏi nghiên cứu | Thước đo nào (MSE, đuôi score, TV/KL attention) dự đoán đúng thứ hạng ΔNLL giữa các KV quantizer? |
| 3. Giả thuyết | H-C1 (đã chỉnh) và H-C3 (co thích nghi theo bit). |
| 4. Động lực | D-KTAIL: đuôi dự đoán sai cho quantizer thiên lệch ở K3. |
| 5. Kết quả dự đoán (trước khi chạy) | TV/KL ρ ≥ 0,9; MSE ρ ≈ 0,6; đuôi đúng trong họ không thiên lệch. |
| 6. Mô hình / phiên bản | Qwen3-1.7B-Base, Llama-3-8B, Qwen2.5-3B |
| 7. Dataset / split | WikiText-2 test 2048 (8 cửa sổ), C4-val |
| 8. Cấu hình lượng tử | K-only và V-only, 2/3 bit; 10 quantizer: tok, chan (KIVI), chan-clip{0,8;0,9}, chanqm, Hadamard+tok, sd, sdc, TurboQuant-lite (rotation + scalar), V-noise-shaping α ∈ {0,5; 1} (từ V10-PROPOSAL) |
| 9. Baseline / control | FP16 |
| 10. Biến độc lập | Quantizer |
| 11. Siêu tham số | Block 128 (KIVI), V block B ∈ {32,128} |
| 12. Metric | ΔNLL, MSE, p99.9 score error, TV/KL attention (theo bin vị trí) |
| 13. Seed | 0 |
| 14. Quy trình từng bước | 1) Port `ktail.py` thành job `kv2`; 2) chạy; 3) tương quan hạng. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 12 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: TV/KL vượt MSE với khoảng cách ρ ≥ 0,2. Thất bại: MSE đủ ⇒ C-01 bị bác. |
| 17. Phân tích thống kê | Spearman/Kendall, bootstrap theo quantizer. |
| 18. Bước tiếp theo theo kết quả | Đạt → thước đo cho E12. |
| 19. Artifact | `results/v15-e11-*` |
| 20. Phụ thuộc | E00 |

</div>

### E12 · P2 · G-C · khoảng 30 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E12 |
| 2. Câu hỏi nghiên cứu | ln N*_attn có tăng ≈ 4× mỗi bit K (Gauss) và chậm hơn với quantizer đuôi nặng không? Lật attention dưới lượng tử trọng số có dự đoán lỗi truy xuất không? |
| 3. Giả thuyết | H-C2 (C-02), H-M6 (B-06), H-C6 (C-06, pha 2). |
| 4. Động lực | Luật bit → độ dài; phân xử poster 'int8 ≈ int4'. |
| 5. Kết quả dự đoán (trước khi chạy) | N*(K2) khoảng 10³–10⁴; N*(K3) ≫ 10⁴ (vượt ngữ cảnh) ⇒ cần đo ở K2 và K2,5. |
| 6. Mô hình / phiên bản | meta-llama/Llama-3.1-8B-Instruct (128k), Qwen/Qwen3-8B |
| 7. Dataset / split | NIAH tổng hợp: kim + N distractor gần giống, N ∈ {2⁴..2¹⁴}; RULER (seed 101/202/303) làm kiểm tra ngoài |
| 8. Cấu hình lượng tử | K ∈ {2; 2,5; 3; 4; 8} với chan, chanqm, sd (đuôi nặng); V4; trọng số FP16 (pha 1), W3 tier/GPTQ (pha 2: lật attention) |
| 9. Baseline / control | FP16, KIVI-2, KVQuant (nếu cài được), Block-GTQ (nếu code có) |
| 10. Biến độc lập | N, b_K, quantizer |
| 11. Siêu tham số | Ngữ cảnh ≤ 32k |
| 12. Metric | acc(N), N* tại 50%, max score error, tỉ lệ lật top-1 ở head truy xuất |
| 13. Seed | 3 seed dữ liệu |
| 14. Quy trình từng bước | 1) `qlab/tasks/niah_distract.py`; 2) quét; 3) fit ln N* theo b và 4^b. |
| 15. CPU / GPU / VRAM / thời gian | Ngữ cảnh dài: RTX 96 GB; khoảng 30 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: mô hình 4^b tốt hơn mô hình tuyến tính theo b (AIC) ở cả hai mô hình, và sd có N* nhỏ hơn đa thức. Thất bại: N* không phụ thuộc b (đồng ý poster) ⇒ báo cáo cơ chế khác. |
| 17. Phân tích thống kê | Hồi quy logistic acc theo (ln N, b); bootstrap. |
| 18. Bước tiếp theo theo kết quả | Đạt → bài KV (dự phòng 1). |
| 19. Artifact | `results/v15-e12-*` |
| 20. Phụ thuộc | E11 |

</div>

### E13 · P3 · G-D · khoảng 12 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E13 |
| 2. Câu hỏi nghiên cứu | Tier trong cơ sở riêng của G (v→o, residual) có sửa cross-row và cải thiện ΔNLL không? |
| 3. Giả thuyết | H-G1 (A-03). |
| 4. Động lực | T1 cross-row 0,32. |
| 5. Kết quả dự đoán (trước khi chạy) | Cross-row < 0,1; ΔNLL −0,01 đến −0,03. |
| 6. Mô hình / phiên bản | Llama-3-8B |
| 7. Dataset / split | WikiText-2, C4-val |
| 8. Cấu hình lượng tử | W3g128 |
| 9. Baseline / control | tier, tier + Hadamard R1 |
| 10. Biến độc lập | Cơ sở (chuẩn, G-eigen, Hadamard) |
| 11. Siêu tham số | — |
| 12. Metric | ΔNLL, cross-row T1 |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | Cài phép quay hấp thụ; chạy tier. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 12 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: ΔNLL < −0,01 có ý nghĩa. Thất bại: bỏ. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | — |
| 19. Artifact | `results/v15-e13-*` |
| 20. Phụ thuộc | E05 |

</div>

### E14 · P3 · G-D · khoảng 30 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E14 |
| 2. Câu hỏi nghiên cứu | MA-Tier có giảm fork và tăng độ chính xác ở 2,5–3 bit so với tier cùng byte không? |
| 3. Giả thuyết | H-M4 (B-04). |
| 4. Động lực | Hệ quả phương pháp của lý thuyết biên. |
| 5. Kết quả dự đoán (trước khi chạy) | Fork −20%, acc +2 điểm ở W2,5; W3 không kém. |
| 6. Mô hình / phiên bản | Qwen3-4B, Llama-3-8B-Instruct |
| 7. Dataset / split | GSM8K, MATH-500; calib trace tự sinh |
| 8. Cấu hình lượng tử | W2,5 (tier), W3g128 |
| 9. Baseline / control | tier, GPTQ |
| 10. Biến độc lập | λ trộn ∈ {0; 0,25; 0,5; 1} |
| 11. Siêu tham số | K vị trí rủi ro = 4096 |
| 12. Metric | Acc, first-fork, MCC |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | 1) Cài `alloc_mode=margin`; 2) chọn λ trên dev; 3) final. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 30 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-M4. Thất bại: lý thuyết vẫn đứng như khám phá, không có phương pháp. |
| 17. Phân tích thống kê | Độ chính xác theo câu; McNemar ghép cặp; bootstrap theo câu (10k); 3 seed lấy mẫu; Holm |
| 18. Bước tiếp theo theo kết quả | Đạt → 'Hybrid' trọn vẹn. |
| 19. Artifact | `results/v15-e14-*` |
| 20. Phụ thuộc | E08, E09, E07 |

</div>

### E15 · P2 · G-D · khoảng 15 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E15 |
| 2. Câu hỏi nghiên cứu | Kernel tier có đạt ≤ 1,05× uniform ở M ∈ {8, 32} và E2E không? |
| 3. Giả thuyết | H-SP (F-01). |
| 4. Động lực | N5. |
| 5. Kết quả dự đoán (trước khi chạy) | Tier cột đạt; tier hàng khó. |
| 6. Mô hình / phiên bản | Llama-3-8B, Llama-2-13B (các lớp) |
| 7. Dataset / split | — |
| 8. Cấu hình lượng tử | W3g128, W2g64 (và {3..6} nếu E03 đạt) |
| 9. Baseline / control | uniform cùng kernel; Marlin (W4) làm mốc |
| 10. Biến độc lập | M ∈ {1,8,32,128}, GPU (RTX PRO 6000, L4) |
| 11. Siêu tham số | Autotune theo lớp (khoá cấu hình như N10) |
| 12. Metric | Thời gian lớp, tokens/s E2E, băng thông đạt được, p50/p95 |
| 13. Seed | — |
| 14. Quy trình từng bước | 1) Mở rộng `speed.py`; 2) 50 warmup / 200 lần đo; 3) E2E decode 512 token. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 15 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-SP. Thất bại: chỉ claim M = 1, nói rõ. |
| 17. Phân tích thống kê | Trung vị và KTC bootstrap thời gian. |
| 18. Bước tiếp theo theo kết quả | — |
| 19. Artifact | `results/v15-e15-*` |
| 20. Phụ thuộc | E05 |

</div>

### E16 · P3 · G-D · khoảng 20 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E16 |
| 2. Câu hỏi nghiên cứu | Tier định dạng gốc (NVFP4/MXFP6/MXFP8, theo cột) có cải thiện so với NVFP4 đồng nhất + byte tương đương không, và chạy MMA gốc trên SM120 không? |
| 3. Giả thuyết | H-F1 (A-06). |
| 4. Động lực | Tốc độ thật cho prefill. |
| 5. Kết quả dự đoán (trước khi chạy) | ΔNLL −30% ở cùng byte; tốc độ cần đo. |
| 6. Mô hình / phiên bản | Llama-3-8B, Qwen3-8B |
| 7. Dataset / split | WikiText-2, zero-shot |
| 8. Cấu hình lượng tử | W-only và W4A4-mix; fake-quant trước (độ chính xác), kernel CUTLASS sau |
| 9. Baseline / control | NVFP4 đồng nhất, MXFP6 đồng nhất, MicroMix (nếu có code), MR-GPTQ 2509.23202 |
| 10. Biến độc lập | Tập định dạng, trục |
| 11. Siêu tham số | Block 16/32 theo chuẩn |
| 12. Metric | ΔNLL, bpw thật, tokens/s M ∈ {32,128} |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | 1) Fake-quant D–R theo định dạng; 2) phân bổ cột; 3) nếu lợi ≥ 0,02 thì mới viết kernel. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 20 GPU-h + công kernel |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-F1 về độ chính xác; tốc độ ≥ 1,5× FP16 ở M = 32. Thất bại: dừng ở fake-quant, ghi negative. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | — |
| 19. Artifact | `results/v15-e16-*` |
| 20. Phụ thuộc | E05 |

</div>

### E17 · P0 · G-A · khoảng 8 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E17 |
| 2. Câu hỏi nghiên cứu | Fisher lệch sau AWQ (N15) và GPTQ+rotation 70B kém bất thường (N16) là lỗi pipeline hay hiện tượng thật? |
| 3. Giả thuyết | H-AW (A-09); H-ROT: lặp lại rotation+GPTQ trên 8B với offload engine cho cùng kết quả như không offload. |
| 4. Động lực | Hai bất thường chưa giải thích ở 70B. |
| 5. Kết quả dự đoán (trước khi chạy) | Phần lớn lệch do clipping AWQ; rotation 70B do số học (fp16 overflow) hoặc seed rotation. |
| 6. Mô hình / phiên bản | Llama-3-8B (offload và không), Llama-3-70B (4 lớp) |
| 7. Dataset / split | Calib C4 |
| 8. Cấu hình lượng tử | AWQ (có/không clipping), rotation (2 seed) |
| 9. Baseline / control | — |
| 10. Biến độc lập | offload, clipping, seed rotation |
| 11. Siêu tham số | — |
| 12. Metric | L1 tương đối của f, PPL |
| 13. Seed | 0,1 |
| 14. Quy trình từng bước | 1) So Fisher với chuẩn hoá theo s²; 2) kiểm tra bit-exact offload vs không ở 8B; 3) 70B 4 lớp. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 8 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: tìm được nguyên nhân (lỗi → sửa và đánh dấu kết quả bị ảnh hưởng; hiện tượng → ghi như phát hiện). Thất bại: không rõ ⇒ ghi giới hạn. |
| 17. Phân tích thống kê | So sánh trực tiếp. |
| 18. Bước tiếp theo theo kết quả | Lỗi ⇒ chạy lại các ô 70B bị ảnh hưởng (ưu tiên trước E02). |
| 19. Artifact | `analysis/AWQ_FISHER_V15.md` |
| 20. Phụ thuộc | E00 |

</div>

### E18 · P3 · G-C · khoảng 30 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E18 |
| 2. Câu hỏi nghiên cứu | Mô hình lượng tử có trần majority vote thấp hơn do bias chung không, và dither/seed calibration có nâng trần không? |
| 3. Giả thuyết | H-T2 (D-02) rồi H-T1 (D-01). |
| 4. Động lực | Ý tưởng phần lớn NOVEL. |
| 5. Kết quả dự đoán (trước khi chạy) | Khoảng cách maj@64 FP − Q ≥ 3 điểm; dither K = 4 giảm ≥ 30%. |
| 6. Mô hình / phiên bản | Qwen/Qwen3-1.7B (W3) |
| 7. Dataset / split | GSM8K test, MATH-500 |
| 8. Cấu hình lượng tử | W3g128: GPTQ (1 bản), GPTQ K seed calibration, RTN làm tròn ngẫu nhiên K seed |
| 9. Baseline / control | FP16 (T = 0,6), Q tất định |
| 10. Biến độc lập | K ∈ {1,2,4,8}, N ∈ {1..64} |
| 11. Siêu tham số | T = 0,6; top-p 0,95 |
| 12. Metric | acc_maj@N, pass@N, phân phối Δp_i |
| 13. Seed | K seed + 3 seed lấy mẫu |
| 14. Quy trình từng bước | 1) Pha D-02: 64 mẫu/câu cho FP và Q; 2) nếu bias chung chiếm ≥ 50% mất mát → pha D-01. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 30 GPU-h (L4 đủ) |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-T1. Thất bại pha 1 ⇒ dừng (ghi negative). |
| 17. Phân tích thống kê | Bootstrap theo câu; mô hình hỗn hợp cho p_i. |
| 18. Bước tiếp theo theo kết quả | Đạt → bài ngắn/dự phòng 2. |
| 19. Artifact | `results/v15-e18-*` |
| 20. Phụ thuộc | E00 |

</div>

### E19 · P2 · G-B · khoảng 4 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E19 |
| 2. Câu hỏi nghiên cứu | Chọn act/noact bằng validation E2E nhỏ có loại được thua SmolLM2 không? |
| 3. Giả thuyết | H-AO (A-08). |
| 4. Động lực | N3. |
| 5. Kết quả dự đoán (trước khi chạy) | Có. |
| 6. Mô hình / phiên bản | SmolLM2-1.7B, Qwen3-1.7B, Llama-3.2-3B |
| 7. Dataset / split | Validation: 64 cửa sổ WikiText-2 *train* (tách khỏi test) |
| 8. Cấu hình lượng tử | W2g64, W3g64 |
| 9. Baseline / control | tier act, tier noact, GPTQ best |
| 10. Biến độc lập | Quy tắc chọn |
| 11. Siêu tham số | — |
| 12. Metric | ΔNLL test |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | Chạy cả hai, chọn theo validation, báo cáo test. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 4 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: không còn ô thua có ý nghĩa. Thất bại: giữ như giới hạn. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | — |
| 19. Artifact | `results/v15-e19-*` |
| 20. Phụ thuộc | E00 |

</div>

### E20 · P0 · G-A · khoảng 50 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E20 |
| 2. Câu hỏi nghiên cứu | (a) Chỉ xét quy tắc phân bổ (cùng backend GPTQ, cùng sổ byte): output-Fisher + D–R có thắng các quy tắc của FIGFLEX, BAQ, Radio, SliM, CLAQ, OWQ, MixLLM-style không? (b) Tier có cộng thêm được trên backend mạnh không? |
| 3. Giả thuyết | H-NOV: tier thắng mọi quy tắc phân bổ khác ở ≥ 2/3 ô mỗi đối thủ; H-S1 (A-05). |
| 4. Động lực | Phần III.2.3: lĩnh vực đông; mức tuyệt đối 2 bit kém. |
| 5. Kết quả dự đoán (trước khi chạy) | Thắng BAQ/Radio/CLAQ rõ; FIGFLEX-rule gần; backend mạnh: lợi nhỏ hơn nhưng còn ở W3. |
| 6. Mô hình / phiên bản | Llama-2-7B (để so số công bố), Llama-3-8B, Qwen2.5-3B |
| 7. Dataset / split | WikiText-2 test (ctx 2048), C4-val; zero-shot |
| 8. Cấu hình lượng tử | W3g128, W2g64; sổ byte khớp ±0,002 bpw |
| 9. Baseline / control | GPTQ; allocation-rule: FIGFLEX (ρ = Σ((w−q)/U_jj)², ±1 bit), BAQ (½log₂(c/λ) theo cột), Radio (kẹp 0–8 theo nhóm), SliM, CLAQ (outlier ratio), OWQ (cột FP16), MixLLM (4/8 theo feature đầu ra); backend: OmniQuant hoặc TesseraQ-lite (cài từ code công khai, ghi commit) |
| 10. Biến độc lập | Quy tắc phân bổ; backend |
| 11. Siêu tham số | Theo bài gốc, điều chỉnh tối thiểu để cùng tập bit {2,3,4}; mọi điều chỉnh ghi trong protocol |
| 12. Metric | ΔNLL, bpw thật (F-03), zero-shot |
| 13. Seed | 0,1,2 |
| 14. Quy trình từng bước | 1) Cài các quy tắc như `alloc_mode` (chỉ đổi điểm số trước knapsack, hoặc quy tắc gốc nếu không phải knapsack); 2) protocol V15-P5; 3) chạy pha (a); 4) cài backend mạnh; 5) pha (b) chỉ W3g128. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 50 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-NOV và H-S1. Thất bại (kill cho novelty): một quy tắc khác ngang hoặc thắng ⇒ bài chuyển sang 'phân tích + lý thuyết' (A-01/A-02 như đóng góp chính) hoặc chuyển trọng tâm sang bài khám phá. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | Thắng → bảng novelty chính. Backend mạnh nuốt lợi → claim giới hạn ở backend kiểu GPTQ. |
| 19. Artifact | `results/v15-e20-*`, `protocols/PROTOCOL_V15_P5.md` |
| 20. Phụ thuộc | E01 |

</div>

### E21 · P3 · G-D · khoảng 15 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E21 |
| 2. Câu hỏi nghiên cứu | Delta RL có sống sót kém hơn delta SFT dưới W3/W4/NVFP4 không, và hành vi có hồi quy về base không? |
| 3. Giả thuyết | H-E1 (E-01). |
| 4. Động lực | Khoảng trống hẹp còn lại. |
| 5. Kết quả dự đoán (trước khi chạy) | Sống sót < 50% ở W3 với RL. |
| 6. Mô hình / phiên bản | Qwen3-0.6B-Base ↔ Qwen3-0.6B; deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B ↔ agentica-org/DeepScaleR-1.5B-Preview |
| 7. Dataset / split | MATH-500, GSM8K |
| 8. Cấu hình lượng tử | RTN, GPTQ ở W3/W4; NVFP4 fake |
| 9. Baseline / control | FP16 cả hai |
| 10. Biến độc lập | Cặp, bit |
| 11. Siêu tham số | — |
| 12. Metric | ρ_surv, SNR, KL tới base/RL, acc |
| 13. Seed | 0,1 |
| 14. Quy trình từng bước | Tính δ, lượng tử, đo. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 15 GPU-h (L4) |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-E1. Thất bại: ghi negative. |
| 17. Phân tích thống kê | Độ chính xác theo câu; McNemar ghép cặp; bootstrap theo câu (10k); 3 seed lấy mẫu; Holm |
| 18. Bước tiếp theo theo kết quả | Đạt → E-02. |
| 19. Artifact | `results/v15-e21-*` |
| 20. Phụ thuộc | E00 |

</div>

### E22 · P3 · G-D · khoảng 30 GPU-h

<div class="exp">

| Trường | Nội dung |
|---|---|
| 1. ID | E22 |
| 2. Câu hỏi nghiên cứu | Tier có tổng quát sang MoE (Qwen3-30B-A3B) và giảm lật route không? |
| 3. Giả thuyết | H-H1. |
| 4. Động lực | MoE phổ biến. |
| 5. Kết quả dự đoán (trước khi chạy) | Thắng GPTQ ở W3. |
| 6. Mô hình / phiên bản | Qwen/Qwen3-30B-A3B |
| 7. Dataset / split | WikiText-2, GSM8K |
| 8. Cấu hình lượng tử | W3g128, router FP16 |
| 9. Baseline / control | GPTQ |
| 10. Biến độc lập | Trọng số (tần suất route × f) |
| 11. Siêu tham số | Offload engine |
| 12. Metric | ΔNLL, acc, tỉ lệ lật route |
| 13. Seed | 0,1 |
| 14. Quy trình từng bước | Mở rộng `decoder_layers` cho MoE. |
| 15. CPU / GPU / VRAM / thời gian | khoảng 30 GPU-h |
| 16. Tiêu chí thành công / thất bại (kill) | Thành công: H-H1. Thất bại: ghi giới hạn kiến trúc. |
| 17. Phân tích thống kê | ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird |
| 18. Bước tiếp theo theo kết quả | — |
| 19. Artifact | `results/v15-e22-*` |
| 20. Phụ thuộc | E05 |

</div>
