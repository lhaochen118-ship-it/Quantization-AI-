# Phần IV. Ngân hàng ý tưởng

Ngân hàng có **40 ý tưởng** thuộc 8 cụm. Mỗi ý tưởng có đủ 17 trường theo §6 của prompt. Nhãn bằng chứng ở dòng tiêu đề của từng ý tưởng.

Điểm (1–5) gồm: N là novelty (sau kiểm tra prior art ở Phần III), I là tác động nếu đúng, F là khả thi với tài nguyên hiện có, E là bằng chứng hiện có, C là hiệu quả chi phí. Điểm tổng = 0,25N + 0,30I + 0,15F + 0,15E + 0,15C. **Điểm là đánh giá chủ quan, có lý do, dùng để xếp hạng chứ không phải số đo.**

## IV.1 Bảng tổng hợp (xếp theo điểm tổng)

| ID | Ý tưởng | Nhãn | N | I | F | E | C | Tổng | Thí nghiệm |
|---|---|---|---|---|---|---|---|---|---|
| B-01 | Bộ đếm vượt biên hợp nhất (Margin-Crossing Census, MCC) | [HYP] + [PM] (công cụ đo) | 4 | 5 | 4 | 3 | 4 | **4.15** | E08. |
| B-02 | Định luật vách đá: ln P_flip ∝ −4^b ở vị trí cam kết | [MATH] + [HYP] | 4 | 4 | 5 | 2 | 5 | **4.00** | E09. |
| C-01 | Đuôi sai số score: thước đo đúng cho lượng tử K | [VSF] cơ chế + [PRE] lẫn lộn + [PM] thước đo | 4 | 3 | 5 | 4 | 5 | **4.00** | E11. |
| A-07 | Phân bổ tách sink: bảo vệ KV của sink rồi hạ bit k/v | [PM] dựa trên [PRE] D-KTOK | 4 | 3 | 5 | 3 | 5 | **3.85** | E06 (CPU trước trên 0,6B/1,7B, rồi GPU 8B/70B). |
| A-01 | KRONOS-2D: phân bổ 2-D theo trục phụ thuộc module | [PM] dựa trên [PRE] D-KFAC | 3 | 4 | 5 | 3 | 4 | **3.75** | E04 (đo D-KFAC trên GPU 3 họ), E05 (2-D theo module vs 2-D đầy đủ vs tier vs SliM ở cùng byte). |
| B-03 | Luật độ dài N*(b) cho chuỗi lập luận | [HYP] | 3 | 5 | 4 | 2 | 4 | **3.75** | E10. |
| A-02 | Luật hoà vốn và tập bit trượt | [MATH] + [HYP] | 3 | 3 | 5 | 3 | 5 | **3.60** | E03 (CPU trên D–R đã lưu, rồi GPU 8B W4 với {3,4,5,6}). |
| B-05 | Bảo vệ token cam kết (dừng, định dạng, đáp án) | [HYP] | 3 | 3 | 5 | 3 | 5 | **3.60** | E08 (phân tích phụ). |
| C-02 | Luật độ dài attention N*_attn(b) với distractor điều khiển | [HYP] | 4 | 4 | 4 | 2 | 3 | **3.55** | E12. |
| D-01 | Trần test-time scaling do bias làm tròn tất định; dither theo mẫu | [SPEC] (phần lớn NOVEL) | 5 | 4 | 3 | 1 | 3 | **3.50** | E18. |
| A-10 | Fisher cùng miền cho mô hình lập luận | [PM] | 2 | 5 | 4 | 2 | 3 | **3.35** | E07. |
| A-04 | Độ nhạy hạng-1-log ước lượng (thay K-FAC plug-in) | [PM] dựa trên [PRE] | 3 | 2 | 5 | 3 | 5 | **3.30** | E04. |
| B-07 | Ước lượng c(b) và σ(b) như bộ dự báo rẻ trước triển khai | [PM] | 3 | 3 | 5 | 1 | 5 | **3.30** | E10 (phân tích). |
| G-04 | Rate–distortion tác vụ ở rate thấp với bảng chữ cái hữu hạn | [MATH] | 3 | 2 | 5 | 3 | 5 | **3.30** | E03. |
| B-04 | Phân bổ nhận biết biên (Margin-Aware Tier) | [PM] | 4 | 4 | 3 | 1 | 3 | **3.25** | E14 (sau E08/E09). |
| B-06 | Lật pattern attention dưới lượng tử trọng số | [HYP] | 4 | 3 | 4 | 1 | 4 | **3.25** | E12 (phân tích phụ). |
| D-02 | Tương quan lỗi giữa các mẫu của mô hình lượng tử | [HYP] | 3 | 3 | 5 | 1 | 4 | **3.15** | E18 (pha 1). |
| A-03 | Tier trong cơ sở riêng của G (G-eigenbasis tiering) | [PM] | 4 | 3 | 3 | 2 | 3 | **3.10** | E13 (8B, v/o và residual). |
| A-05 | Tier như một lớp phân bổ trên backend mạnh | [PM] | 2 | 5 | 3 | 2 | 2 | **3.05** | E20. |
| C-03 | Bộ lượng tử K thiên lệch (co, clip) tối thiểu rủi ro đuôi | [PRE] D-KTAIL + [PM] | 2 | 2 | 5 | 3 | 5 | **3.05** | E11. |
| C-05 | Sink chung cho trọng số và KV | [PM] | 2 | 2 | 5 | 3 | 5 | **3.05** | E06. |
| F-03 | Chuẩn sổ byte trung thực (benchmark) | [PM] (đóng góp cộng đồng) | 2 | 2 | 5 | 3 | 5 | **3.05** | Gộp trong E20. |
| G-02 | RMT: dự đoán lợi của tier từ phổ (không cần dữ liệu) | [SPEC] | 3 | 2 | 5 | 1 | 5 | **3.00** | Phân tích trên dữ liệu V10–V14 (CPU). |
| A-08 | Act-order theo lớp dựa trên D–R đo được | [PM] | 1 | 2 | 5 | 4 | 5 | **2.95** | E19. |
| D-04 | Lạm phát token như hiện tượng biên | [HYP] | 3 | 2 | 4 | 1 | 5 | **2.85** | E08 (phân tích phụ). |
| C-06 | Lịch độ chính xác K theo độ dài (log-length precision schedule) | [PM] | 3 | 3 | 3 | 1 | 4 | **2.85** | E12 (pha 2). |
| A-09 | Độ lệch Fisher sau AWQ (N15) và bất biến phép biến đổi | [HYP] | 1 | 2 | 5 | 3 | 5 | **2.80** | E17. |
| E-01 | Độ bền của delta RL dưới lượng tử (thu hẹp) | [HYP]; cơ chế đã bị scoop | 2 | 3 | 4 | 1 | 4 | **2.75** | E21 (thấp ưu tiên). |
| A-06 | Tier định dạng gốc trên Blackwell: {NVFP4, MXFP6, MXFP8} | [PM] | 3 | 4 | 2 | 1 | 2 | **2.70** | E16. |
| C-04 | Lượng tử K theo metric query (GPTQ dọc kênh với H = E[qqᵀ]) | [PM] | 1 | 2 | 5 | 2 | 5 | **2.65** | D-KTAIL [PRE]: ΔNLL K2 +0,292 so với per-channel +0,459 (−36%); K3 +0,036 so với +0,052 (−31%). Chỉ dùng làm baseline mạnh trong E11/E12. |
| H-01 | MoE: tier theo expert × biên router | [PM] | 2 | 4 | 3 | 1 | 2 | **2.60** | E22 (mở rộng). |
| D-03 | Agent dài hạn: vượt biên ở token gọi công cụ và tích luỹ lỗi | [SPEC] | 3 | 3 | 2 | 1 | 3 | **2.55** | Hoãn (sau E10). |
| G-03 | Bảo vệ lỗi không đồng đều (UEP) — khung mã hoá kênh | [SPEC] | 2 | 1 | 5 | 1 | 5 | **2.45** | Viết (không thí nghiệm). |
| G-01 | Lý thuyết điều khiển: bù sai số tại lớp có độ lợi cao nhất | [SPEC] | 3 | 2 | 3 | 1 | 3 | **2.40** | Hoãn. |
| F-01 | Kernel GEMM tier cho M ≥ 8 (tensor core) | [PM] | 1 | 3 | 3 | 2 | 3 | **2.35** | E15. |
| A-11 | Độ nhạy không cần dữ liệu từ Adam v̂ | [SPEC] | 3 | 2 | 1 | 1 | 4 | **2.25** | (Không lên lịch — chỉ nếu có OLMo state.) |
| E-02 | Tier trung thành delta (bit theo SNR delta) | [PM] | 2 | 2 | 3 | 1 | 3 | **2.15** | Chỉ nếu E21 dương. |
| F-02 | W4A4 mix NVFP4/MXFP6/MXFP8 theo output-Fisher | [PM] | 2 | 3 | 2 | 1 | 2 | **2.15** | E16. |
| H-02 | VLM: Fisher theo modality | [SPEC] | 2 | 2 | 2 | 1 | 2 | **1.85** | Hoãn. |
| H-03 | Diffusion: độ nhạy theo bước thời gian | [SPEC] | 1 | 2 | 2 | 1 | 2 | **1.60** | Ngoài phạm vi. |

## IV.2 Chi tiết từng ý tưởng

### A. Phân bổ bit và độ cong (dòng tier)

#### A-01 · KRONOS-2D: phân bổ 2-D theo trục phụ thuộc module  <span class='lab'>[PM] dựa trên [PRE] D-KFAC</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | KRONOS-2D: phân bổ 2-D theo trục phụ thuộc module |
| 2. Vấn đề | Tier đơn chỉ phân bổ theo hàng; SliM chỉ theo nhóm cột. Không ai chọn trục theo cấu trúc độ nhạy của từng loại module. |
| 3. Tầm quan trọng | 2-D đã thắng SliM 4/4 [VSF] nhưng chưa có lý do; nếu biết trục đúng thì giảm metadata và tăng lợi ở 3 bit. |
| 4. Nguyên nhân gốc | Gradient tại residual stream gần đẳng hướng ⇒ f_r của o_proj/down_proj phẳng (var log hàng 0,05); q_proj ngược lại (2,13). |
| 5. Insight | Độ nhạy phần tử có hạng 1 trong log (R² 0,965) ⇒ phân bổ trên lưới (hàng-tier × cột-tier) gần đủ; trục nào có phương sai thì cấp metadata cho trục đó. |
| 6. Giả thuyết (kiểm chứng được) | H-K1: lợi của 2-D so với tier đơn tập trung ở o/down (≥ 60% phần giảm proxy); H-K2: 2-D theo module bằng hoặc hơn 2-D đầy đủ ở cùng byte. |
| 7. Cơ chế / cách làm | Ước lượng α_r, β_c bằng hồi quy log hai chiều trên s_rc (hoặc proxy f_r·D-R + năng lượng cột); chọn trục/hạt theo tỉ số phương sai; Lagrangian trên lưới. |
| 8. Toán | min Σ_{r,c∈blk} e^{α_r+β_c} E_{blk}(b_blk) s.t. Σ bytes ≤ B; khi var β ≪ var α ⇒ quy về tier hàng; ngược lại tier cột (nhóm SliM). |
| 9. Khác biệt với prior art | SliM-LLM (nhóm cột, salience), WaterKron 2609.14706 (hàng+cột, entropy-coded), FIGFLEX (kênh×nhóm). Khác: định dạng cố định, sổ byte thật, chọn trục theo module có bằng chứng. |
| 10. Vì sao có thể thành công | Dữ liệu GPU đã cho thấy cột quan trọng (Qwen2.5-3B tier đơn thua SliM +0,32; 2-D sửa được). |
| 11. Điều kiện thất bại | Phân tích trên 0,6B không chuyển sang 8B/70B; GPTQ act-order trộn trục cột làm mất lợi. |
| 12. Thí nghiệm | E04 (đo D-KFAC trên GPU 3 họ), E05 (2-D theo module vs 2-D đầy đủ vs tier vs SliM ở cùng byte). |
| 13. Khả thi | Cao: tier_slim đã có trong qlab. |
| 14. Chi phí | khoảng 25 GPU-h. |
| 15. Giá trị nếu đúng | Lõi lý thuyết của bài chính: giải thích vì sao 2-D thắng. |
| 16. Giá trị nếu sai | Vẫn giữ tier_slim như phương pháp thực nghiệm; mất phần giải thích. |
| 17. Tiềm năng NeurIPS | Trung bình–cao (khi kết hợp A-02, A-03). |
| Liên kết | A-03, A-04, A-07, G-02 |

</div>

#### A-02 · Luật hoà vốn và tập bit trượt  <span class='lab'>[MATH] + [HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Luật hoà vốn và tập bit trượt |
| 2. Vấn đề | Tier không lợi ở 4 bit (N1); cách giải thích cũ ('rate cao') sai. |
| 3. Tầm quan trọng | Quyết định phạm vi claim; mở rộng tier lên W4 (vùng triển khai phổ biến nhất). |
| 4. Nguyên nhân gốc | Tập {2,3,4} không có chỗ phía trên 4 ⇒ ở ngân sách 4 bit chỉ có thể hạ bit. |
| 5. Insight | Lợi ích ∝ 4^{-b̄}·Γ(khoảng trống tập bit); dịch tập bit theo ngân sách ({3,4,5,6} cho W4) khôi phục Γ. |
| 6. Giả thuyết (kiểm chứng được) | H-BE1: với {3,4,5,6} ở W4, tỉ số proxy tier/uniform ≈ tỉ số ở W3 với {2,3,4}; H-BE2: ΔNLL W4 ≈ 1/4 ΔNLL W3. |
| 7. Cơ chế / cách làm | Đo đường D–R ở 3..6 bit; giải Lagrangian; so với {2,3,4}. |
| 8. Toán | §II.8: Δ ≈ −κ4^{-b̄}Γ(𝓑,b̄,{w}) + λ_ledger; Γ→0 khi b̄ chạm max 𝓑. |
| 9. Khác biệt với prior art | Waterfilling cổ điển; HRQMM-II nói rate thấp còn mở. Chưa thấy luật hoà vốn có kẹp. |
| 10. Vì sao có thể thành công | T3 cho thấy proxy rời rạc có kẹp dự đoán được lợi (ρ 0,60) còn dạng liên tục thì không. |
| 11. Điều kiện thất bại | Kernel cho 5/6 bit chậm ⇒ lợi lý thuyết không chuyển thành triển khai; nhiễu đánh giá lớn hơn −0,03. |
| 12. Thí nghiệm | E03 (CPU trên D–R đã lưu, rồi GPU 8B W4 với {3,4,5,6}). |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 6 GPU-h + CPU. |
| 15. Giá trị nếu đúng | Phạm vi bài mở rộng lên W4; luật dự đoán được trước khi chạy. |
| 16. Giá trị nếu sai | Chốt phạm vi 2–3 bit, có lý do cấu trúc rõ ràng. |
| 17. Tiềm năng NeurIPS | Trung bình (như một mục lý thuyết của bài chính). |
| Liên kết | A-01, G-04 |

</div>

#### A-03 · Tier trong cơ sở riêng của G (G-eigenbasis tiering)  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Tier trong cơ sở riêng của G (G-eigenbasis tiering) |
| 2. Vấn đề | T1 cross-row 0,32: các hàng tương tác qua G ngoài đường chéo; tier bỏ qua. |
| 3. Tầm quan trọng | Sửa giả định sai duy nhất đã đo được của lý thuyết tier. |
| 4. Nguyên nhân gốc | G = E[ggᵀ] không chéo trong cơ sở chuẩn của đầu ra. |
| 5. Insight | Quay đầu ra U_Gᵀ làm G chéo hoá chính xác; phép quay hấp thụ được ở v→o (theo head), ở residual (R1 toàn cục), không hấp thụ được ở gate/up. |
| 6. Giả thuyết (kiểm chứng được) | H-G1: tại các vị trí hấp thụ được, cross-row giảm < 0,1 và ΔNLL giảm thêm ≥ 0,02 ở W3. |
| 7. Cơ chế / cách làm | Ước lượng G theo head hoặc residual; U_G; W' = U_GᵀW (và hấp thụ U_G vào lớp sau); chạy tier trên W'. |
| 8. Toán | tr(GΔAΔᵀ) = Σ_r λ_r δ'_rᵀAδ'_r trong cơ sở U_G ⇒ mục tiêu tier đúng tuyệt đối dưới K-FAC. |
| 9. Khác biệt với prior art | SpinQuant/QuaRot quay để làm phẳng outlier (mục tiêu khác); KFAC-based pruning (Eigen-damage). Chưa thấy quay theo G để phân bổ bit. |
| 10. Vì sao có thể thành công | Rotation giữ f-dispersion (T4), nên phép quay đúng cơ sở có thể *tăng* phân tán có ích. |
| 11. Điều kiện thất bại | Quay theo G làm phẳng hàng ⇒ ít phân tán hơn; hoặc G không ổn định giữa miền calibration. |
| 12. Thí nghiệm | E13 (8B, v/o và residual). |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 15 GPU-h. |
| 15. Giá trị nếu đúng | Lý thuyết tier trở thành 'đúng tuyệt đối dưới K-FAC'. |
| 16. Giá trị nếu sai | Ghi rõ giới hạn G-chéo; không ảnh hưởng claim chính. |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | A-01, G-02 |

</div>

#### A-04 · Độ nhạy hạng-1-log ước lượng (thay K-FAC plug-in)  <span class='lab'>[PM] dựa trên [PRE]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Độ nhạy hạng-1-log ước lượng (thay K-FAC plug-in) |
| 2. Vấn đề | K-FAC plug-in f_r a_c sai 4–7× ở k/v (D-KFAC). |
| 3. Tầm quan trọng | Dùng cho mọi phương pháp phân bổ ở hạt phần tử/nhóm. |
| 4. Nguyên nhân gốc | g_t và x_t tương quan theo token (sink). |
| 5. Insight | Hồi quy log s_rc = α_r + β_c trên Fisher chéo chính xác (một backward) cho hệ số đúng, chi phí bằng 1 lần Fisher. |
| 6. Giả thuyết (kiểm chứng được) | H-R1: thay plug-in bằng hạng-1-log ước lượng cải thiện Jaccard top-12% (0,33 → ≥ 0,8 ở v_proj) và ΔNLL ở k/v. |
| 7. Cơ chế / cách làm | Tích luỹ s_rc (m×n) qua hook backward; ALS 2 chiều. |
| 8. Toán | min Σ (log s_rc − α_r − β_c)² ⇒ α, β là trung bình hàng/cột của log s. |
| 9. Khác biệt với prior art | SqueezeLLM (Fisher chéo phần tử); K-FAC. Hồi quy hạng-1-log chưa thấy. |
| 10. Vì sao có thể thành công | R² 0,965 đo được. |
| 11. Điều kiện thất bại | Bộ nhớ m×n fp32 cho 70B (cần tích luỹ theo khối); lợi nhỏ nếu k/v ít ảnh hưởng. |
| 12. Thí nghiệm | E04. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 5 GPU-h. |
| 15. Giá trị nếu đúng | Ước lượng độ nhạy chuẩn cho A-01. |
| 16. Giá trị nếu sai | Giữ f_r (hàng) như hiện tại. |
| 17. Tiềm năng NeurIPS | Thấp (thành phần). |
| Liên kết | A-01, A-07 |

</div>

#### A-05 · Tier như một lớp phân bổ trên backend mạnh  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Tier như một lớp phân bổ trên backend mạnh |
| 2. Vấn đề | Ở 2 bit, mức tuyệt đối của tier+GPTQ kém xa TesseraQ/D²Quant/FIGFLEX/WaterSIC; reviewer sẽ hỏi 'vì sao không dùng backend mạnh'. |
| 3. Tầm quan trọng | Bắt buộc cho tính thuyết phục; quyết định định vị bài. |
| 4. Nguyên nhân gốc | GPTQ là backend làm tròn yếu ở 2 bit. |
| 5. Insight | Phân bổ bit (ai được bao nhiêu bit) trực giao với cách làm tròn (làm tròn thế nào); đã thấy trực giao với rotation/AWQ. |
| 6. Giả thuyết (kiểm chứng được) | H-S1: tier cộng thêm được trên một backend tái tạo theo block (OmniQuant/TesseraQ-lite) ở W3g128: ΔNLL < 0 có ý nghĩa ở ≥ 3/4 mô hình. |
| 7. Cơ chế / cách làm | D–R đo bằng chính backend (hoặc GPTQ làm proxy rẻ) ⇒ phân bổ ⇒ chạy backend với bit theo hàng. |
| 8. Toán | Như tier, thay E_r(b) bằng sai số của backend. |
| 9. Khác biệt với prior art | Chưa thấy kết hợp có kiểm soát cùng byte. |
| 10. Vì sao có thể thành công | Trực giao đã đứng vững qua 3 nền (V13). |
| 11. Điều kiện thất bại | Backend tái tạo đã tự 'phân bổ' ngầm (scale học được) ⇒ lợi biến mất. |
| 12. Thí nghiệm | E20. |
| 13. Khả thi | Trung bình (cần cài backend; TesseraQ có code). |
| 14. Chi phí | khoảng 40 GPU-h. |
| 15. Giá trị nếu đúng | Bài chính đứng vững trước câu hỏi SOTA. |
| 16. Giá trị nếu sai | Phải giới hạn claim: 'tier cải thiện các backend kiểu GPTQ'; giảm mạnh tiềm năng bài. |
| 17. Tiềm năng NeurIPS | Bắt buộc (không có thì khó qua). |
| Liên kết | A-01, F-01 |

</div>

#### A-06 · Tier định dạng gốc trên Blackwell: {NVFP4, MXFP6, MXFP8}  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Tier định dạng gốc trên Blackwell: {NVFP4, MXFP6, MXFP8} |
| 2. Vấn đề | Tier INT {2,3,4} không có MMA gốc ⇒ không tăng tốc prefill/batch; INT2 thoái hoá khi sinh (2611.21974). |
| 3. Tầm quan trọng | Biến phân bổ thành tốc độ thật trên phần cứng đang có (RTX PRO 6000 = SM120). |
| 4. Nguyên nhân gốc | Bit trộn INT buộc giải lượng tử; định dạng MX/NV có MMA block-scaled gốc. |
| 5. Insight | Tập tier = các định dạng MMA gốc; hoán vị cột thành K-slice đồng nhất định dạng ⇒ mỗi slice chạy MMA gốc. |
| 6. Giả thuyết (kiểm chứng được) | H-F1: ở ngân sách khoảng 5 bpw (W+A), phân bổ theo output-Fisher giữa NVFP4/MXFP6/MXFP8 giảm ΔNLL ≥ 30% so với NVFP4 đồng nhất cộng thêm byte tương đương, và chạy ≥ 1,5× FP16 ở M = 32. |
| 7. Cơ chế / cách làm | D–R theo định dạng; Lagrangian; kernel CUTLASS SM120 block-scaled theo slice. |
| 8. Toán | Như tier với C_ik = bytes(định dạng k). |
| 9. Khác biệt với prior art | MicroMix (MXFP4/6/8 theo ngưỡng activation, SM120), Beyond Bitwidth (module-level NVFP4/INT8). Khác: phân bổ theo output-Fisher tối ưu toàn cục. |
| 10. Vì sao có thể thành công | Phân tán f lớn (sd log f 2,3–4,4) nên phân bổ có chỗ. |
| 11. Điều kiện thất bại | Tier phải theo kênh *input* (K-slice) để MMA gốc chạy, mà f là theo hàng (output) ⇒ phải dùng trục cột (liên quan A-01). |
| 12. Thí nghiệm | E16. |
| 13. Khả thi | Trung bình–thấp (kernel). |
| 14. Chi phí | khoảng 30 GPU-h + công sức kernel. |
| 15. Giá trị nếu đúng | Đóng góp hệ thống mạnh, claim tốc độ thật. |
| 16. Giá trị nếu sai | Giữ tier INT cho decode. |
| 17. Tiềm năng NeurIPS | Trung bình–cao nếu có tốc độ thật. |
| Liên kết | A-01, F-01, F-02 |

</div>

#### A-07 · Phân bổ tách sink: bảo vệ KV của sink rồi hạ bit k/v  <span class='lab'>[PM] dựa trên [PRE] D-KTOK</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Phân bổ tách sink: bảo vệ KV của sink rồi hạ bit k/v |
| 2. Vấn đề | Fisher của k_proj/v_proj: 89–90% năng lượng nằm ở token 0 (sink) ⇒ tier đang cấp bit cho k/v chủ yếu để bảo vệ một token. |
| 3. Tầm quan trọng | Ở 70B, v_proj ≈ 4 bit trung bình — có thể là bit 'lãng phí'. |
| 4. Nguyên nhân gốc | Mọi query đều phụ thuộc k_0, v_0; gradient dồn vào sink. |
| 5. Insight | Lưu KV của sink ở FP16 (vài KB, IntactKV) ⇒ sai số W_k, W_v tại sink không còn ảnh hưởng ⇒ Fisher hiệu dụng của k/v giảm khoảng 10× ⇒ chuyển bit sang module khác. |
| 6. Giả thuyết (kiểm chứng được) | H-S2: với sink KV FP16, Fisher k/v (trừ token 0) giảm ≥ 5×; tier tái phân bổ cho ΔNLL thấp hơn ≥ 0,02 ở W3 8B cùng byte. |
| 7. Cơ chế / cách làm | Tính Fisher với mask loại token 0 cho k/v; chạy tier; suy luận với sink KV từ mô hình FP16 (precompute). |
| 8. Toán | f_r^{k/v} = Σ_{t≥1} g_tr²; ràng buộc byte không đổi; chi phí sink KV = 2·L·H_kv·d·16 bit (không đáng kể). |
| 9. Khác biệt với prior art | IntactKV (giữ KV pivot không lượng tử), PrefixQuant (prefix outlier tokens). Chưa thấy liên kết với *phân bổ bit trọng số*. |
| 10. Vì sao có thể thành công | Hiệu ứng lớn (89–90%), rõ ràng, rẻ để kiểm. |
| 11. Điều kiện thất bại | Sink không cố định (nhiều sink; sink theo đoạn trong ngữ cảnh dài) hoặc W_k/W_v vẫn nhạy ở các token khác. |
| 12. Thí nghiệm | E06 (CPU trước trên 0,6B/1,7B, rồi GPU 8B/70B). |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 10 GPU-h. |
| 15. Giá trị nếu đúng | Một phát hiện cơ chế mới, dễ minh hoạ, có lợi đo được. |
| 16. Giá trị nếu sai | Ghi nhận cấu trúc Fisher của k/v như một quan sát. |
| 17. Tiềm năng NeurIPS | Trung bình (thành phần mạnh cho bài chính). |
| Liên kết | A-01, A-04, C-05 |

</div>

#### A-08 · Act-order theo lớp dựa trên D–R đo được  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Act-order theo lớp dựa trên D–R đo được |
| 2. Vấn đề | SmolLM2 thua vì pipeline cố định act-order (N3); proxy mức lớp dự đoán sai chiều. |
| 3. Tầm quan trọng | Loại bỏ ngoại lệ duy nhất trong 7 họ. |
| 4. Nguyên nhân gốc | Act-order đổi hướng sai số GPTQ (Babai); có hại cho vài mô hình. |
| 5. Insight | Coi {act, noact} như một chiều nữa của tập lựa chọn, với D–R đo được và output-Fisher; nhưng N3 cho thấy proxy lớp sai ⇒ cần đánh giá E2E nhỏ. |
| 6. Giả thuyết (kiểm chứng được) | H-AO: chọn act/noact theo mô hình bằng 1 lần đánh giá E2E nhỏ (64 cửa sổ) loại được thua ở SmolLM2 mà không mất lợi ở họ khác. |
| 7. Cơ chế / cách làm | Chạy tier ở cả hai chế độ, chọn theo NLL validation (tách khỏi tập test). |
| 8. Toán | — |
| 9. Khác biệt với prior art | GPTQ act-order heuristic; chưa thấy chọn có kiểm soát. |
| 10. Vì sao có thể thành công | Đã biết nguyên nhân. |
| 11. Điều kiện thất bại | Chọn trên validation overfit. |
| 12. Thí nghiệm | E19. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 4 GPU-h. |
| 15. Giá trị nếu đúng | Không còn ô thua. |
| 16. Giá trị nếu sai | Báo cáo như giới hạn. |
| 17. Tiềm năng NeurIPS | Thấp (vệ sinh). |
| Liên kết | A-05 |

</div>

#### A-09 · Độ lệch Fisher sau AWQ (N15) và bất biến phép biến đổi  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Độ lệch Fisher sau AWQ (N15) và bất biến phép biến đổi |
| 2. Vấn đề | Fisher 70B sau AWQ lệch trung vị 0,50 (max 11,2) dù kỳ vọng gần như bằng; cặp AWQ-RTN 70B thua trên C4. |
| 3. Tầm quan trọng | Có thể là lỗi pipeline (offload + phát lại AWQ) ⇒ ảnh hưởng độ tin cậy kết quả 70B. |
| 4. Nguyên nhân gốc | Clipping AWQ thay đổi hàm, hoặc lỗi. |
| 5. Insight | Fisher theo hàng phải biến đổi đúng theo s² (scale AWQ) — kiểm tra đẳng thức này là phép kiểm tra đơn vị. |
| 6. Giả thuyết (kiểm chứng được) | H-AW: sau hiệu chỉnh theo s², độ lệch còn < 5% nếu không có clipping; phần còn lại do clipping. |
| 7. Cơ chế / cách làm | So Fisher trước/sau AWQ trên 8B (không offload) và 70B (offload); tắt clipping. |
| 8. Toán | y = (W diag(s)) (diag(s)^{-1} x) ⇒ f_r không đổi; c_r thay đổi. |
| 9. Khác biệt với prior art | — |
| 10. Vì sao có thể thành công | Kiểm tra rẻ, có câu trả lời nhị phân. |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | E17. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 6 GPU-h. |
| 15. Giá trị nếu đúng | Sửa lỗi hoặc giải thích; tăng độ tin cậy 70B. |
| 16. Giá trị nếu sai | Báo cáo như giới hạn. |
| 17. Tiềm năng NeurIPS | Thấp (vệ sinh, bắt buộc). |
| Liên kết | A-05 |

</div>

#### A-10 · Fisher cùng miền cho mô hình lập luận  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Fisher cùng miền cho mô hình lập luận |
| 2. Vấn đề | Tier chưa được đánh giá trên sinh dài; calibration C4 làm 54% câu trả lời bị cắt. |
| 3. Tầm quan trọng | Mô hình lập luận là đối tượng triển khai chính 2026–2027. |
| 4. Nguyên nhân gốc | Fisher và Hessian phụ thuộc miền; C4 không có cấu trúc 'trả lời + dừng'. |
| 5. Insight | Tính output-Fisher trên trace lập luận (tự sinh bởi mô hình FP) và Hessian GPTQ trên cùng dữ liệu. |
| 6. Giả thuyết (kiểm chứng được) | H-RS: tier (Fisher trên trace tự sinh) thắng GPTQ (cùng calibration) trên GSM8K/MATH-500 ở W3 cùng byte, ≥ 2 điểm, 3 seed. |
| 7. Cơ chế / cách làm | Calibration = trace FP16 tự sinh (như 2606.25519/SelfQuant); Fisher = gradient NLL của chính trace. |
| 8. Toán | — |
| 9. Khác biệt với prior art | SelfQuant, QWER, RECAP (calibration); chưa có phân bổ theo hàng trên trace. |
| 10. Vì sao có thể thành công | Calibration cùng miền đã cho 0,265 → 0,72 [VSF]. |
| 11. Điều kiện thất bại | Lợi của tier biến mất khi calibration đã đúng miền. |
| 12. Thí nghiệm | E07. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 40 GPU-h. |
| 15. Giá trị nếu đúng | Bài chính có claim lập luận. |
| 16. Giá trị nếu sai | Bài chính chỉ claim PPL/zero-shot; hạ kỳ vọng. |
| 17. Tiềm năng NeurIPS | Cao (lập luận là trọng tâm 2027). |
| Liên kết | B-01, B-05, D-01 |

</div>

#### A-11 · Độ nhạy không cần dữ liệu từ Adam v̂  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Độ nhạy không cần dữ liệu từ Adam v̂ |
| 2. Vấn đề | Fisher cần dữ liệu và backward. |
| 3. Tầm quan trọng | Tiện lợi. |
| 4. Nguyên nhân gốc | v̂ của Adam ≈ Fisher thực nghiệm chéo. |
| 5. Insight | Dùng v̂ (nếu có) thay cho f. |
| 6. Giả thuyết (kiểm chứng được) | H-AV: tương quan hạng giữa v̂ (theo hàng) và f_r ≥ 0,7. |
| 7. Cơ chế / cách làm | Cần checkpoint có optimizer state (OLMo). |
| 8. Toán | v̂ ≈ E[g_W²] = Σ_t g_tr² x_tc² (theo phần tử). |
| 9. Khác biệt với prior art | 2609.06557 dùng cho tỉa. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | Hầu như không có checkpoint công khai kèm optimizer state; v̂ phản ánh dữ liệu cuối. |
| 12. Thí nghiệm | (Không lên lịch — chỉ nếu có OLMo state.) |
| 13. Khả thi | Thấp. |
| 14. Chi phí | khoảng 3 GPU-h. |
| 15. Giá trị nếu đúng | Mục phụ. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp. |
| Liên kết | A-04 |

</div>

### B. Lý thuyết biên quyết định

#### B-01 · Bộ đếm vượt biên hợp nhất (Margin-Crossing Census, MCC)  <span class='lab'>[HYP] + [PM] (công cụ đo)</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Bộ đếm vượt biên hợp nhất (Margin-Crossing Census, MCC) |
| 2. Vấn đề | Mỗi loại lật (token, gate, router, attention) được nghiên cứu riêng; không ai đếm chung và so khả năng dự đoán với proxy bậc hai. |
| 3. Tầm quan trọng | Nếu MCC dự đoán thiệt hại lập luận tốt hơn KL/Fisher thì thay đổi cách đánh giá và phân bổ lượng tử. |
| 4. Nguyên nhân gốc | Méo hành vi là bậc một theo nhiễu, méo mục tiêu là bậc hai (Mệnh đề II.1). |
| 5. Insight | Đếm sự kiện m·m' < 0 tại 4 loại biên trên cùng một tập prompt bằng forward ghép (cùng prefix) FP vs Q. |
| 6. Giả thuyết (kiểm chứng được) | H-M1: trên ≥ 12 cấu hình (2–4 bit, 3 phương pháp, 2 mô hình), Spearman(MCC, Δacc lập luận) > Spearman(KL trung bình, Δacc) với khoảng cách ≥ 0,2 (bootstrap). |
| 7. Cơ chế / cách làm | Hook ghi biên: logit top-2, score attention top-2 mỗi head, dấu gate SwiGLU, router top-k; trên prefix FP (teacher forcing) ⇒ không bị nhiễu trôi. |
| 8. Toán | MCC = Σ_types w_type · #{(t,u): sign(m_tu) ≠ sign(m'_tu)}/N; w học bằng hồi quy tuyến tính trên các cấu hình huấn luyện, đánh giá trên cấu hình giữ lại. |
| 9. Khác biệt với prior art | Flips 2407.09141, DTM 2311.01544, 2608.06564 (shrinkage), 2604.19884 (gate), VSRAQ/EAQuant (router), 2611.12634 (bậc hai). Khác: hợp nhất + so sánh dự đoán + lật attention dưới lượng tử trọng số. |
| 10. Vì sao có thể thành công | 73–94% fork đầu tiên rơi vào top-20% entropy [PRE]; vách đá 2 bit [VSF]. |
| 11. Điều kiện thất bại | KL đã đủ (proxy bậc hai giải thích hết); hoặc các loại lật tương quan hoàn toàn với nhau ⇒ không có thông tin mới. |
| 12. Thí nghiệm | E08. |
| 13. Khả thi | Cao (chỉ forward). |
| 14. Chi phí | khoảng 20 GPU-h. |
| 15. Giá trị nếu đúng | Đóng góp khám phá chính của bài thứ hai; một thước đo mới cho cộng đồng. |
| 16. Giá trị nếu sai | Xác nhận proxy bậc hai đủ cho dự đoán ⇒ củng cố bài tier. |
| 17. Tiềm năng NeurIPS | Cao nếu đúng (lý thuyết + thước đo). |
| Liên kết | B-02, B-03, B-06, A-10 |

</div>

#### B-02 · Định luật vách đá: ln P_flip ∝ −4^b ở vị trí cam kết  <span class='lab'>[MATH] + [HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Định luật vách đá: ln P_flip ∝ −4^b ở vị trí cam kết |
| 2. Vấn đề | Vì sao 3 bit suy giảm còn 2 bit sụp? Chưa có lời giải thích định lượng. |
| 3. Tầm quan trọng | Dự đoán được bit tối thiểu an toàn cho từng mô hình/tác vụ trước khi chạy. |
| 4. Nguyên nhân gốc | Nhiễu ∝ 2^{-b}, biên ở vị trí cam kết lớn nhưng hữu hạn; xác suất lật là Φ(−m/σ). |
| 5. Insight | Đo mật độ biên p_m(·) và thang nhiễu σ(b) (ở 4 bit, rẻ) ⇒ ngoại suy P_flip ở 3, 2 bit. |
| 6. Giả thuyết (kiểm chứng được) | H-M2a: hồi quy log(−ln P_flip) theo b cho độ dốc ≈ ln 4 (khoảng tin cậy chứa 1,39) trên các vị trí biên lớn; H-M2b: dự đoán từ 4 bit sai < 2× ở 3 bit. |
| 7. Cơ chế / cách làm | RTN/GPTQ ở b ∈ {2; 2,5; 3; 3,5; 4; 5} (bit phân số qua tier); đo σ(b) = sd(z' − c z) theo vị trí. |
| 8. Toán | §II.5.1: P = Φ(−(c m + β)/σ); σ = σ_0 2^{-b}. |
| 9. Khác biệt với prior art | 2608.06564 (c(b)), 2604.19884 (hai chế độ) — không có luật 4^b. |
| 10. Vì sao có thể thành công | Mô hình đơn giản, dự đoán sắc, dễ bác bỏ. |
| 11. Điều kiện thất bại | σ không theo 2^{-b} (lan truyền phi tuyến, c(b) sụp trước) ⇒ luật dạng khác. |
| 12. Thí nghiệm | E09. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 10 GPU-h. |
| 15. Giá trị nếu đúng | Một 'định luật' kiểu scaling-law cho lượng tử. |
| 16. Giá trị nếu sai | Bác bỏ mô hình Gauss ⇒ đo đuôi thực. |
| 17. Tiềm năng NeurIPS | Cao (nếu khớp trên nhiều họ). |
| Liên kết | B-01, B-03, C-02 |

</div>

#### B-03 · Luật độ dài N*(b) cho chuỗi lập luận  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Luật độ dài N*(b) cho chuỗi lập luận |
| 2. Vấn đề | Lượng tử hại lập luận dài nhiều hơn ngắn (2504.04823); chưa có luật định lượng. |
| 3. Tầm quan trọng | Cho phép chọn bit theo độ dài lập luận dự kiến (TTS, agent). |
| 4. Nguyên nhân gốc | Xác suất thành công ≈ exp(−N ρ(b)). |
| 5. Insight | Dùng các bài toán có độ dài điều khiển được (số bước số học tổng hợp, GSM8K theo số bước) để đo ρ(b). |
| 6. Giả thuyết (kiểm chứng được) | H-M3: −ln(acc_Q/acc_FP) tuyến tính theo N (R² ≥ 0,8) ở mỗi b; ρ(b) giảm theo 4^b (ln ρ tuyến tính theo 4^b hoặc theo b — so mô hình). |
| 7. Cơ chế / cách làm | Tác vụ tổng hợp k-bước (cộng dồn, truy vết biến) với k = 2..64 + GSM8K chia theo số bước tham chiếu. |
| 8. Toán | P_succ(N,b) ≈ exp(−N ρ(b)), N* = 1/ρ. |
| 9. Khác biệt với prior art | 2504.04823 (thực nghiệm), 2606.00206. Chưa có luật. |
| 10. Vì sao có thể thành công | Dữ liệu FORQ V10 đã cho thấy cắt cụt khi chuỗi dài. |
| 11. Điều kiện thất bại | Lỗi không độc lập theo bước (tự sửa sai, 'wait') ⇒ không theo hàm mũ. |
| 12. Thí nghiệm | E10. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 25 GPU-h. |
| 15. Giá trị nếu đúng | Kết quả trung tâm cho bài khám phá. |
| 16. Giá trị nếu sai | Ghi nhận cơ chế tự sửa — vẫn là phát hiện. |
| 17. Tiềm năng NeurIPS | Cao. |
| Liên kết | B-02, C-02, D-03 |

</div>

#### B-04 · Phân bổ nhận biết biên (Margin-Aware Tier)  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Phân bổ nhận biết biên (Margin-Aware Tier) |
| 2. Vấn đề | Mục tiêu tier là bậc hai (½ f E); ở 2 bit thiệt hại do vượt biên. |
| 3. Tầm quan trọng | Có thể cứu chế độ 2 bit hoặc dịch vách đá. |
| 4. Nguyên nhân gốc | Hàm thiệt hại thực là Φ(−m/σ(b)), không phải σ². |
| 5. Insight | Thay f_r bằng 'rủi ro vượt biên' r_r(b) = E_t[φ(m_t/σ_t) · \|∂m_t/∂y_r\|] — trọng số phụ thuộc bit. |
| 6. Giả thuyết (kiểm chứng được) | H-M4: ở W2g64/W2.5, MA-Tier giảm tỉ lệ fork ≥ 20% và tăng độ chính xác GSM8K so với tier ở cùng byte; ở W3 không kém. |
| 7. Cơ chế / cách làm | Ước lượng σ_t(b) từ D–R + Jacobian; trọng số hàng mới; Lagrangian lặp (vì σ phụ thuộc phân bổ). |
| 8. Toán | min Σ_t Φ(−m_t/σ_t({b_r})) với σ_t² ≈ Σ_r (∂m_t/∂y_r)² E_r(b_r) ⇒ gradient theo E_r có trọng số φ(m_t/σ_t)·(∂m_t/∂y_r)². |
| 9. Khác biệt với prior art | FORQ (bậc hai), OnPTQ/FAIR-Calib (calibration theo quyết định). Chưa có phân bổ bit theo rủi ro vượt biên. |
| 10. Vì sao có thể thành công | Nếu B-01/B-02 đúng thì đây là hệ quả phương pháp tự nhiên. |
| 11. Điều kiện thất bại | Ước lượng σ_t kém; trọng số dồn vào vài token (như QWER bản đầu thất bại). |
| 12. Thí nghiệm | E14 (sau E08/E09). |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 30 GPU-h. |
| 15. Giá trị nếu đúng | Phương pháp từ lý thuyết — 'Hybrid' hoàn chỉnh. |
| 16. Giá trị nếu sai | Giữ phần lý thuyết là khám phá. |
| 17. Tiềm năng NeurIPS | Cao nếu thắng. |
| Liên kết | B-01, B-02, A-10 |

</div>

#### B-05 · Bảo vệ token cam kết (dừng, định dạng, đáp án)  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Bảo vệ token cam kết (dừng, định dạng, đáp án) |
| 2. Vấn đề | Calibration C4 làm 54% câu trả lời bị cắt (không dừng đúng). |
| 3. Tầm quan trọng | Lỗi định dạng/dừng là lỗi rẻ nhất để sửa. |
| 4. Nguyên nhân gốc | Biên của token dừng/định dạng có thể nhỏ và miền C4 không có chúng. |
| 5. Insight | Đo biên riêng tại token cam kết; bảo vệ bằng calibration có cấu trúc trả lời hoặc bằng hàng của lm_head liên quan. |
| 6. Giả thuyết (kiểm chứng được) | H-M5: tỉ lệ lật tại token dừng/định dạng cao hơn ≥ 3× so với token thường ở cùng biên trung bình. |
| 7. Cơ chế / cách làm | Gắn nhãn token cam kết (EOS, '\boxed', '####', số cuối); MCC theo loại. |
| 8. Toán | — |
| 9. Khác biệt với prior art | ReQAT (token entropy thấp), 2606.00206. |
| 10. Vì sao có thể thành công | Dữ liệu V10 sẵn có. |
| 11. Điều kiện thất bại | Lật ở token cam kết chỉ là hệ quả của lật trước đó. |
| 12. Thí nghiệm | E08 (phân tích phụ). |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 3 GPU-h. |
| 15. Giá trị nếu đúng | Mục cơ chế mạnh. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | B-01, A-10 |

</div>

#### B-06 · Lật pattern attention dưới lượng tử trọng số  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Lật pattern attention dưới lượng tử trọng số |
| 2. Vấn đề | Chưa có bài cô lập lật argmax attention do lượng tử *trọng số* (agent). |
| 3. Tầm quan trọng | Có thể là cơ chế ẩn của lỗi truy xuất trong ngữ cảnh dài khi chỉ lượng tử trọng số. |
| 4. Nguyên nhân gốc | Sai số q_proj/k_proj làm đổi score; head truy xuất có biên score nhỏ khi nhiều distractor. |
| 5. Insight | Đo top-1 key của head truy xuất (induction/retrieval heads) FP vs Q. |
| 6. Giả thuyết (kiểm chứng được) | H-M6: tỉ lệ lật attention ở head truy xuất tăng theo ln N và dự đoán lỗi NIAH tốt hơn ΔPPL. |
| 7. Cơ chế / cách làm | Xác định head truy xuất (như retrieval-head detection); đo top-1 lật; tương quan với lỗi NIAH. |
| 8. Toán | §II.5.3 với σ_s do lượng tử W_q, W_k. |
| 9. Khác biệt với prior art | Retrieval heads (Wu et al. 2024, cần đối chiếu mã); 2609.22101. |
| 10. Vì sao có thể thành công | Kết nối B và C. |
| 11. Điều kiện thất bại | Lật attention hiếm, lỗi chủ yếu do MLP. |
| 12. Thí nghiệm | E12 (phân tích phụ). |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 8 GPU-h. |
| 15. Giá trị nếu đúng | Phát hiện mới cụ thể. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình–cao. |
| Liên kết | B-01, C-02 |

</div>

#### B-07 · Ước lượng c(b) và σ(b) như bộ dự báo rẻ trước triển khai  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Ước lượng c(b) và σ(b) như bộ dự báo rẻ trước triển khai |
| 2. Vấn đề | Đánh giá lập luận dài tốn kém; cần dự báo rẻ. |
| 3. Tầm quan trọng | Công cụ thực dụng. |
| 4. Nguyên nhân gốc | c, σ đo được từ logit trên vài nghìn token teacher-forced. |
| 5. Insight | Kết hợp (c, σ, p_m) ⇒ dự đoán Δacc và N*. |
| 6. Giả thuyết (kiểm chứng được) | H-M7: dự báo từ 4k token sai số tuyệt đối < 3 điểm trên GSM8K cho ≥ 70% cấu hình. |
| 7. Cơ chế / cách làm | Hồi quy đơn giản, kiểm tra chéo giữa mô hình. |
| 8. Toán | Δacc ≈ 1 − exp(−N Σ_t h_t Φ(−(c m_t+β)/σ)). |
| 9. Khác biệt với prior art | 2608.06564 (AUC theo biên). |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | Phụ thuộc tác vụ mạnh. |
| 12. Thí nghiệm | E10 (phân tích). |
| 13. Khả thi | Cao. |
| 14. Chi phí | CPU. |
| 15. Giá trị nếu đúng | Công cụ phát hành. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | B-02, B-03 |

</div>

### C. KV cache và attention

#### C-01 · Đuôi sai số score: thước đo đúng cho lượng tử K  <span class='lab'>[VSF] cơ chế + [PRE] lẫn lộn + [PM] thước đo</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Đuôi sai số score: thước đo đúng cho lượng tử K |
| 2. Vấn đề | KV quantizer được so bằng MSE; sigma-delta K sụp dù sd score chỉ tăng 1,5–3×. |
| 3. Tầm quan trọng | Thước đo sai ⇒ chọn phương pháp sai. |
| 4. Nguyên nhân gốc | softmax khuếch đại sai số dương lớn theo hàm mũ. |
| 5. Insight | Báo cáo q99.9 và max dương của q·δk/√d theo vị trí, và TV của attention. |
| 6. Giả thuyết (kiểm chứng được) | H-C1 (đã chỉnh sau D-KTAIL): thứ hạng ΔNLL giữa các KV quantizer được dự đoán bởi TV/KL của attention tốt hơn MSE; đuôi score (p99.9) đúng cho quantizer không thiên lệch nhưng SAI cho quantizer thiên lệch (D-KTAIL K3: clip có sd/p99.9 thấp hơn per-channel nhưng TV 0,109 so với 0,088 và ΔNLL +0,075 so với +0,052). |
| 7. Cơ chế / cách làm | Thu thập trên 3 mô hình, 10 quantizer (tok, chan, KIVI, TurboQuant, E8 nếu có, sd, shrink...). |
| 8. Toán | §II.5.3; Pareto ⇒ max ~ N^{1/α}. |
| 9. Khác biệt với prior art | Jensen bias 2605.26266 (bậc hai), AATC (nhiễu trắng). Chưa thấy thước đo đuôi. |
| 10. Vì sao có thể thành công | Cơ chế đã xác minh [VSF] (KV_SD_MECHANISM). |
| 11. Điều kiện thất bại | MSE và đuôi tương quan quá mạnh giữa các quantizer thực tế. |
| 12. Thí nghiệm | E11. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 12 GPU-h. |
| 15. Giá trị nếu đúng | Khung đánh giá KV mới. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình (thành phần bài KV). |
| Liên kết | C-02, C-03 |

</div>

#### C-02 · Luật độ dài attention N*_attn(b) với distractor điều khiển  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Luật độ dài attention N*_attn(b) với distractor điều khiển |
| 2. Vấn đề | Lượng tử KV kéo vách đá độ dài vào trong, chưa có luật. |
| 3. Tầm quan trọng | Chọn bit KV theo độ dài ngữ cảnh. |
| 4. Nguyên nhân gốc | max của N nhiễu score ≈ σ_s√(2 ln N). |
| 5. Insight | Điều khiển số distractor N hiệu dụng (không phải độ dài thô — 2611.04169). |
| 6. Giả thuyết (kiểm chứng được) | H-C2: ln N*_attn tăng ≈ 4× mỗi bit K (từ 2 lên 3 lên 4) với quantizer Gauss-like; với quantizer đuôi nặng thì tăng chậm hơn. |
| 7. Cơ chế / cách làm | NIAH tổng hợp: kim + N distractor gần giống; quét N và bit K. |
| 8. Toán | N* = exp(Δ_s²/(2σ_s²(b))). |
| 9. Khác biệt với prior art | 2609.22101 (không lượng tử), poster NeurIPS'26 (thực nghiệm), Block-GTQ, E8 keys. |
| 10. Vì sao có thể thành công | Chẩn đoán D-KTAIL [PRE]: emax tăng theo vị trí. |
| 11. Điều kiện thất bại | int8 ≈ int4 (poster) ⇒ cơ chế khác (RoPE, sink); hoặc distractor không độc lập. |
| 12. Thí nghiệm | E12. |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 30 GPU-h (ngữ cảnh dài). |
| 15. Giá trị nếu đúng | Định luật định lượng đầu tiên bit → độ dài. |
| 16. Giá trị nếu sai | Phân xử poster: lượng tử không phải nguyên nhân chính. |
| 17. Tiềm năng NeurIPS | Cao. |
| Liên kết | B-02, B-06, C-01, C-06 |

</div>

#### C-03 · Bộ lượng tử K thiên lệch (co, clip) tối thiểu rủi ro đuôi  <span class='lab'>[PRE] D-KTAIL + [PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Bộ lượng tử K thiên lệch (co, clip) tối thiểu rủi ro đuôi |
| 2. Vấn đề | Quantizer không thiên lệch không tối ưu khi thiệt hại do đuôi. |
| 3. Tầm quan trọng | Cải thiện K 2 bit gần như miễn phí. |
| 4. Nguyên nhân gốc | Clip phạm vi giảm bước lượng tử cho phần lớn giá trị, chấp nhận lỗi lớn ở vài outlier. |
| 5. Insight | Chọn hệ số co theo đuôi score (không theo MSE). |
| 6. Giả thuyết (kiểm chứng được) | H-C3: hệ số co tối ưu phụ thuộc bit: có lợi ở K2 (D-KTAIL: +0,401 so với +0,459) nhưng có hại ở K3 (+0,075 so với +0,052) — đúng như đánh đổi bias–variance: khi phương sai nhỏ, bias chi phối. Cần co thích nghi theo bit. |
| 7. Cơ chế / cách làm | Tìm hệ số clip theo kênh tối thiểu p99.9 của score error trên calibration. |
| 8. Toán | min_ρ E[(q·e(ρ))_+^{p}] với p lớn (≈ đuôi). |
| 9. Khác biệt với prior art | KVQuant, AWQ clip (trọng số), 2605.26266. |
| 10. Vì sao có thể thành công | Đã có tín hiệu. |
| 11. Điều kiện thất bại | Chỉ đúng ở 0,6B. |
| 12. Thí nghiệm | E11. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 6 GPU-h. |
| 15. Giá trị nếu đúng | Thành phần phương pháp. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp–trung bình. |
| Liên kết | C-01, C-04 |

</div>

#### C-04 · Lượng tử K theo metric query (GPTQ dọc kênh với H = E[qqᵀ])  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Lượng tử K theo metric query (GPTQ dọc kênh với H = E[qqᵀ]) |
| 2. Vấn đề | Sai số K chỉ quan trọng theo hướng query. |
| 3. Tầm quan trọng | Giảm σ_s trực tiếp ⇒ tăng N*. |
| 4. Nguyên nhân gốc | Thiệt hại score = eᵀE[qqᵀ]e. |
| 5. Insight | Bù sai số dọc kênh của mỗi key dùng H query (ước lượng offline). |
| 6. Giả thuyết (kiểm chứng được) | H-C4: giảm sd và đuôi score ≥ 25% so với per-channel ở K2, ΔNLL giảm. |
| 7. Cơ chế / cách làm | Như GPTQ, cột = kênh, hàng = token. |
| 8. Toán | min Σ_t e_tᵀ H_q e_t. |
| 9. Khác biệt với prior art | **SQuat 2503.24358** (sai số trực giao với không gian con query) — rất gần. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | SQuat đã làm; lợi nhỏ. |
| 12. Thí nghiệm | D-KTAIL [PRE]: ΔNLL K2 +0,292 so với per-channel +0,459 (−36%); K3 +0,036 so với +0,052 (−31%). Chỉ dùng làm baseline mạnh trong E11/E12. |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 4 GPU-h. |
| 15. Giá trị nếu đúng | Baseline mạnh cho C-01/C-02. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp (đã có SQuat). |
| Liên kết | C-03 |

</div>

#### C-05 · Sink chung cho trọng số và KV  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Sink chung cho trọng số và KV |
| 2. Vấn đề | Sink chi phối cả Fisher của W_k/W_v (D-KTOK) lẫn độ nhạy KV. |
| 3. Tầm quan trọng | Một cơ chế, hai hệ quả. |
| 4. Nguyên nhân gốc | Mọi query attend vào sink. |
| 5. Insight | Một bộ sink FP16 (precompute) giải phóng bit cho cả W_k/W_v (A-07) và KV. |
| 6. Giả thuyết (kiểm chứng được) | H-C5: với sink FP16, K2 per-channel giảm ΔNLL ≥ 30% (theo IntactKV) và tier tái phân bổ được bit k/v. |
| 7. Cơ chế / cách làm | Kết hợp A-07 + IntactKV. |
| 8. Toán | — |
| 9. Khác biệt với prior art | IntactKV. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | E06. |
| 13. Khả thi | Cao. |
| 14. Chi phí | gộp trong E06. |
| 15. Giá trị nếu đúng | Câu chuyện thống nhất. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp (thành phần). |
| Liên kết | A-07 |

</div>

#### C-06 · Lịch độ chính xác K theo độ dài (log-length precision schedule)  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Lịch độ chính xác K theo độ dài (log-length precision schedule) |
| 2. Vấn đề | Bit KV cố định bất kể độ dài. |
| 3. Tầm quan trọng | Tối ưu bộ nhớ ngữ cảnh dài. |
| 4. Nguyên nhân gốc | Cần σ_s(b) √(2 ln N) < Δ_s ⇒ b tối thiểu tăng theo log log N. |
| 5. Insight | Tăng bit K khi N vượt ngưỡng N*(b). |
| 6. Giả thuyết (kiểm chứng được) | H-C6: lịch 2→3→4 bit theo N giữ NIAH ≥ 95% với bộ nhớ thấp hơn K4 đồng nhất ≥ 25%. |
| 7. Cơ chế / cách làm | Từ C-02. |
| 8. Toán | b*(N) = ½ log₂(2σ_0² ln N / Δ_s²). |
| 9. Khác biệt với prior art | Block-GTQ (theo block RoPE), Merrill–Sabharwal (log precision). |
| 10. Vì sao có thể thành công | Hệ quả trực tiếp của C-02. |
| 11. Điều kiện thất bại | C-02 sai. |
| 12. Thí nghiệm | E12 (pha 2). |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 10 GPU-h. |
| 15. Giá trị nếu đúng | Phương pháp có lý thuyết. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | C-02 |

</div>

### D. Lập luận, test-time scaling, agent

#### D-01 · Trần test-time scaling do bias làm tròn tất định; dither theo mẫu  <span class='lab'>[SPEC] (phần lớn NOVEL)</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Trần test-time scaling do bias làm tròn tất định; dither theo mẫu |
| 2. Vấn đề | Majority vote/best-of-N với mô hình lượng tử có thể bão hoà thấp hơn vì mọi mẫu chia sẻ cùng một sai số làm tròn. |
| 3. Tầm quan trọng | TTS là cách chính để tăng chất lượng lập luận khi triển khai; nếu lượng tử đặt trần thì cần biết. |
| 4. Nguyên nhân gốc | Lỗi tương quan giữa mẫu: thành phần bias chung không bị trung bình hoá bởi bỏ phiếu. |
| 5. Insight | Làm tròn ngẫu nhiên có hạt giống khác nhau cho mỗi mẫu (hoặc K bản sao) biến bias chung thành nhiễu độc lập. |
| 6. Giả thuyết (kiểm chứng được) | H-T1: acc_maj@N của bản lượng tử bão hoà thấp hơn FP16 với khoảng cách không giảm khi N ≥ 16; dither K = 4 bản giảm khoảng cách ≥ 30% ở N = 64. |
| 7. Cơ chế / cách làm | K bản lượng tử với seed làm tròn ngẫu nhiên khác nhau (cùng byte mỗi bản), luân phiên theo mẫu. |
| 8. Toán | Với p_i = p̄ + bias + ε_i: acc_maj(N→∞) = 1[p̄ + bias > ½] ⇒ trần; dither: bias_k ~ i.i.d. ⇒ trung bình bias → 0. |
| 9. Khác biệt với prior art | Ex Uno Pluria (phân loại), mixed-precision voting. Chưa có cho TTS lập luận. |
| 10. Vì sao có thể thành công | Lý thuyết đơn giản, kiểm rẻ. |
| 11. Điều kiện thất bại | Bias chung nhỏ so với phương sai lấy mẫu; dither làm giảm acc mỗi mẫu nhiều hơn lợi đa dạng. |
| 12. Thí nghiệm | E18. |
| 13. Khả thi | Trung bình (bộ nhớ K bản: dùng mô hình nhỏ hoặc requantize on-the-fly). |
| 14. Chi phí | khoảng 30 GPU-h. |
| 15. Giá trị nếu đúng | Phát hiện mới, dễ kể chuyện. |
| 16. Giá trị nếu sai | Xác nhận TTS bù được lượng tử — cũng hữu ích. |
| 17. Tiềm năng NeurIPS | Trung bình–cao. |
| Liên kết | B-03, D-02 |

</div>

#### D-02 · Tương quan lỗi giữa các mẫu của mô hình lượng tử  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Tương quan lỗi giữa các mẫu của mô hình lượng tử |
| 2. Vấn đề | Chưa đo tương quan lỗi theo câu hỏi giữa FP và Q. |
| 3. Tầm quan trọng | Điều kiện cần cho D-01. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | So phân phối p_i (xác suất đúng mỗi câu) FP vs Q. |
| 6. Giả thuyết (kiểm chứng được) | H-T2: phần lớn mất mát của Q nằm ở các câu có p_i giảm đồng loạt (bias) chứ không ở phương sai. |
| 7. Cơ chế / cách làm | 64 mẫu/câu, GSM8K/MATH-500. |
| 8. Toán | Phân rã Δacc = E[Δp_i] và phân phối Δp_i. |
| 9. Khác biệt với prior art | 2502.11027. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | E18 (pha 1). |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 10 GPU-h. |
| 15. Giá trị nếu đúng | Mở đường D-01. |
| 16. Giá trị nếu sai | Hạ D-01. |
| 17. Tiềm năng NeurIPS | Thấp (thành phần). |
| Liên kết | D-01 |

</div>

#### D-03 · Agent dài hạn: vượt biên ở token gọi công cụ và tích luỹ lỗi  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Agent dài hạn: vượt biên ở token gọi công cụ và tích luỹ lỗi |
| 2. Vấn đề | Agent nhiều bước nhạy với lỗi định dạng gọi công cụ. |
| 3. Tầm quan trọng | Triển khai agent trên thiết bị. |
| 4. Nguyên nhân gốc | Mỗi lần gọi công cụ là một vị trí cam kết. |
| 5. Insight | Áp dụng B-03 cho số bước agent. |
| 6. Giả thuyết (kiểm chứng được) | H-T3: tỉ lệ thành công tác vụ agent giảm theo exp(−N_tool ρ(b)). |
| 7. Cơ chế / cách làm | Benchmark agent nhỏ (tool-use tổng hợp). |
| 8. Toán | Như B-03. |
| 9. Khác biệt với prior art | Ít. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | Benchmark agent nhiễu lớn. |
| 12. Thí nghiệm | Hoãn (sau E10). |
| 13. Khả thi | Thấp–trung bình. |
| 14. Chi phí | khoảng 20 GPU-h. |
| 15. Giá trị nếu đúng | Mở rộng sang agent. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | B-03 |

</div>

#### D-04 · Lạm phát token như hiện tượng biên  <span class='lab'>[HYP]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Lạm phát token như hiện tượng biên |
| 2. Vấn đề | Mô hình lượng tử suy nghĩ dài hơn (2606.25519, 2606.00206). |
| 3. Tầm quan trọng | Chi phí suy luận ẩn. |
| 4. Nguyên nhân gốc | Biên giữa 'kết luận' và 'wait' nhỏ ⇒ lật sang 'wait' thường xuyên. |
| 5. Insight | Đo biên tại vị trí kết luận. |
| 6. Giả thuyết (kiểm chứng được) | H-T4: tỉ lệ lật 'kết luận→wait' giải thích ≥ 50% lạm phát độ dài. |
| 7. Cơ chế / cách làm | MCC tại token kết luận. |
| 8. Toán | — |
| 9. Khác biệt với prior art | 2606.25519, 2606.00206. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | E08 (phân tích phụ). |
| 13. Khả thi | Cao. |
| 14. Chi phí | gộp. |
| 15. Giá trị nếu đúng | Giải thích cơ chế cho hiện tượng đã biết. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp–trung bình. |
| Liên kết | B-01, B-05 |

</div>

### E. Hậu huấn luyện (delta)

#### E-01 · Độ bền của delta RL dưới lượng tử (thu hẹp)  <span class='lab'>[HYP]; cơ chế đã bị scoop</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Độ bền của delta RL dưới lượng tử (thu hẹp) |
| 2. Vấn đề | Thiếu đo hệ thống tỉ lệ delta RL vs SFT sống sót ở INT3/4/NVFP4 và hồi quy hành vi về base. |
| 3. Tầm quan trọng | Nhiều mô hình phát hành là RL trên base; lượng tử có thể xoá phần RL. |
| 4. Nguyên nhân gốc | \|δ\| ≪ Δ (bước lượng tử) ⇒ Q(w+δ) ≈ Q(w). |
| 5. Insight | Đo SNR từng trọng số \|δ\|/Δ và SNR chức năng √(nδ/Δ); đo KL(Q(W_rl)‖W_base) vs KL(Q(W_rl)‖W_rl). |
| 6. Giả thuyết (kiểm chứng được) | H-E1: ở W3, ≥ 50% lợi RL trên MATH-500 mất, nhiều hơn lợi SFT ở cùng bit. |
| 7. Cơ chế / cách làm | Cặp công khai: Qwen3-0.6B-Base vs Qwen3-0.6B; DeepSeek-R1-Distill-Qwen-1.5B vs DeepScaleR-1.5B-Preview. |
| 8. Toán | E[Q(w+δ) − Q(w)] = δ dưới dither; SNR = \|δ\|/Δ. |
| 9. Khác biệt với prior art | DAQ, 2611.32064, QuRL, Path Not Taken, QuantLRM, CAQ. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | RL delta không nhỏ hơn SFT delta. |
| 12. Thí nghiệm | E21 (thấp ưu tiên). |
| 13. Khả thi | Cao. |
| 14. Chi phí | khoảng 15 GPU-h. |
| 15. Giá trị nếu đúng | Mục phụ có giá trị. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp–trung bình (đông). |
| Liên kết | E-02 |

</div>

#### E-02 · Tier trung thành delta (bit theo SNR delta)  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Tier trung thành delta (bit theo SNR delta) |
| 2. Vấn đề | Phân bổ theo Fisher bỏ qua nơi RL thay đổi. |
| 3. Tầm quan trọng | Giữ lợi hậu huấn luyện. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Thêm số hạng λ‖Q(W)−W − (Q(W_base)−W_base)‖ hoặc trọng số hàng theo ‖δ_r‖/Δ_r. |
| 6. Giả thuyết (kiểm chứng được) | H-E2: tier-delta giữ ≥ 2 điểm MATH-500 hơn tier ở W3. |
| 7. Cơ chế / cách làm | — |
| 8. Toán | — |
| 9. Khác biệt với prior art | DAQ, QuantLRM. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Chỉ nếu E21 dương. |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 15 GPU-h. |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp. |
| Liên kết | E-01 |

</div>

### F. Phần cứng và định dạng

#### F-01 · Kernel GEMM tier cho M ≥ 8 (tensor core)  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Kernel GEMM tier cho M ≥ 8 (tensor core) |
| 2. Vấn đề | Tier chậm hơn uniform 6–18% ở M ≥ 8; chỉ ngang ở M = 1. |
| 3. Tầm quan trọng | Claim triển khai thực. |
| 4. Nguyên nhân gốc | Kernel hiện tại là GEMV-style; bit trộn theo hàng phá cấu trúc tile. |
| 5. Insight | Hoán vị hàng thành khối đồng nhất bit (đã làm cho mặt 2 bit), dùng MMA FP16 sau giải lượng tử theo khối. |
| 6. Giả thuyết (kiểm chứng được) | H-SP: tier ≤ 1,05× uniform ở M ∈ {8, 32} trên RTX và L4, E2E. |
| 7. Cơ chế / cách làm | Triton/CUTLASS; tile theo tier. |
| 8. Toán | — |
| 9. Khác biệt với prior art | Marlin, QServe, BitBLAS. |
| 10. Vì sao có thể thành công | Mặt 2 bit giữ thứ tự hàng đã gỡ 11% thời gian. |
| 11. Điều kiện thất bại | Phụ phí hoán vị đầu ra. |
| 12. Thí nghiệm | E15. |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 15 GPU-h + công sức. |
| 15. Giá trị nếu đúng | Claim tốc độ sạch. |
| 16. Giá trị nếu sai | Rút claim tốc độ ở batch. |
| 17. Tiềm năng NeurIPS | Bắt buộc cho phần hệ thống. |
| Liên kết | A-06 |

</div>

#### F-02 · W4A4 mix NVFP4/MXFP6/MXFP8 theo output-Fisher  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | W4A4 mix NVFP4/MXFP6/MXFP8 theo output-Fisher |
| 2. Vấn đề | W4A4 NVFP4 có sai số lớn; mix định dạng chưa tối ưu theo Fisher. |
| 3. Tầm quan trọng | Tốc độ prefill trên Blackwell. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Như A-06 nhưng cả activation. |
| 6. Giả thuyết (kiểm chứng được) | Gộp với A-06. |
| 7. Cơ chế / cách làm | — |
| 8. Toán | — |
| 9. Khác biệt với prior art | MicroMix. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | E16. |
| 13. Khả thi | Thấp–trung bình. |
| 14. Chi phí | gộp. |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | A-06 |

</div>

#### F-03 · Chuẩn sổ byte trung thực (benchmark)  <span class='lab'>[PM] (đóng góp cộng đồng)</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Chuẩn sổ byte trung thực (benchmark) |
| 2. Vấn đề | Nhiều bài so 'bit' bỏ qua metadata (scale, zero, chỉ số, bảng mã). |
| 3. Tầm quan trọng | So sánh công bằng. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Công bố công cụ đếm byte thật cho mọi phương pháp, và bảng lại các số 2 bit đã công bố dưới sổ byte này. |
| 6. Giả thuyết (kiểm chứng được) | — |
| 7. Cơ chế / cách làm | Script đọc checkpoint thực. |
| 8. Toán | — |
| 9. Khác biệt với prior art | — |
| 10. Vì sao có thể thành công | Dự án đã có sổ byte. |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Gộp trong E20. |
| 13. Khả thi | Cao. |
| 14. Chi phí | CPU. |
| 15. Giá trị nếu đúng | Tăng độ tin cậy. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp (phụ lục). |
| Liên kết | A-05 |

</div>

### G. Liên ngành (điều khiển, RMT, mã hoá, thông tin)

#### G-01 · Lý thuyết điều khiển: bù sai số tại lớp có độ lợi cao nhất  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Lý thuyết điều khiển: bù sai số tại lớp có độ lợi cao nhất |
| 2. Vấn đề | Bù sai số (LoRA, low-rank) được đặt đều. |
| 3. Tầm quan trọng | Ngân sách bù nhỏ. |
| 4. Nguyên nhân gốc | Độ lợi Jacobian theo độ sâu không đều (block cuối 4×). |
| 5. Insight | Coi nhiễu lượng tử là nhiễu loạn; đặt bộ bù hạng thấp ở nơi chuẩn H∞ của J_{ℓ→L} lớn. |
| 6. Giả thuyết (kiểm chứng được) | H-G2: đặt bù hạng r tại 10% lớp có độ lợi cao nhất cho ΔNLL tốt hơn đặt đều cùng tham số. |
| 7. Cơ chế / cách làm | Ước lượng độ lợi bằng CNRG. |
| 8. Toán | — |
| 9. Khác biệt với prior art | QLoRA-style compensators, CNRG. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Hoãn. |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 15 GPU-h. |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp–trung bình. |
| Liên kết | A-05 |

</div>

#### G-02 · RMT: dự đoán lợi của tier từ phổ (không cần dữ liệu)  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | RMT: dự đoán lợi của tier từ phổ (không cần dữ liệu) |
| 2. Vấn đề | Muốn biết trước mô hình nào lợi nhiều. |
| 3. Tầm quan trọng | Chọn mô hình/bit. |
| 4. Nguyên nhân gốc | sd log f phụ thuộc phổ đuôi nặng của trọng số. |
| 5. Insight | Dùng chỉ số đuôi (HT-SR) dự đoán sd log f và Γ. |
| 6. Giả thuyết (kiểm chứng được) | H-G3: tương quan hạng giữa chỉ số đuôi phổ và lợi tier ≥ 0,5 trên 20 (mô hình × bit). |
| 7. Cơ chế / cách làm | — |
| 8. Toán | — |
| 9. Khác biệt với prior art | WeightWatcher. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Phân tích trên dữ liệu V10–V14 (CPU). |
| 13. Khả thi | Cao. |
| 14. Chi phí | CPU. |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp. |
| Liên kết | A-01 |

</div>

#### G-03 · Bảo vệ lỗi không đồng đều (UEP) — khung mã hoá kênh  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Bảo vệ lỗi không đồng đều (UEP) — khung mã hoá kênh |
| 2. Vấn đề | Thiếu ngôn ngữ thống nhất cho 'cấp bit theo tầm quan trọng'. |
| 3. Tầm quan trọng | Định khung lý thuyết. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Lượng tử = kênh có rate; quyết định = ký hiệu cần bảo vệ; tier + biên = UEP. |
| 6. Giả thuyết (kiểm chứng được) | — |
| 7. Cơ chế / cách làm | — |
| 8. Toán | — |
| 9. Khác biệt với prior art | UEP cổ điển. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Viết (không thí nghiệm). |
| 13. Khả thi | Cao. |
| 14. Chi phí | 0. |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp. |
| Liên kết | B-04 |

</div>

#### G-04 · Rate–distortion tác vụ ở rate thấp với bảng chữ cái hữu hạn  <span class='lab'>[MATH]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Rate–distortion tác vụ ở rate thấp với bảng chữ cái hữu hạn |
| 2. Vấn đề | Lý thuyết rate thấp còn mở (Polyanskiy). |
| 3. Tầm quan trọng | Phần lý thuyết bài chính. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Với 𝓑 hữu hạn, bài toán phân bổ là knapsack nhiều lựa chọn; cận đối ngẫu chặt (T2) và khoảng trống Γ. |
| 6. Giả thuyết (kiểm chứng được) | — |
| 7. Cơ chế / cách làm | — |
| 8. Toán | Lagrangian đối ngẫu; tính lồi của bao D–R. |
| 9. Khác biệt với prior art | Waterfilling, BAQ. |
| 10. Vì sao có thể thành công | T2 đã đo. |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | E03. |
| 13. Khả thi | Cao. |
| 14. Chi phí | CPU. |
| 15. Giá trị nếu đúng | Mục lý thuyết. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình (thành phần). |
| Liên kết | A-02 |

</div>

### H. Kiến trúc khác (MoE, VLM, diffusion)

#### H-01 · MoE: tier theo expert × biên router  <span class='lab'>[PM]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | MoE: tier theo expert × biên router |
| 2. Vấn đề | Lượng tử MoE làm lật route (khoảng 31% thiệt hại qua route, 2608.11212). |
| 3. Tầm quan trọng | MoE là kiến trúc chủ đạo. |
| 4. Nguyên nhân gốc | Router có biên nhỏ. |
| 5. Insight | Phân bổ bit theo (tần suất route × output-Fisher), giữ router FP16, đo route flip. |
| 6. Giả thuyết (kiểm chứng được) | H-H1: tier trên Qwen3-30B-A3B ở W3 thắng GPTQ cùng byte và giảm route flip. |
| 7. Cơ chế / cách làm | Offload engine như 70B. |
| 8. Toán | — |
| 9. Khác biệt với prior art | VSRAQ, EAQuant, EAC-MoE. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | Bộ nhớ/chi phí. |
| 12. Thí nghiệm | E22 (mở rộng). |
| 13. Khả thi | Trung bình. |
| 14. Chi phí | khoảng 30 GPU-h. |
| 15. Giá trị nếu đúng | Tổng quát hoá kiến trúc. |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Trung bình. |
| Liên kết | B-01, A-01 |

</div>

#### H-02 · VLM: Fisher theo modality  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | VLM: Fisher theo modality |
| 2. Vấn đề | Token thị giác và văn bản nhạy khác nhau. |
| 3. Tầm quan trọng | VLM triển khai. |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Fisher tính riêng cho token ảnh và chữ. |
| 6. Giả thuyết (kiểm chứng được) | — |
| 7. Cơ chế / cách làm | — |
| 8. Toán | — |
| 9. Khác biệt với prior art | OnPTQ (MLLM). |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Hoãn. |
| 13. Khả thi | Thấp. |
| 14. Chi phí | — |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp. |
| Liên kết | A-10 |

</div>

#### H-03 · Diffusion: độ nhạy theo bước thời gian  <span class='lab'>[SPEC]</span>

<div class="idea">

| Trường | Nội dung |
|---|---|
| 1. Tên | Diffusion: độ nhạy theo bước thời gian |
| 2. Vấn đề | — |
| 3. Tầm quan trọng | — |
| 4. Nguyên nhân gốc | — |
| 5. Insight | Fisher phụ thuộc t. |
| 6. Giả thuyết (kiểm chứng được) | — |
| 7. Cơ chế / cách làm | — |
| 8. Toán | — |
| 9. Khác biệt với prior art | Q-Diffusion và hậu duệ. |
| 10. Vì sao có thể thành công | — |
| 11. Điều kiện thất bại | — |
| 12. Thí nghiệm | Ngoài phạm vi. |
| 13. Khả thi | Thấp. |
| 14. Chi phí | — |
| 15. Giá trị nếu đúng | — |
| 16. Giá trị nếu sai | — |
| 17. Tiềm năng NeurIPS | Thấp. |
| Liên kết | — |

</div>

## IV.3 Quan hệ giữa các ý tưởng

Các ý tưởng tạo thành bốn chuỗi phụ thuộc. Mũi tên "X → Y" nghĩa là kết quả của X quyết định Y có đáng làm hay không.

1. **Chuỗi Kronecker (bài chính).**
   - A-04 → A-01 → (A-06, A-03); A-07 ↔ C-05.
   - A-02 và G-04 là phần lý thuyết.
   - A-05, A-08, A-09 là phần vệ sinh bắt buộc.
2. **Chuỗi biên (bài khám phá).**
   - B-01 → B-02 → B-03 → B-04; phụ trợ là B-05, B-07, D-04.
   - B-06 là cầu nối sang chuỗi 3.
3. **Chuỗi attention.**
   - C-01 → C-02 → C-06; C-03 và C-04 là các quantizer đem so; B-06 là cầu.
4. **Chuỗi lập luận.**
   - A-10 cắt ngang chuỗi 1 và 2.
   - D-02 → D-01; B-03 → D-03.

Hai nút có độ trung tâm cao nhất là **A-01** (nối Kronecker, định dạng và sink) và **B-01** (nối biên, KV và lập luận).

**Ý tưởng loại hoặc hoãn**, kèm lý do:

| Ý tưởng | Quyết định | Lý do |
|---|---|---|
| A-11 | Hoãn | Hầu như không có checkpoint kèm optimizer state |
| H-02, H-03, D-03 | Hoãn | Ngoài ngân sách |
| G-03 | Chỉ dùng làm khung viết | — |
| C-04 | Chỉ làm baseline | SQuat đã phủ |
| E-02 | Phụ thuộc E-01 | — |
