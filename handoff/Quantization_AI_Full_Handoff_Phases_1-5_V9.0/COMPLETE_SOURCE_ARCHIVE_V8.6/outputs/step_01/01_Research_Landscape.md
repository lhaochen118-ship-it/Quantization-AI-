# Research Landscape | Quantization AI

**Step 01 · V4 · 05/12/2026 · Gate: CONDITIONAL**

## Executive summary

Khảo sát thực tế đã phát hiện sự chồng lấn đáng kể giữa các giả thuyết V3 và công trình công bố đến đầu tháng 12/2026. Đã sàng lọc 127 tiêu đề paper: 53 abstract hoặc trích đoạn abstract từ nguồn sơ cấp, 13 metadata sơ cấp, 61 chỉ ở cấp chỉ mục. Danh mục repo có 29 mục, 28 trang dự án/repository kiểm tra được, 1 URL seed chưa truy cập được. Không có full-text review hoàn chỉnh, không clone/pin code, không chạy GPU. 30 paper và 12 repo được đưa vào shortlist đọc sâu; chưa thực hiện Bước 2.

Kết luận chính: không dùng function-space objective, cross-layer interaction, temporal correlation hay critical-token weighting đơn lẻ làm claim novelty. Các cơ chế này đã có công trình cạnh tranh. Giữ A/C làm hàng đợi đọc sâu đồng ưu tiên; B cần điều kiện mạnh hơn vì overlap gần và yêu cầu instrumentation. Không chọn main candidate. Các nhận định chỉ là kết quả literature screening; không phải kết quả thí nghiệm của dự án.

## 1. Mục tiêu và phạm vi

Theo README, PROMPT, master plan 21 ngày, dossier và output contract V3: tìm landscape hiện tại, phân loại, xác minh metadata và nguồn, xác định closest works, phân biệt Qualcomm AI Research, VinAI và Residency; chuẩn bị đầu vào Bước 2. Phạm vi mặc định PTQ LLM, mở rộng QAT giá rẻ, activation, KV/state, reasoning, hardware, diffusion/vision và MoE nếu liên quan. Không khóa phương pháp trước khi có evidence; không chứng nhận novelty ở bước này.

## 2. Công việc thực tế và độ bao phủ

- Đọc gói V3, bao gồm kế hoạch Markdown/PDF, 30 giả thuyết, E01–E12, seeds, execution protocol, templates và state. Giữ nguyên bản gốc trong gói tích lũy.
- Tìm và đối chiếu exact-title, chủ đề, công trình gần đây trên arXiv, PMLR, ICLR, ACL Anthology, NeurIPS, ECCV và nguồn repo chính thức; bổ sung các anchor phương pháp lịch sử và tiêu đề từ chỉ mục.
- 127 paper: 53 abstract/excerpt (41,7%), 13 metadata (10,2%), 61 index-only (48,0%). 66/127 có trang sơ cấp riêng đã kiểm tra; không tính 61 index-only là paper đã đọc. Không có review full text hoàn chỉnh. Chi tiết từng hàng trong paper_database.csv.
- 29 repo: 28 trang kiểm tra được, 1 seed STaMP chưa truy cập được. 5 license label đã kiểm tra cụ thể (GPTQ, AWQ, SmoothQuant, QuaRot, KIVI); SpinQuant có file LICENSE nhưng chưa audit điều khoản. Không pin commit, không kiểm chứng khả năng reproduce.
- Search routes và hạn chế trong source_audit.md. Mọi ngày trong database là ngày/phiên bản hiển thị, có thể khác ngày xuất bản chính thức. Không phải systematic review toàn diện hay citation graph đầy đủ.

## 3. Kết quả nguồn sơ cấp có ảnh hưởng lớn

### A — Function & Geometry-Aware Quantization

**P001/P002/P007:** FPTQuant, Dissecting Quantization Error, WUSH (ICML 2026) đã làm rõ vai trò của phép biến đổi bảo toàn hàm, alignment/concentration và transform thích ứng. Không mặc định rotation hoặc functional subspace là đóng góp mới. [S1–S3]

**P010/P037/P038/P039:** TWLA mô hình hóa tương tác bậc hai giữa lớp liền kề; BoA/TurboBoA xét phụ thuộc attention, Qronos xử lý sai số từ các lớp đã lượng tử hóa. V3 A2 phải phân biệt interaction prediction với những cơ chế correction/bit allocation đã tồn tại. [S4–S6]

**P013 DRQ:** tác giả chỉ ra reconstruction loss thấp hơn không luôn đồng nghĩa chất lượng mô hình cao hơn. Claim kiểu “MSE không đủ” không còn là novelty độc lập. Cần đọc kỹ distributionally robust objective và chi phí để so với A3. [S7]

**P041 Where Compression Hurts:** dùng hướng sai số lượng tử hóa thực và logit Jacobian để phân tích sensitivity/interference; phạm vi CNN và DeiT-Tiny. First-order surrogate có giới hạn ở INT2; không suy ra hiệu quả trên LLM. Đây là threat trực tiếp cho A1/A2. [S8]

**P046/P044:** paper về hành vi sau lượng tử hóa kiểm tra sai số có norm tương tự nhưng cách sắp xếp khác; paper mixed precision Blackwell báo cáo non-additivity và độ nhạy phụ thuộc task. Không diễn giải là quy luật phổ quát. [S9–S10]

**Câu hỏi còn đáng khảo sát (chưa xác nhận gap):** liệu một estimator rẻ có dự báo tác động của các tổ hợp sai số rời rạc liên lớp trên model/domain chưa thấy tốt hơn baseline Hessian, FPT và reconstruction hay không? Nếu chỉ hơn MSE yếu nhưng không hơn closest work, loại bỏ claim.

### B — Temporal Error Structure & Recurrent State

P015/P019/P020/P021 đã nghiên cứu recurrent state lượng tử hóa, sai số tích lũy, writeback và hướng update. P021 cho thấy sai số có tính kết hợp do mất update; directional rounding là một cơ chế cạnh tranh trực tiếp. P017 khảo sát joint KV/state trong hybrid linear-attention; weak super-additivity chỉ được báo cáo trong setting của tác giả. Không ngoại suy sang mọi kiến trúc. [S11–S15]

B1/B2/B3 không được trình bày như vấn đề hoàn toàn mới. Hướng giữ lại cho đọc sâu: điều kiện thất bại hoặc tương tác đáng kể trên kiến trúc/độ dài khác; tách fixed input và free-running, kiểm soát effective bytes và metric nonlinearity. Nếu tương tác yếu hoặc correction không thắng cùng memory, không phát triển phương pháp coupling.

### C — Decision-Preserving Quantization

P014 Right On Q nghiên cứu phục hồi reasoning bằng self-generated trajectory/on-policy distillation. P040 LAQuant đưa lookahead vào QAT reasoning; P047 RSQ đặt trọng số token theo importance; P049 FAIR-Calib xử lý frontier instability cho diffusion LLM. P048 là nguồn metadata về token inflation; chưa đọc method đầy đủ. P046 là threat chung A/C. [S9, S16–S20]

Không lấy “quantize decisions rather than weights”, token trọng yếu, proxy PPL thất bại hoặc rollout divergence làm novelty tự thân. Câu hỏi để đọc sâu: hậu quả downstream của intervention có thêm thông tin ngoài margin, entropy, attention importance và on-policy loss ở cùng calibration tokens/compute hay không? Cần tránh tuning trên ground truth test, kiểm soát sampling và output token count. Không cần phụ thuộc dữ liệu riêng của user.

### D và các nhánh bổ trợ

P042 CHALICE tối ưu codes/scales hợp lệ phần cứng, P043 xét tương tác kỹ thuật giữa MXFP4/NVFP4, P044 về allocation thực tế, P045 curvature-aware scale, P016 closed-loop agent design. [S10, S21–S24] Không coi mixed precision, search hay FP4 legal constraint tự nó là contribution mới. D là ràng buộc triển khai. Diffusion có P011/P012 và P006 làm điểm tựa; MoE/VLM và world model chưa có coverage đủ sâu để chọn làm đề tài chính.

## 4. Bản đồ quyết định nghiên cứu (provisional)

A: ưu tiên đọc sâu cao; khả thi với frozen LLM, nhưng novelty risk rất cao. C: đồng ưu tiên cao; có ứng dụng reasoning/tool-use nhưng cần kiểm soát evaluator, sampling và compute. B: đọc có chọn lọc; độ trùng lặp cao, engineering risk lớn hơn. D: hỗ trợ A/B/C, không tự động trở thành đề tài thứ tư. Đây là phân bổ effort đọc tài liệu, không phải chấm điểm accept hoặc chọn main/backup.

Các hướng không tiếp tục dưới dạng claim độc lập: (1) thay MSE bằng task-aware quadratic loss; (2) chứng minh sai số có hướng; (3) cộng thêm interaction loss chung chung; (4) phân bổ KV/state chung; (5) weighted KL theo token; (6) tự động search cấu hình quantization. Không bác bỏ toàn bộ hypothesis hoặc tổ hợp của chúng: chỉ hạ mức novelty chưa kiểm chứng. Không chạy pilot ở bước này.

## 5. Qualcomm / VinAI / Residency

Qualcomm có chuỗi nghiên cứu liên quan từ equalization, AdaRound, FP8, QAT đến FPTQuant/CAT/STaMP; FastForward, AIMET và AI Hub là tooling cần kiểm tra. Nguồn P066 ECCV 2024 có lead affiliation VinAI, thuộc robustness; PhoGPT có ví dụ inference lượng tử hóa chứ không chứng minh thuật toán mới. Chưa xác minh được một paper quantization có đủ chuỗi bằng chứng paper + profile + thời gian Research Residency. Không gán attribution suy đoán. Xem qualcomm_research.md cho nguồn và điều kiện xác minh.

## 6. Output và khả năng chuyển giao

Các file bắt buộc: báo cáo này (PDF + Markdown), paper_database.csv, qualcomm_research.md, repository_database.csv, research_trends.md. Bổ sung source_audit.md, step02_paper_shortlist.csv (30), step02_repository_shortlist.csv (12), screening_summary.json. Tất cả đều ở outputs/step_01. 05_STATE cập nhật trạng thái; V3 state/README/PROMPT được lưu riêng; manifest SHA-256 và ZIP kiểm tra integrity. Database dạng CSV UTF-8 BOM theo contract, không cần XLSX.

## 7. Tài nguyên và gate

GPU: planned Step 1 = 0; actual = 0. Quota lý thuyết toàn dự án 30 × 30h = 900 GPU-hours/tuần, 2.700/3 tuần; reserve 20% theo V3. Chưa kiểm chứng provider, concurrency, reset, model/weights access; chưa cấp GPU. Không đo thời gian inference hoặc memory. Không tuyên bố đã chạy code.

**Gate: CONDITIONAL.** Đã tạo đủ deliverable bắt buộc, có shortlist và coverage audit; đạt mục tiêu số lượng sàng lọc nhưng không đạt mức xác minh metadata sơ cấp cho toàn bộ corpus. 61 title-only cần resolve; 2 bản metadata thiếu authors; DOI và nhiều code/license chưa kiểm tra. Không ghi Step 1 PASS vô điều kiện; completed_steps vẫn rỗng, current_step=1, next_action chờ user quyết định xác minh bổ sung hoặc cho phép chuyển Bước 2 có điều kiện. Không tự thực hiện Step 2. Không chọn topic trước Step 6.

## 8. Handoff — công việc khi được phép tiếp tục

Ưu tiên resolve 61 bản ghi index-only, đặc biệt P069/P071/P076/P078/P081/P083/P089/P093/P100/P117–P127; bổ sung authors/version/DOI nếu có; audit primary affiliation và residency; xác nhận chính xác official code cho P003; pin license/commit repo. Đọc sâu 30 paper và 12 repo theo shortlist khi user giao Step 2. Tập trung method, assumptions, metrics, baseline budget, ablation, code entrypoint và test. Nếu paper không có full text/code, đánh dấu missing, không thay bằng suy đoán. Chưa thực hiện novelty matrix Step 3, idea ranking Step 4 hay thực nghiệm Step 5.

## Sources — primary anchors

Các ID dưới đây khớp paper_database.csv. Tất cả 127 entry có URL discovery hoặc primary URL, không có nghĩa mọi entry đều là citation đủ điều kiện.

- S1 / P001: https://proceedings.mlr.press/v306/van-breugel26a.html
- S2 / P002: https://proceedings.mlr.press/v306/federici26a.html
- S3 / P007: https://proceedings.mlr.press/v306/chen26z.html
- S4 / P010: https://proceedings.mlr.press/v306/zhao26bi.html
- S5 / P037, P038: https://proceedings.mlr.press/v267/kim25j.html ; https://arxiv.org/abs/2602.04929
- S6 / P039: https://proceedings.iclr.cc/paper_files/paper/2026/hash/8d22a09f18d9fc85dcbe6f482e13e1d7-Abstract-Conference.html
- S7 / P013: https://arxiv.org/abs/2610.11226
- S8 / P041: https://arxiv.org/abs/2612.03270
- S9 / P046: https://arxiv.org/abs/2611.00665
- S10 / P044: https://arxiv.org/abs/2611.21974
- S11 / P015: https://arxiv.org/abs/2611.01864
- S12 / P019: https://arxiv.org/abs/2609.30950
- S13 / P020: https://arxiv.org/abs/2609.38169
- S14 / P021: https://arxiv.org/abs/2610.15709
- S15 / P017: https://arxiv.org/abs/2611.38968
- S16 / P014: https://arxiv.org/abs/2610.29378
- S17 / P040: https://arxiv.org/abs/2605.08755
- S18 / P047: https://arxiv.org/abs/2503.01820
- S19 / P049: https://arxiv.org/abs/2606.06547
- S20 / P048: https://aclanthology.org/2026.emnlp-main.2059/
- S21 / P042: https://arxiv.org/abs/2612.04850
- S22 / P043: https://arxiv.org/abs/2611.32873
- S23 / P045: https://arxiv.org/abs/2609.36654
- S24 / P016: https://arxiv.org/abs/2611.23388
