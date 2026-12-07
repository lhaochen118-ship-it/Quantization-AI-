# Qualcomm AI Research / VinAI / AI Residency — evidence brief

Ngày kiểm tra: 05/12/2026. Phân biệt tổ chức nghiên cứu, affiliation tại thời điểm công bố, tác giả từng tham gia residency, và sản phẩm deployment. Không suy ra danh tính resident từ tên tác giả, quốc tịch hoặc repository owner.

## 1. Qualcomm AI Research: hướng có liên hệ trực tiếp
- P001 FPTQuant, ICML 2026: biến đổi bảo toàn hàm tại attention; nguồn https://proceedings.mlr.press/v306/van-breugel26a.html và repository Qualcomm https://github.com/Qualcomm-AI-research/fptquant. Trọng tâm là nơi đặt transform, chi phí và tính tương thích, không chỉ phép quay.
- P002 Dissecting Quantization Error, ICML 2026: concentration/alignment, CAT. https://proceedings.mlr.press/v306/federici26a.html. Nhóm tác giả giao nhau với FPTQuant; kiểm tra affiliation chi tiết từng người ở bước đọc full text, không gán residency.
- P003 STaMP: sequence transforms và mixed-precision activation. https://arxiv.org/abs/2510.26771. URL repo từ seed chưa mở được; chưa xác định official code.
- P004 LR-QAT: low-rank QAT, giảm chi phí huấn luyện. https://arxiv.org/abs/2406.06385 và https://github.com/Qualcomm-AI-research/lr-qat. Có thể dùng làm đối chứng QAT hiệu quả nếu C có lý do đủ mạnh.
- P005 Pruning vs Quantization: https://proceedings.neurips.cc/paper_files/paper/2023/hash/c48bc80aa5d3cbbdd712d1cc107b8319-Abstract-Conference.html ; https://github.com/Qualcomm-AI-research/pruning-vs-quantization. Không kết luận quantization luôn thắng pruning.
- P006 FraQAT: fractional bit QAT, diffusion/edge deployment. https://arxiv.org/abs/2510.14823. Chỉ dùng như nhánh đối chiếu, không thay đổi scope mặc định.
- P052–P059: AdaRound, FP8, oscillation, Bayesian Bits, gradient L1, equalization/bias correction, LSQ+, ResQ. Đây là chuỗi công trình liên quan về loss-aware rounding, outlier, QAT dynamics và temporal precision. Tra từng affiliation paper trước khi viết credit; không đồng nhất mọi tác giả với Qualcomm hiện tại.

## 2. Tooling và khả năng ứng dụng
- FastForward (R003): https://qualcomm-ai-research.github.io/fastforward/latest/ ; https://github.com/Qualcomm-AI-research/fastforward. Ưu tiên xem giao diện quantizer và instrumentation.
- AIMET (R004): https://github.com/qualcomm/aimet. Candidate cho export và PTQ/QAT, nhưng chưa chứng minh hỗ trợ đúng model/format dự kiến.
- Qualcomm AI Hub Models (R012): https://github.com/qualcomm/ai-hub-models. Đối chiếu thiết bị đích nếu có quyền truy cập, không dùng thông số quảng cáo thay phép đo.
- Paper directory: https://www.qualcomm.com/research/artificial-intelligence/papers. Không coi directory là đầy đủ đến ngày cutoff.

## 3. VinAI và Research Residency
- P066, Data Poisoning Quantization Backdoor Attack, ECCV 2024, https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11142_ECCV_2024_paper.php: đầu mối có VinAI trong affiliation paper, liên quan quantization-induced behavioral changes và robustness. Đọc chi tiết mới xác định được phạm vi, không coi là giải pháp PTQ LLM.
- PhoGPT https://github.com/VinAIResearch/PhoGPT: hướng dẫn inference lượng tử hóa 8-bit là dấu hiệu triển khai, không phải bằng chứng về thuật toán quantization mới.
- Trang chính thức residency: https://www.qualcomm.com/research/artificial-intelligence/ai-residency-program. Trang chương trình chứng minh chương trình tồn tại, không chứng minh mỗi paper Qualcomm là sản phẩm residency.
- Trang cá nhân https://nguyenquivinhquang.github.io/ được khảo sát như một lead: kinh nghiệm residency và quan tâm quantization không đủ để kết luận paper cụ thể thực hiện trong chương trình. Không ghi tên cá nhân vào bảng tác giả residency được xác nhận.
- Kết quả: chưa xác minh được công trình quantization cụ thể với đủ chuỗi bằng chứng paper + profile chính thức + thời gian residency. Đây là thiếu sót của coverage, không phải kết luận rằng chương trình không có paper quantization. Cần danh sách alumni/official publication và full-text affiliation ở lượt xác minh bổ sung.

## 4. Kết luận sử dụng cho dự án
Học từ Qualcomm về function-preserving transformation, loss-aware quantization, efficient QAT và deployment constraints. Không lấy chính những contribution đã có làm novelty. Ưu tiên P001/P002/P004, R001/R003; P003 nếu tìm được code. Attribution chưa xác minh không được đưa vào manuscript như fact. Không liên hệ cá nhân, không chạy hardware Qualcomm trong bước này.
