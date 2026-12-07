# QUANTIZATION AI | Gói chuyển giao nghiên cứu V3

**Ngày chốt bối cảnh:** 05/12/2026 (GMT+7). **Trạng thái:** chưa bắt đầu Bước 1; chưa có thí nghiệm GPU, source code phương pháp, kết quả SOTA hay chứng minh mới. Đây là bộ tài liệu kế hoạch và các đầu mối nghiên cứu, không phải paper đã hoàn thành.

## Đọc theo thứ tự
1. `PROMPT_TIEP_TUC.md` — chỉ thị cho agent mới, dán nội dung hoặc yêu cầu đọc file này.
2. `01_PLAN/MASTER_PLAN_21_DAYS.md` (có bản PDF để đọc) — nguồn kế hoạch chính thức, thay thế lịch V1/V2 cũ.
3. `02_RESEARCH_SEEDS/RESEARCH_DOSSIER.md` — ba hướng ứng viên, 30 ý tưởng, lý thuyết, thí nghiệm sơ bộ, rủi ro trùng lặp.
4. `02_RESEARCH_SEEDS/paper_seeds.csv` và `repository_seeds.csv` — danh mục khởi đầu, không phải systematic review đã hoàn thành.
5. `03_EXECUTION/GPU_AND_EXPERIMENT_PROTOCOL.md` — quota, lịch tài nguyên, nguyên tắc thực nghiệm và gate.
6. `03_EXECUTION/STEP_OUTPUT_CONTRACT.md` — đầu ra bắt buộc từng bước, điều kiện chuyển bước.
7. `04_TEMPLATES/` — mẫu review, experiment, novelty, hypotheses, report, manuscript.
8. `05_STATE/` — trạng thái, decision log, manifest để tiếp tục ở chat khác.

## Cách dùng
Tải ZIP vào chat mới, yêu cầu đọc README và PROMPT trước. Agent phải giải nén/đọc toàn bộ nội dung phù hợp; không yêu cầu người dùng cung cấp lại các thông tin đã có. Bắt đầu **Bước 1**, không tự nhảy sang code hoặc chạy GPU. Sau mỗi bước, agent trả báo cáo, dữ liệu có cấu trúc và một ZIP tích lũy có trạng thái cập nhật; chờ chỉ thị chuyển bước. Khi chuyển chat, tải ZIP mới nhất thay vì ZIP gốc.

## Ràng buộc đã biết
- 30 tài khoản GPU RTX PRO, mỗi GPU 96 GB VRAM, 30 GPU-hours/tài khoản/tuần; lý thuyết 900h/tuần, 2.700h/3 tuần, 3.600h/4 tuần nếu quota độc lập và đúng điều khoản.
- Mục tiêu 21 ngày có bản thảo hướng NeurIPS, code và proposal cho giáo sư; tuần thứ tư dự phòng. Ngày 1 dự kiến 05/12/2026, có thể dịch toàn bộ lịch theo ngày khởi chạy thật.
- PTQ LLM là phạm vi mặc định để tăng tốc, low-cost QAT chỉ khi có lý do; không khóa đề tài trước khi có evidence. Qualcomm/VinAI là nguồn ưu tiên, không phải giới hạn nghiên cứu.
- Chưa có thông tin nhà cung cấp GPU, kết nối thực thi, reset quota, tài khoản/credentials, môi trường lưu checkpoint. Không chứa thông tin đăng nhập trong ZIP. Không tự tuyên bố đã chạy job.
- Chưa xác minh deadline NeurIPS 2027; không đảm bảo accept. Bản thảo chỉ chứa claims có chứng cứ, kể cả khi không thắng baseline.

## Thay đổi so với các câu trả lời trước
- Lịch 12 bước mới nhất là chuẩn: chốt sơ bộ ngày 3, chính thức ngày 5; freeze ngày 14; đánh giá held-out ngày 15–18.
- Điều chỉnh phân bổ GPU theo tuần để không vượt quota tuần, và không đặt optimization chính sau method freeze. Tổng 2.700h giữ nguyên.
- Paper/repo chỉ là đầu mối: một số metadata đã kiểm tra ở cấp trang/abstract ngày 05/12/2026, phần còn lại đánh dấu cần xác minh. Không coi các điểm xếp hạng chủ quan hoặc mục tiêu KPI là số đo.
- Tài liệu Markdown/CSV/JSON là bản máy đọc và nguồn chuẩn; PDF là bản đọc kế hoạch. Không đóng gói toàn văn paper, weights, code bên thứ ba hay kết quả giả lập dưới tên kết quả thực nghiệm.
