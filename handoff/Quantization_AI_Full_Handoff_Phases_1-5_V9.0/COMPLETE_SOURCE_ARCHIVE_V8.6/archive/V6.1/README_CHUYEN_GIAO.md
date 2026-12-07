# QUANTIZATION AI — README chuyển giao V6.1

**Sau Bước 3; chưa bắt đầu Bước 4.** Bản này chỉ cải thiện chuyển giao, không thêm kết quả nghiên cứu.

## Thứ tự đọc bắt buộc
1. `README_CHUYEN_GIAO.md` (file này), `PROMPT_TIEP_TUC.md`, `HO_SO_CHUYEN_GIAO.md` — mục tiêu, trạng thái, giới hạn và nhiệm vụ tiếp theo.
2. `05_STATE/RESEARCH_STATUS.json`, `RESEARCH_STATUS.md`, `decision_log.md`, `MANIFEST.json` — nguồn trạng thái chính thức và kiểm tra toàn vẹn.
3. `01_PLAN/MASTER_PLAN_21_DAYS.md`, `02_RESEARCH_SEEDS/RESEARCH_DOSSIER.md`, `SOURCE_GUIDE.md`, seed CSV; `03_EXECUTION/STEP_OUTPUT_CONTRACT.md` và `GPU_AND_EXPERIMENT_PROTOCOL.md` — kế hoạch và ràng buộc gốc.
4. `outputs/step_03/03_Research_Gaps.md`, `novelty_matrix.csv` hoặc XLSX, `unsolved_problems.md`, `practical_problems.md`, `source_addendum.csv`, `prior_source_links.csv`, `hypothesis_disposition.csv`, `raw_evidence/` — input trực tiếp cho Bước 4.
5. `outputs/step_02/` — báo cáo, method comparison, technical findings, paper/repo reviews, limitations, evidence. Mở hồ sơ paper/repo liên quan khi đánh giá từng ý tưởng.
6. `outputs/step_01/` — landscape, database paper/repo, shortlist, Qualcomm report, trends, source audit.
7. `04_TEMPLATES/` — schema đầu ra; `archive/` — lịch sử phiên bản, chỉ đọc để truy vết. Prompt lưu trữ V3–V6 không phải lệnh hiện hành.

Nếu Markdown và PDF là bản song song thì đọc Markdown làm nguồn máy đọc và PDF để đối chiếu khi cần. Không coi việc đọc summary là đã đọc toàn văn nguồn nghiên cứu. Không cần hỏi lại những dữ kiện đã có trong ZIP.

## Cách tiếp tục
Upload ZIP này vào chat mới rồi yêu cầu thực hiện Bước 4. Agent thực thi đúng một bước được giao, tạo report + structured output + cumulative ZIP rồi dừng. State hiện hành giữ nguyên V6: 1–3 CONDITIONAL, 4–12 NOT_STARTED, GPU 0, main null. Không tự đánh dấu PASS; không chạy GPU khi chưa có quyền và môi trường đã xác minh.

Các file V6 bị thay bởi hướng dẫn mới và manifest được bảo toàn nguyên byte trong `archive/V6/`. V6.1 không sửa dữ liệu nghiên cứu hay trạng thái gate. Xem `HO_SO_CHUYEN_GIAO.md` để biết đầy đủ blockers và quyết định.
