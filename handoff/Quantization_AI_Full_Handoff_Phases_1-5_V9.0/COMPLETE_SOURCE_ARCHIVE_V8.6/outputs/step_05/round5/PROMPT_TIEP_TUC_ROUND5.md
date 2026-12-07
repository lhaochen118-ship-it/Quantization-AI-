# Prompt tiếp tục — Quantization AI V8.5

Hãy đọc `README_CHUYEN_GIAO.md`, `PROMPT_TIEP_TUC.md`, `05_STATE/RESEARCH_STATUS.json`, sau đó đọc `outputs/step_05/round5/README.md` và `05F_Research_Hypotheses_Round5.pdf`.

Tiếp tục Bước 5 בלבד. Không được chuyển sang Bước 6. Round5 chỉ mở rộng giả thuyết, chưa chạy LLM/GPU. Trước khi mở bất kỳ thí nghiệm GPU nào: xác minh quyền truy cập, GPU SKU/quota/concurrency, pin checkpoint/tokenizer/dataset/code commit, freeze split hashes và hoàn thành admission checklist. Giữ nguyên các pilot M04 gốc và cap của chúng. Không chọn main/backup chỉ dựa trên điểm subjective trong report.

Các ứng viên Round5 (FCA-PTQ, LEP-PTQ, VocabReach-PTQ) chỉ là đề xuất; cần scope/budget approval riêng. Bắt đầu bằng full-text/code novelty audit và CPU feasibility, không chạy thêm GPU cho tới khi được phê duyệt.
