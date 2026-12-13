# positive_findings/ — Kết quả dương

Giả thuyết/phương pháp được ủng hộ, hiệu ứng có thật, kết quả dùng được. Thư mục anh em: [`../negative_findings/`](../negative_findings/README.md) (kết quả hỗn hợp được tách làm hai, cùng ID ở cả hai nơi).

## File theo dòng nghiên cứu
| File | Dòng nghiên cứu | Nguồn chi tiết (bằng chứng đầy đủ) |
|---|---|---|
| [`tier_quant_V10_V14.md`](tier_quant_V10_V14.md) | dòng qlab V10–V14: PTQ LLM phân bổ bit theo tier, kernel, 70B (GPU) | `experiments/qlab_docs/HANDOFF.md, RESULTS_V10–V14` |
| [`tier_quant_V15.md`](tier_quant_V15.md), [`tier_quant_V16.md`](tier_quant_V16.md) | dòng qlab V15–V16: kiểm định đa mô hình, ước lượng Fisher bền vững (seqnorm) — V15-P1…P8; V16-P1…P7 | `experiments/qlab_docs/REPORT_V15_V16.md, RESULTS_V15/V16` |
| [`V9_handoff_phase1-5.md`](V9_handoff_phase1-5.md) | handoff V9.0, Bước 1–5: pilot, CPU diagnostics, gate | `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/…/outputs/step_05/` |
| [`V17.5_CKVC.md`](V17.5_CKVC.md), [`V17.6_CellGuard.md`](V17.6_CellGuard.md) | research V17.5 (KV cache CKVC) và V17.6 (gauge W/A, CellGuard) — PF-175-1…3, PF-176-1…6 | `research/FINAL_REPORT_V17.5_V17.6.md`, `research/V17.*/RESEARCH_FINDINGS.md` |

Các file ở đây là **bản rút gọn có trỏ nguồn**; số liệu đầy đủ, bảng và log vẫn nằm ở nguồn. Khi số ở đây khác nguồn, nguồn đúng — sửa lại mục ở đây.

## Cách thêm mục mới (bắt buộc khi có kết quả mới)
Dòng nghiên cứu mới → tạo file mới cùng tên ở cả hai thư mục và thêm vào bảng trên.
```
### <ID giả thuyết hoặc NEW-yyyymmdd-n> — <phát biểu một câu, có hướng>
- **Bằng chứng:** model/dữ liệu/cấu hình, số liệu chính (CI), số seed
- **Độ tin cậy:** cao/trung bình/thấp (+ lý do)
- **Hàm ý:** làm gì tiếp / dùng ở đâu
- **Nguồn:** `<đường dẫn>` §
```
