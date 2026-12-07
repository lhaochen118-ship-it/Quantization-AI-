# Quantization-AI — Chương trình nghiên cứu Quantization hướng tới NeurIPS 2027

Kế hoạch nghiên cứu đầy đủ, từ khảo sát đến paper và repo, được viết để **một AI Research Agent có thể tự vận hành**
(hoặc một nhóm nghiên cứu dùng làm khung). Cập nhật lần đầu: **2026-12-05**.

## Kết luận chiến lược (tóm tắt 1 phút)

1. **Weight-only 4-bit theo mục tiêu từng lớp đã gần chạm giới hạn lý thuyết thông tin** (GPTQ + rotation cách giới hạn ≈ 0.1 bit).
   Đừng làm "rounding tốt hơn" cho W4. Phần thất thoát còn lại nằm ở: sai lệch mục tiêu, chế độ ≤ 3 bit, activation/KV, và ràng buộc định dạng phần cứng.
2. **Hướng chính — A. Tiered Waterfilling:** vách sụp đổ 2–3 bit được giải thích bằng reverse waterfilling: dưới rate tới hạn, cấp phát
   bit đều (giả định ngầm của mọi định dạng phần cứng) trở nên rất kém tối ưu. Phương pháp: K tầng rời rạc {0, INT2, INT4/FP4, INT8/FP8},
   chạy trên kernel chuẩn và **native trên Hexagon NPU** (INT2/4/8 mixed precision). Có lý thuyết dự đoán, phương pháp suy ra từ lý thuyết, triển khai ngay được.
3. **Hướng song song — B. Giải phẫu quỹ đạo:** phân rã chính xác mất mát của model reasoning lượng tử hoá thành "độ có hại" của từng điểm rẽ nhánh
   (performance difference lemma + coupled sampling). Định vị thành phần nhân quả, cấp phát precision theo harm, proxy dự đoán, và chi phí trên mỗi câu trả lời đúng.
4. **Dự phòng — C.** Generator one-step lượng tử hoá tĩnh cho NPU (liên kết với tài sản của Qualcomm AI Research Vietnam / ex-VinAI).
5. **Tránh** (đã bão hoà ở cuối 2026): on-policy calibration/distillation, rotation cho FP4, KV cache thuần tuý, recurrent-state quantization, lattice reduction cho GPTQ.

## Bản đồ tài liệu

| Tệp | Nội dung |
|---|---|
| [`docs/00_overview.md`](docs/00_overview.md) | Sứ mệnh, kiến trúc quy trình lặp, lộ trình, cổng quyết định G1–G4, xử lý scoop và thất bại |
| [`docs/01_survey.md`](docs/01_survey.md) | Khảo sát 5 lăng kính, 10 nhận định chiến lược, gap list có bằng chứng |
| [`docs/01b_qualcomm_vinai.md`](docs/01b_qualcomm_vinai.md) | Qualcomm AI Research và ex-VinAI: mạch nghiên cứu, ràng buộc NPU, 10 khoảng trống follow-up |
| [`docs/02_topic_selection.md`](docs/02_topic_selection.md) | 10 đề tài ứng viên, rubric, xếp hạng, pilot 72 giờ, checklist trùng lặp |
| [`docs/03_deep_dives/A_tiered_waterfilling.md`](docs/03_deep_dives/A_tiered_waterfilling.md) | Hướng chính: toán, giả thuyết, lộ trình thí nghiệm kill/go |
| [`docs/03_deep_dives/B_trajectory_anatomy.md`](docs/03_deep_dives/B_trajectory_anatomy.md) | Hướng song song |
| [`docs/03_deep_dives/C_npu_one_step.md`](docs/03_deep_dives/C_npu_one_step.md) | Hướng dự phòng |
| [`docs/07_idea_bank.md`](docs/07_idea_bank.md) | **Vòng 2: 24 ý tưởng mới**, kiểm tra trùng lặp, xếp hạng, ghép thành 6 paper |
| [`docs/04_experimental_protocol.md`](docs/04_experimental_protocol.md) | Chuẩn thực nghiệm A*: model, benchmark, baseline, đo phần cứng, thống kê, ngân sách |
| [`docs/05_paper_and_release.md`](docs/05_paper_and_release.md) | Paper NeurIPS, repo, tích hợp hệ thống, reviewer giả lập, rebuttal |
| [`docs/06_agent_operating_manual.md`](docs/06_agent_operating_manual.md) | Vòng lặp vận hành của agent, nhật ký, kỷ luật tài nguyên |
| [`templates/`](templates/) | Thẻ giả thuyết, thẻ thí nghiệm, ghi chú paper, nhật ký quyết định, checklist reviewer |
| [`state/`](state/) | Trạng thái sống của dự án (agent cập nhật) |

## Bắt đầu (agent)
1. Đọc `docs/00_overview.md` → `docs/06_agent_operating_manual.md` → `state/STATUS.md`.
2. Thực hiện danh sách việc tuần 1 trong `state/STATUS.md`.
3. Không chạy thí nghiệm nào chưa có thẻ trong `state/experiments/`.
