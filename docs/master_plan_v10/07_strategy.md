# Phần VII. Chiến lược và lựa chọn hướng

## VII.1 Ba chiến lược đã cân nhắc (§5 của prompt)

| | **S-M: Method-driven** | **S-D: Discovery-driven** | **S-H: Hybrid (đề xuất)** |
|---|---|---|---|
| Nội dung | KRONOS-Tier như một phương pháp PTQ: phân bổ 2-D theo module, tách sink, tập bit trượt, kernel | Lý thuyết vượt biên hợp nhất (MCC, vách đá 4^b, luật N*) như một bài phân tích–khám phá | KRONOS-Tier là phương pháp, lý thuyết hai chế độ (độ cong / vượt biên) là phần "khoa học" giải thích **khi nào và vì sao** phương pháp thắng hoặc không thắng |
| Bằng chứng hiện có | Mạnh ([VSF] V11–V14) | Yếu–trung bình ([PRE] fork, [VSF] vách đá 2 bit, [LIT] từng mảnh) | Mạnh cho phần phương pháp; phần lý thuyết có [MATH] + [PRE] |
| Novelty | PARTIAL+ (lĩnh vực đông) | PARTIAL (đông nhưng chưa ai hợp nhất) | Tổ hợp mạnh hơn từng phần |
| Rủi ro chính | "Incremental mixed precision"; mức tuyệt đối 2 bit kém SOTA | Khó biến thành claim sắc; 2608.06564 gần | Bài quá tải nội dung; phải chọn câu chuyện chính |
| Kết quả kỳ vọng ở NeurIPS (chủ quan) | Weak accept đến accept nếu có control và backend mạnh | Accept nếu luật 4^b và N* khớp trên nhiều họ; nếu không thì reject | Accept, khả năng spotlight nếu K2, K4, K5 cùng đạt |
| Chi phí | khoảng 200 GPU-h | khoảng 120 GPU-h | khoảng 320 GPU-h (dùng chung) |

**Vì sao Hybrid.** Theo Phần III, phương pháp phân bổ bit đơn thuần khó có novelty sắc. Lý thuyết đơn thuần lại cần bằng chứng mà dự án chưa có. Hybrid dùng kết quả GPU mạnh sẵn có làm "neo", và dùng lý thuyết để trả lời ba câu hỏi mà reviewer chắc chắn hỏi:

1. Vì sao output-Fisher? (Định lý V.1, K-FAC)
2. Vì sao 4 bit không lợi? (Mệnh đề V.4, kẹp tập bit)
3. Vì sao 2 bit sụp và proxy bậc hai thất bại ở đó? (chế độ vượt biên)

Những câu trả lời này biến một "trick" thành một "hiểu biết".

## VII.2 Ma trận xếp hạng các hướng

Thang điểm 1–5. Trọng số: novelty 0,2; tác động 0,25; bằng chứng 0,2; khả thi 0,15; chi phí 0,1; độ bền trước reviewer 0,1.

| Hướng | Novelty | Tác động | Bằng chứng | Khả thi | Chi phí | Bền | **Tổng** |
|---|---|---|---|---|---|---|---|
| H1: KRONOS-Tier (A-01, 02, 04, 05, 07) + lý thuyết hai chế độ | 3 | 4 | 5 | 4 | 3 | 3 | **3,75** |
| H2: Margin-Crossing Census + luật vách đá + N* (B-01, 02, 03) | 4 | 5 | 2 | 4 | 4 | 3 | **3,65** |
| H3: Thước đo KV + luật độ dài attention (C-01, 02, 06) | 4 | 4 | 3 | 3 | 3 | 3 | **3,40** |
| H4: Trần TTS và dither (D-01, 02) | 5 | 4 | 1 | 3 | 3 | 3 | **3,25** |
| H5: Tier định dạng gốc Blackwell (A-06, F-01, 02) | 3 | 4 | 1 | 2 | 2 | 3 | **2,60** |
| H6: MA-Tier (B-04) | 4 | 4 | 1 | 3 | 3 | 2 | **2,95** |
| H7: RL-delta survival (E-01, 02) | 2 | 3 | 1 | 4 | 4 | 2 | **2,50** |
| H8: TV-NS cho Value cache (từ V10-PROPOSAL; Phần X) | 3 | 2 | 1 (V10: không thắng) | 4 | 4 | 2 | **2,50** |
| H9: FORQ | 1 | 2 | 1 ([DIS]) | 4 | 4 | 1 | **1,80** |
| H10: Sigma-delta K | 3 | 2 | 1 ([DIS]) | 4 | 4 | 1 | **2,25** |

*Điểm là đánh giá có lý do, không phải xác suất accept.*

## VII.3 Lựa chọn

| Vai trò | Hướng | Lý do | Điều kiện chuyển |
|---|---|---|---|
| **Hướng chính** | **H1 + phần lý thuyết của H2**, tức "Hybrid" | Bằng chứng mạnh nhất; lý thuyết lấp lỗ hổng novelty | Cổng K1, K2 (§VI.4) |
| **Dự phòng 1** | **H2** như bài khám phá độc lập | Tác động cao, chi phí thấp (chỉ forward); dùng trace của E07 | Nếu K2 thất bại, hoặc K5 đạt mạnh |
| **Dự phòng 2** | **H3** (bài KV) | Có cơ chế đã xác minh (V10) + D-KTAIL | Nếu K6 đạt |
| **Rủi ro cao** | H4 (TTS dither), H6 (MA-Tier), H5 (định dạng gốc), A-03 (cơ sở G) | Lợi lớn nếu đúng; bằng chứng gần 0 | Chỉ sau các cổng tương ứng |
| **Loại hoặc hạ cấp** | H9 FORQ; H10 sigma-delta K; on-policy calibration tổng quát; CNRG đứng riêng; Adam-v (A-11); TV-NS chỉ còn là một ô trong E11 (Phần X) | [DIS], đã bị scoop, hoặc khả thi thấp | Không mở lại nếu không có bằng chứng mới |
| **Thí nghiệm sàng lọc** | E01, E03 (CPU), E04, E06 (CPU), E11, E17, E20(a) | Thông tin trên chi phí cao nhất | Kết quả trong 3 tuần |

## VII.4 Đánh giá chủ quan về các kịch bản

| Kịch bản | Điều kiện | Xác suất (chủ quan) | Kết quả |
|---|---|---|---|
| Tốt nhất | K1, K2, K4, K5 cùng đạt | khoảng 15–20% | Bài Hybrid mạnh. Bài khám phá thứ hai có thể tách riêng |
| Tốt | K1, K2 đạt; K4 hoặc K5 không | khoảng 30% | Bài Hybrid ở mức accept |
| Trung bình | K1 đạt; K2 lẫn lộn | khoảng 25% | Bài phân tích + lý thuyết (tier là ví dụ chạy) |
| Xấu | K1 thất bại | khoảng 15% | Bài khám phá H2 làm chính; tier làm phụ lục |
| Rất xấu | K1, K2, K5 đều thất bại | khoảng 10% | Báo cáo negative trung thực; chuyển sang hội thảo hoặc workshop |

Các con số này **không** phải xác suất đo được. Chúng chỉ dùng để phân bổ công sức.

## VII.5 Luật xoay hướng (pivot)

1. **K1 thất bại** (shuffled-Fisher giữ ≥ 70% lợi):
   - Claim đổi thành "mọi phân bổ không đều có sổ byte thật đều thắng uniform, và lợi đến từ phân tán giữa module".
   - Chạy lại phân tích với module-heuristic làm trung tâm.
   - H2 lên làm chính.
2. **K2 thất bại** (một quy tắc phân bổ khác ngang hoặc thắng):
   - Bài chính chuyển thành "khi nào phân bổ bit giúp: lý thuyết hai chế độ + luật hoà vốn", với mọi quy tắc phân bổ là ví dụ.
   - Đóng góp chính khi đó là A-02, G-04 và H2.
3. **K3 thất bại:** giới hạn claim. Không xoay hướng.
4. **K4 thất bại, K5 đạt:** bài chính giữ PPL/zero-shot. Phần lập luận chuyển sang bài H2. Lý do: "proxy bậc hai không dự đoán lập luận" là chính phát hiện của H2.
5. **Mọi xoay hướng** đều phải ghi vào `state/decision_log.md` và được chủ dự án duyệt (quy tắc CLAUDE.md).
