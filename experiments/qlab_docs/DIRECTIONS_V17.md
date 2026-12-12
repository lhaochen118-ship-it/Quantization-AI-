# DIRECTIONS V17 — Mọi hướng phát triển đã đề xuất sau V17 (12/12/2026)

_File này gom **toàn bộ** hướng đề xuất trong phiên V17 (chat với chủ dự án 12/12/2026) vào một chỗ, kèm trạng thái duyệt. Chi tiết kết quả và lý do: `HANDOFF_V17.md`. Không có gì trong file này đã được code hay chạy, trừ khi ghi "XONG"._

## 0. Trạng thái duyệt (đọc trước)

| Nhóm | Trạng thái | Ghi chú |
|---|---|---|
| **A0–A4** (so trực tiếp với baseline mạnh) | **Chủ dự án ĐÃ CHỌN (12/12)**, chờ đồng ý lần cuối và cấp 6 tài khoản RTX | §1 |
| A5 (70B), A6 (tốc độ) | Chủ dự án **không chọn** | Giữ lại để tham khảo, §1 |
| B1–B5 (bài báo "đánh giá chặt và kết quả âm") | Chủ dự án **không chọn** | Phương án dự phòng nếu gate A thua, §2 |
| Việc CPU còn mở trong V17 (C1–C4) | Không cần Kaggle; C1 **XONG** 12/12; C2–C4 chưa làm | §3 |
| Thí nghiệm PDF chưa chạy (E07, E13–E17, E19–E24) | Chưa duyệt | §4 |

**Quy tắc:** mọi hướng ngoài A0–A4 là **đổi hướng nghiên cứu**, nên phải hỏi chủ dự án trước (CLAUDE.md §1).

---

## 1. Phần A — So trực tiếp với phương pháp đối thủ (A0–A4 đã chọn)

**Lý do:** reviewer sẽ đòi so với MixLLM, SliM-LLM, CMPQ, và ở 2 bit thì cả QuIP#, AQLM, QTIP. Repo đã có so sánh SliM-LLM (H-SLIM, H-2D: `tier_slim` thắng 4/4), AWQ, rotation, kernel (H-SPEED) và 70B (H-70B) từ V13–V14. Phần còn thiếu thật sự là MixLLM, CMPQ, nhóm codebook/Hadamard ở 2 bit, đường cong theo bpw, và zero-shot trên các họ mới (QL-A71).

**Phạm vi chung:**
- **Model:** Llama-3-8B (L8), Llama-3.1-8B (L31), Mistral-7B-v0.3 (M7), Qwen2.5-7B (Q7). A0 thêm Llama-2-7B.
- **Ô:** W3g128 và W2g64; 3 seed.
- **Cùng bpw thực** cho mọi phương pháp, tính cả scale, zero-point, bảng tra và codebook.
- **Đo:** NLL C4 trên tập B; PPL WikiText2; zero-shot ARC-e/c, HellaSwag, PIQA, WinoGrande (tái dùng bộ chấm trùng lm-eval của V13-VAL).

| Mã | Nội dung | Job | GPU-h | Trạng thái |
|---|---|---|---|---|
| **A0** | Tái lập SliM-LLM, MixLLM, CMPQ trên Llama-2-7B, so số paper. Gate: lệch ≤ 5% PPL, nếu không đạt thì không dùng bản tự viết làm baseline | 6 | ~6 | Đã chọn |
| **A1** | SliM-LLM, MixLLM, CMPQ × 4 model × 2 ô × 3 seed | 72 | ~80 | Đã chọn |
| **A2** | GPTQ, tier **và `tier_slim`** chạy lại với đủ bộ đo mới (kết quả cũ chỉ có NLL C4) | 24 | ~24 | Đã chọn |
| **A3** | Đường cong theo bpw {2,0; 2,5; 3,0; 4,25} × 5 phương pháp × 2 model × 1 seed | 40 | ~32 | Đã chọn |
| **A4** | QuIP#, AQLM, QTIP 2 bit: đo **checkpoint công bố** bằng quy trình của mình, không tự lượng tử | ~8 | ~5 | Đã chọn |
| A5 | Llama-3-70B: tier, GPTQ, SliM-LLM, 2 mức bit, 1 seed; dùng engine offload 70B từ V15 | 4 | ~32 | Không chọn |
| A6 | Đo tốc độ: gom hàng cùng bit thành 3 ma trận con, chạy kernel có sẵn | 2–3 | ~5 | Không chọn |

**Gate đóng băng (đặt trước khi chạy):**
- Tier hoặc `tier_slim` "thắng" nếu thoả cả hai điều kiện:
  - trung bình không kém baseline tốt nhất quá 0,005 nats trên B;
  - tốt hơn ở ≥ 50% ô.
- Không đạt: ghi kết quả âm, và bài báo chuyển sang Phần B, với tier làm baseline đơn giản.

**Cần viết mới:**
- MixLLM: chọn bit toàn cục theo output feature; có thể phải tự viết lại theo paper.
- CMPQ: precision theo kênh dựa trên activation norm.
- Cách tính bpw thống nhất cho codebook (AQLM) và Hadamard (QuIP#, QTIP).

SliM-LLM đã có trong `experiments/qlab/jobs.py` (`slim_ref_alloc`, `tier_slim.py`, `test_tier_slim.py`), chỉ cần cấu hình.

**Rủi ro:**
- Kernel QuIP#/AQLM/QTIP có thể không chạy trên RTX Pro 6000 (sm_120). Khi đó giải nén sang fp16 để đo độ chính xác, không báo tốc độ.
- Hàng đợi T4/CPU có thể kẹt (QL-A70): stage model và checkpoint **ngay đầu**, qua CPU.

**Tài nguyên:**
- **Đúng 6 tài khoản RTX:** ~170 GPU-h, gồm 147 h cộng 15% dự phòng. Mỗi tài khoản có ~30 h/tuần và 2 GPU chạy song song.
- **Mỗi tài khoản cần:**
  - đã xác minh số điện thoại;
  - đã chấp nhận luật cuộc thi RTX (QL-A62);
  - đã chấp nhận điều khoản Llama.
- **Thời gian:** ~24–30 giờ kể từ khi đồng ý.
  - Stage 3–6 h, song song với code 6–8 h.
  - A0 + pilot ~2 h.
  - Chạy chính ~14 h trên 12 GPU.
  - Phân tích 2–3 h.
- **Nếu làm cả A5 và A6:** cần 8 tài khoản, ~230 GPU-h, 30–40 giờ.

---

## 2. Phần B — Bài báo "đánh giá chặt chẽ và kết quả âm" (không chọn, giữ làm dự phòng)

**Luận điểm:**
- Phần lớn lợi ích của các bước tinh chỉnh mixed-precision không còn khi chấm trên dữ liệu chưa thấy.
- Cách chia bit theo hàng đơn giản là đủ.
- Bằng chứng: chuỗi kết quả âm có gate đóng băng của V17: V17-N3, N4, N5, N6, cộng V17-N7 mới.

| Mã | Nội dung | Kaggle | GPU-h |
|---|---|---|---|
| B1 | Tổng hợp kết quả âm V15–V17 thành bảng "lợi trên tập chọn so với tập chấm": bộ chọn β (V17-N6), FAR (V17-N5), estimator bền (V17-N4), cross-term theo chuỗi (V17-N3) | Không | 0 |
| B2 | Kiểm tra quá khớp của chính baseline: SliM-LLM và MixLLM cũng tìm kiếm trên calib. Đo khoảng cách A↔B ngay trong dữ liệu A1 | Dùng lại A1 | 0 |
| B3 | Dao động theo seed: thêm 2 seed × 5 phương pháp × 1 model × 2 mức bit. So độ lệch giữa seed với mức "cải thiện" các paper báo | 20 job | ~16 |
| B4 | Chấm cuối trên tập final (C4-val doc ≥ 2000, chưa từng dùng; = E23), **một lần duy nhất**, với quy tắc đã đóng băng | 24 job | ~8 |
| B5 | Viết bản nháp paper: phương pháp, quy trình, bảng, related work (MixLLM, SliM-LLM, CMPQ, MixQuant, GAMMA, HAWQ…) | Không | 0 |

B1 có thể làm trên CPU ngay, không cần tài khoản.

---

## 3. Việc còn mở trong V17, làm được trên CPU (không cần Kaggle)

### C1 — H-E02 và H-E02b: **XONG 12/12/2026**
- **H-E02** → V17-A10 (`experiments/qlab/analyze_v17_e02.py`).
  - Đạt theo chữ nhờ Q4B và Q25.
  - Không tổng quát: L8 −0,29, M7 −0,54.
- **H-E02b** → V17-N7 (`experiments/analysis/v17/e02b_cpu.py` → `e02b_cpu.json`).
  - Đạt theo chữ: 6/6 ô có |chênh| > 0,005.
  - Nhưng phép thử **suy biến**: phép chiếu luôn dương, 24/24 ô.
  - Chỉ phần độ lớn mang thông tin (Spearman 0,50).
- **Hướng tiếp nếu muốn giữ Prop. 1:** đăng ký lại phép thử dạng độ lớn **trước** khi có dữ liệu mới, rồi kiểm trên các ô A1/A2:
  - Spearman giữa proj_rel và chênh NLL trên A ≥ 0,5;
  - đạt ở ≥ 2 họ held-out.
  - Cần dump `fisher_seqZ` cho các ô đó. Dump hiện có đã lưu public, xem §5.

### C2 — Gate E09 ("cải thiện dự báo regret ≥ 15% trên 2 họ held-out"): **chưa tính, và không tính được đúng như đăng ký**
- **Vì sao:**
  - E09 chỉ chạy Q4B và L8, 1 seed (12 job `v17-e09-*`). Không có họ held-out nào.
  - Job không dump biên Lagrange (λ) theo ma trận, nên không dựng được bộ dự báo "boundary".
- **Đề xuất (cần đăng ký trước khi tính):**
  1. regret_A(a) = NLL_A(a) − min_a' NLL_A(a') trên các ứng viên (b25, b50, b75, b100, mom8) ở mỗi ngân sách.
  2. Bộ dự báo 1, "Spearman": 1 − Spearman(f_β, f_0) toàn cục.
  3. Bộ dự báo 2, "boundary": khối lượng Fisher của các hàng đổi bit giữa a và tier, Σ_r f0_r·|E_r(b_a) − E_r(b_tier)|. Tính được từ `alloc_*.pt` và `dr_curves.pt` có sẵn.
  4. Gate: bộ dự báo 2 có sai số dự báo regret (MAE trên thứ hạng) nhỏ hơn bộ 1 ≥ 15% ở cả Q4B và L8. Ghi rõ đây là **trong mẫu**, không phải held-out.
  5. Muốn held-out thật thì chạy thêm E09 trên M7/Q7: 2 họ × 6 ngân sách, khoảng 12 job T4. Việc này cần duyệt.

### C3 — Bộ chọn có biên an toàn (đề xuất từ V17-N6)
- **Quy tắc:** giữ tier; chỉ đổi sang phương án β khác khi lợi trên A vượt biên δ, với δ là ngưỡng thống kê, ví dụ cận dưới bootstrap > 0.
- **Ước lượng hồi cứu** δ trên dữ liệu W1/W2, rồi thử trên E18 như holdout giả.
- E18 đã bị nhìn, nên muốn claim thì cần ô mới: có thể ghép vào A2 với 4 model.
- Đây là đổi hướng nhỏ, cần chủ dự án duyệt.

### C4 — B1 (tổng hợp kết quả âm)
Làm được ngay trên CPU, không phụ thuộc A.

---

## 4. Thí nghiệm trong PDF V17 chưa chạy (`handoff/V17/experiments.csv`)

| ID | Nội dung | Ô | Gate (PDF) | Ghi chú ưu tiên |
|---|---|---|---|---|
| E07 | Cơ chế sink: nhiễu BOS/prefix, mặt nạ vị trí | Q4B, Q17, Q25, L8; ctx 512/2048 | Hiệu ứng đi qua hướng T, không qua khối lượng sink thô; nếu không thì rút claim | Thấp: V17-N6 cho thấy cơ chế không giúp chọn trên họ mới |
| E13 | 2-D đúng byte (SliM chính thức, `tier_slim`, R2D, GPTQ; export hợp lệ) | Q25, L8, Q4B W2/W3 × 3 seed | Thắng ở cùng packed bpw, chênh ≤ 0,01, hoặc chỉ Pareto | **Cao**: gần A2; nên gộp vào A2 |
| E14 | Quantizer khác: AWQ, rot, SqueezeLLM, OmniQuant | L8, Q4B W3 × 3 seed | Kiểm FP và offload trùng trước; không gọi bản "-like" là chính thức | Trung bình |
| E15 | Regret theo kịch bản: C4, code, toán, tiếng Việt; average/DRO/TASA | L8, Q4B, M7 W3 | NLL miền tệ nhất lợi ≥ 0,02, trung bình giảm ≤ 0,01 | Trung bình: hợp với C3 |
| E16 | Giữ lập luận: GSM8K, TASA/FragCal/DPQ | Q4B-instruct, L8-instruct W3 × 3 seed | ≥ 2 điểm % so với phương pháp mạnh nhất, hoặc không kém mà tiết kiệm bộ nhớ đáng kể | Trung bình: V16 có lỗ GSM8K của Qwen3 |
| E17 | "Vách" theo bit rate | Q4B, L8, Q25; 2,2–4,2 bpw | Không claim chuyển pha nếu luật dự báo held-out không thắng đường fit trơn | Thấp, nhưng trùng một phần A3 |
| E19 | Xác minh 70B (tier, seqnorm, DARQ) | Llama-3-70B W3 × 3 seed | Byte packed trùng; lợi ổn định so với tier và baseline mạnh | = A5, chủ dự án không chọn |
| E20 | Kernel native: reload packed, batch 1/8 | Q4B/L8 W3 | P50/P95, bộ nhớ, throughput; không claim tốc độ cho lượng tử giả lập | = A6, không chọn |
| E21 | Baseline frontier: AQLM, QuIP#, GPTVQ, SqueezeLLM, SliM | L8, Q4B W2/W3 | Báo riêng phần không khả thi; không giả parity | ≈ A1 + A4 (đã chọn) |
| E22 | Mở phạm vi: MoE, VLM, KV | Một model nhỏ mỗi loại, chỉ sau khi duyệt phạm vi | Không có tín hiệu thì kill; không phải lõi bài | Thấp |
| E23 | Xác nhận khoá trên tập final | Họ/miền held-out, 5 seed các ô ưu tiên | Holm, không kém, effect size, đúng byte; không tune thêm | **Bắt buộc trước khi nộp** (= B4) |
| E24 | Tái lập và phát hành | Một môi trường độc lập + checkpoint packed | Mọi claim chính truy về kết quả thô; nếu không thì hoãn nộp | **Bắt buộc trước khi nộp** |

**Thứ tự đề xuất sau A0–A4:**
1. Gộp E13 vào A2.
2. Làm C2 và C3 trên CPU.
3. Chạy E23 (= B4) một lần trên tập final.
4. E24.
5. Các thí nghiệm còn lại chỉ làm khi chủ dự án duyệt.

---

## 5. Dữ liệu lớn ngoài git (đã xử lý 12/12, theo yêu cầu chủ dự án: lưu PUBLIC)

- **Dump lớn KHÔNG nằm trong git, đã lưu lên 2 Kaggle dataset PUBLIC (12/12/2026)** (QL-A74): `qlab-v17-fisher-seqz` (72 file `fisher_seqZ__*.pt`, ≈ 25 GB, 24 ô W3) và `qlab-v17-curves-fisher-alt` (230 file `dr_curves.pt` + `fisher_alt.pt` của mọi job V17, ≈ 20 GB). Tài khoản nào cũng tải được. Khôi phục về đúng chỗ: `REPO=$PWD bash experiments/ops_v17/fetch_v17_dumps.sh` (tìm dataset theo slug bằng `kaggle datasets list -s <slug>`; tên chủ dataset không ghi trong repo, QL-A55). Trong kernel Kaggle: thêm dataset làm input, đường dẫn `/kaggle/input/<slug>/`; `MANIFEST.csv` ánh xạ tên file → `experiments/results/...`.
- Hai loại dump này cần cho C1 mở rộng, C2 (E09 thay thế: cần `dr_curves.pt` + `alloc_*.pt`; `fisher_alt.pt` cho Spearman f_β), DARQ, và mọi phân tích Prop. 1–3.
- Job mới (A0–A4, …) phải tự lưu dump lớn theo cách này **ngay khi tải kết quả về**, không đợi cuối đợt.
- Quyết định còn treo (chi tiết HANDOFF_V17 §9): force-push xoá `fisher_alt.pt` V16 lớn và một tên tài khoản thật khỏi lịch sử git; 3 bản sao model public trên Kaggle (giấy phép Llama).
