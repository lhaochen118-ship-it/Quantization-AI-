# HANDOFF — Quantization-AI (V10 → V14), 10/12/2026

Tài liệu chuyển giao cho người, hoặc phiên, làm tiếp. Nội dung gồm phát hiện dương, phát hiện âm, việc còn mở, cách chạy lại và các bẫy hạ tầng.

Số liệu chi tiết nằm ở các file sau, mỗi file do script `qlab/analyze_v1x.py` sinh ra theo protocol đã khóa trước khi chạy:
- `RESULTS_V10_INTERPRETATION.md`
- `RESULTS_V11.md`, `RESULTS_V12.md`, `RESULTS_V13.md`, `RESULTS_V14.md`

Lỗi và bài học vận hành nằm trong `LESSONS_LEARNED.md` (A1–A48). Nhánh làm việc là `claude/gracious-euler-v8nigw`.

Quy ước dấu:
- ΔNLL = phương pháp mới − tham chiếu, đo trên các cửa sổ WikiText2. **Âm nghĩa là phương pháp mới tốt hơn.**
- So sánh luôn ở **cùng số byte thực**, theo sổ byte (byte ledger) đếm cả scale, zero, chỉ số hoán vị và tier id.

---

## 1. Phương pháp chính, tóm tắt

**`tier_row_fisher_234`** phân bổ bit theo từng hàng của ma trận trọng số.
- Mỗi hàng được gán 2, 3 hoặc 4 bit. Trọng số quyết định là Fisher của đầu ra mô hình: f_r = E‖∂L/∂y_r‖², với y_r là đầu ra của hàng r.
- Phân bổ dùng waterfilling trên các đường cong distortion–rate (D-R) đo theo từng hàng.
- Mỗi hàng sau đó được lượng tử bằng GPTQ (hoặc RTN, AWQ, rotation) ở số bit đã gán.
- Sổ byte tính thêm 16 bit/hàng cho hoán vị và 4 bit/hàng cho tier id.

**`tier_slim` (V14)** phân bổ 2 chiều: tier theo hàng × mẫu bit theo nhóm cột của SliM-LLM. Code nằm trong `tier_slim.py`.

---

## 2. Phát hiện DƯƠNG (có kiểm định, protocol khóa trước)

| # | Phát hiện | Bằng chứng chính | Nguồn |
|---|---|---|---|
| P1 | tier thắng GPTQ ở cùng byte, trong dải 2–3 bit | V10: Qwen3-1.7B thắng 7/7 ô, Qwen3-4B thắng 5/7; V11 C2: 17/18 ô xác nhận ΔNLL < 0 (sign test p = 1.5e-4) | V10, V11 |
| P2 | Lợi thế giữ được khi lên Llama-3-8B | W2g64: PPL 123,9 → 75,2; W3g128: 10,42 → 7,85; V14 gộp 3 seed: W2g64 ΔNLL −0,91, W3g128 −0,136 (Holm p ≤ 1e-7) | V12 H8, V14 H-SEED8B |
| P3 | Lợi thế chuyển thành độ chính xác zero-shot | V12 HZ: Δacc > 0 ở 7/8 ô, +1,0 đến +3,9 điểm; V14 70B: +2,70 điểm [+2,13; +3,28] | V12, V14 |
| P4 | **Llama-3-70B W3g128** (H-70B) | tier so với GPTQ: 5,276 → **4,560** (ΔNLL −0,146); trên nền AWQ: 5,296 → 4,718; trên nền rotation: 7,249 → 4,623. Bản bf16 là 2,856. Cả 3 cặp thắng, p ≤ 1e-39. Cặp thứ 4 (tier_rtnq vs awq_rtn) xem mục 5 | V14 |
| P5 | Kết hợp được với kỹ thuật khác (trực giao) | Rotation: 5/5 ô thắng (HOLDS); trên RTN-AWQ: 5/5 thắng; trên AWQ-GPTQ: 5 thắng, 1 thua (13B W4, +0,003) | V13 |
| P6 | Lên được 13B | Llama-2-13B: 2/2 ô thắng | V13 H-13B |
| P7 | **Phân bổ 2-D tier × SliM** thắng SliM-LLM ở cả 4 ô (H-2D HOLDS) | Qwen2.5-3B W2g64: 27,4 → 18,2; Llama-3-8B W2g64: 50,5 → 20,3 (3 seed, ΔNLL −0,91); W3g128: −0,09 đến −0,12 | V14 |
| P8 | 2-D thắng cả tier đơn (H-2D-b) | 4/4 ô. Cẩn thận: ở W2g64, tier_slim dùng nhiều byte hơn tier (2,32–2,34 so với 2,29 bpw, vì phải cân bằng với SliM). Lợi thế ở W2g64 vì vậy chưa phải so sánh cùng byte | V14 |
| P9 | Fisher tất định | 34/34 job: Fisher trùng từng bit; chạy lại một cặp cho PPL giống hệt | V13 H-DET |
| P10 | Tái lập số đã công bố | Llama-3-8B (V13 VAL) và Llama-3-70B: bf16 2,856 (công bố 2,9), GPTQ 5,28 (5,2), AWQ 4,79 (4,8) | V13, V14 |
| P11 | **Kernel không chậm hơn uniform (sau tối ưu)** | Tỷ lệ thời gian ở M = 1: RTX 1,013 / 1,005, L4 1,043 / 1,000 (W3g128 / W2g64). **Đây là kết quả sau khi khóa protocol**, xem N8 | V14 |
| P12 | Lý thuyết T1 (một phần) | Xếp hạng của ΔL đo được so với ½ Σ f_r E_r: Spearman ρ = 0,90 (đạt ngưỡng 0,8) | V14 T1 |
| P13 | Calibration cùng miền rất quan trọng | GSM8K Qwen3-1.7B W3: accuracy 0,265 → 0,72 khi calibration trên GSM8K thay vì C4 | V10 B |
| P14 | KV cache | Key nhạy hơn value rất nhiều. Lượng tử K theo channel (kiểu KIVI) là tốt nhất. Sai số K tích lũy theo độ dài ngữ cảnh | V10 C |

## 3. Phát hiện ÂM / NULL / giới hạn

| # | Phát hiện | Chi tiết | Nguồn |
|---|---|---|---|
| N1 | Không phổ quát với mọi mô hình | SmolLM2-1.7B thua ở W2g64 (+0,51) và W3g64. Chưa có giải thích cơ chế (có thể độ phân tán Fisher giữa các hàng hẹp) | V10 |
| N2 | Không có lợi ở 4 bit | W4: ≈0 trên mọi mô hình; Llama-3-8B W4g128 +0,0005 (n.s.); 13B AWQ W4 thua nhẹ (+0,003, có ý nghĩa) | V10, V12, V13 |
| N3 | W2g128 là chế độ sụp | PPL hàng trăm đến hàng nghìn cho mọi phương pháp. Thắng ở đây vô nghĩa và không được dùng làm claim | V10, V12 |
| N4 | Trọng số MSE (không Fisher) sụp | `tier_row_mse` sụp ở mọi ô, nên Fisher-output là cần thiết | V10 |
| N5 | **tier đơn thua SliM-LLM ở Qwen2.5-3B W2g64** | +0,32 (V13 H-SLIM: không non-inferior). Phân bổ 2-D (P7) mới vượt được SliM | V13 |
| N6 | FORQ: chọn calibration theo Fisher là null | Không hơn chọn ngẫu nhiên, theo margin hay on-policy (mọi p ≥ 0,14). Lợi ích đến từ miền dữ liệu, không từ cách chọn | V10 B |
| N7 | Sigma-delta cho KV | Trên K sụp (PPL 10⁴): error feedback làm softmax bị chiếm bởi vài key; cơ chế ở `KV_SD_MECHANISM.md`. Trên V an toàn nhưng không thắng | V10 C |
| N8 | **H-SPEED đăng ký trước: trượt** | Lần đo trước khi khóa: W2g64 RTX 1,216, L4 1,241 (trượt); W3g128 đạt. Chỉ đạt sau 2 vòng tối ưu sau khóa: không gian autotune mở rộng (uniform cũng nhanh hơn khoảng 20%), chọn cấu hình ở mức cả lớp cho cả hai kernel, kernel giữ mặt phẳng 2 bit theo thứ tự hàng gốc. **Bài phải báo cáo cả hai lần đo.** L4 W3g128 chỉ dư khoảng 0,7%. E2E và M = 8/32 chưa đo lại với kernel mới | V14 |
| N9 | T1 không đạt phần cross-row | Tỷ lệ cross-row trung vị 0,318 > 0,2. Xấp xỉ "ΔL = ½ Σ f_r E_r, các hàng độc lập" chỉ đúng về thứ hạng, không đúng về độ lớn | V14 T1 |
| N10 | Phi-3.5 W3g128 zero-shot không cải thiện | −0,10 điểm (n.s.) | V12 HZ |
| N11 | Tương tác giữa các block (CNRG) | Mô hình cộng tính chỉ đạt R² 0,87–0,89; thêm tương tác cặp đạt 0,99; block cuối chiếm phần lớn. Mới có trên 1 mô hình nhỏ với RTN | V10 D |
| N12 | Nhóm tier 64 không khả thi ở W2g64 | `tier_slim_tg64` bị bỏ qua trong job: chi phí cố định vượt ngân sách byte. Ô được quyết bằng tg128 (đã ghi trong RESULTS_V14) | V14 |
| N13 | Fisher 70B sau AWQ lệch nhiều so với không AWQ | Trên các hàng q/k/gate, sai khác L1 tương đối trung vị 0,50, lớn nhất 11,2. Rotation lệch 0. Kỳ vọng là gần bằng (chỉ khác do clipping). **Chưa giải thích, cần kiểm tra** | V14 |

## 4. Trạng thái V14 (kết quả, 10/12)

| Giả thuyết | Kết quả |
|---|---|
| H-70B | 3/3 cặp đã có đều thắng. Cặp thứ 4 (tier_rtnq vs awq_rtn) đang chạy bù dưới tên `v14-l70-a2` (lần đầu bị tắt vì hết RAM, A48). Kết quả xem mục 5 |
| H-70B-ZS | Không kém hơn, +2,70 điểm |
| VAL-70B | Cả 3 số đều nằm trong ngưỡng |
| H-2D | **HOLDS** (4/4) |
| H-SEED8B | **HOLDS** |
| H-SPEED | Xem N8 |
| T1 | ρ đạt, phần cross-row trượt |
| T2, T3, T4 | Chưa phân tích (`theory_v14.py`) |

## 5. Cặp còn lại của H-70B

_(Điền khi `v14-l70-a2` xong.)_

---

## 6. Việc còn mở (theo ưu tiên)

1. **H-2D-b ở W2g64 cùng byte:** chạy tier đơn ở đúng ngân sách byte của SliM, hoặc tier_slim ở ngân sách của tier, để tách công lao của 2-D khỏi phần byte dư.
2. **N13:** kiểm tra Fisher 70B sau AWQ. So từng tensor f_A với f_G trên q/k/gate: có phải do clipping không, hay có lỗi trong đường offload + AWQ replay?
3. **Bench tốc độ đầy đủ với kernel mới:** M = 8/32, 13B và 70B, decode E2E. E2E hiện vẫn dùng biến thể 2 với cấu hình cố định.
4. **T2–T4** (`theory_v14.py`): lý thuyết vì sao Fisher đầu ra × D-R theo hàng là tối ưu. Phần cross-row cần mô hình hóa thêm (N9).
5. **N1, SmolLM2:** kiểm tra giả định về độ phân tán Fisher giữa các hàng.
6. **70B với nhiều seed hơn** (hiện chỉ seed 0), và 2-D cho 70B.

## 7. Cách chạy lại

- **Code:**
  - `experiments/qlab/qlab.py`: lõi, gồm quantizer, Fisher, D-R, tier, AWQ, rotation, SliM và offload engine.
  - `jobs.py`: các loại job.
  - `tier_slim.py`, `speed.py`: phân bổ 2-D và kernel Triton.
  - `build_jobs.py` ghép mọi thứ thành một script Kaggle.
- **Release:** `python3 experiments/qlab/release.py`. Script chạy toàn bộ test (qlab, jobs smoke, tier_slim, offload, gate, speed, plan gate) rồi mới ghi `release/` (gitignored). Kernel Kaggle **chỉ** được dựng từ `release/`.
- **Plan và phân tích:**
  - `make_plan_v14.py` sinh `plan_v14.json`.
  - `analyze_v14.py` sinh `RESULTS_V14.md`. Test: `test_analyze_v14.py`.
- **Kết quả:** `experiments/results/<job id>/`, gồm `results.jsonl`, `nll_*.pt` (NLL từng cửa sổ, dùng cho bootstrap ghép cặp), `provenance.json` (sha256 của calibration và eval) và `alloc_*.pt`. File `dr_curves*.pt` lớn nên bị gitignore.
- **Dữ liệu và mô hình trên Kaggle:**
  - Dataset công khai `acc21/qlab-assets` (không sửa) và `acc21/qlab-shared-v14` (dữ liệu đã tokenize sẵn, zero-shot).
  - Trọng số Llama và Qwen (giấy phép hạn chế) chỉ nằm trong kernel **private** của từng tài khoản: `qlab-m-llama3-70b-p0..p9` (định dạng theo lớp, có sha256), `qlab-m-llama3-8b`, `qlab-m-qwen25-3b`, `qlab-zs-data`.
- **Tài khoản:** token nằm ngoài repo, tuyệt đối không commit. Repo công khai, nên tên tài khoản được hook pre-commit ẩn danh thành acc01..acc30.

## 8. Bẫy hạ tầng cần nhớ (chi tiết ở LESSONS A40–A48)

- **Máy RTX PRO 6000 trên Kaggle:**
  - 95 GB GPU; giới hạn bộ nhớ container khoảng 188 GB.
  - `/kaggle/input` là gcsfuse, đọc tuần tự với nhiều luồng đạt khoảng 1,1 GB/s.
  - **File ghi vào `/tmp` vẫn bị tính vào bộ nhớ container.**
- **Bộ nhớ ghim (pinned) không trả lại hệ điều hành** cho tới khi tiến trình kết thúc (bộ nhớ đệm host của CUDA). Chỉ ghim bộ đệm sống suốt job.
- **70B:**
  - Snapshot và khôi phục trọng số phải đọc lại file nguồn. Biến đổi AWQ được ghi lại rồi phát lại khi khôi phục, cho kết quả trùng từng bit; không chép 141 GB.
  - Để trống 50 GB trên GPU và bật `expandable_segments`.
  - Zero-shot dùng lô 65 536 token.
- **Lần chạy thử phải dùng đúng kích thước thật cho mọi bước:** batch đầy, snapshot toàn bộ lớp. Chạy thử 2 lớp hoặc 20 câu đã bỏ sót 4 lỗi hết bộ nhớ.
- **Log `memory.stat` (anon/file/shmem)** ở ranh giới mỗi bước. Phiên bị tắt vì hết RAM sẽ không để lại traceback.
- **Mỗi phiên Kaggle tốn khoảng 15 phút quota** dù chỉ chạy 2 phút. Hãy gom các lần đo vào một phiên.
- **Tài khoản không chạy được L4/RTX:** thường do (a) chưa chấp nhận luật của cuộc thi dùng để xin máy (`gemma-4-developer-agent` cho L4, `generalist-gaming-agent` cho RTX), hoặc (b) tài khoản đang bận phiên của project khác (giới hạn 5 phiên). Không phải bị Kaggle chặn.

## 9. Chi phí GPU

| Mục | GPU-giờ |
|---|---|
| Các job kết quả V14 | khoảng 32 (dự toán) |
| Các lần tắt vì hết bộ nhớ 70B (mục 8) | khoảng 3 |
| Vòng tối ưu kernel | khoảng 4,2 |
| Chạy bù L70-A | khoảng 2,5 |

Quota còn lại sau V14 (10/12):
- Hai tài khoản bận project khác còn khoảng 26 giờ mỗi tài khoản.
- Tài khoản dùng cho lần chạy bù: khoảng 2,9 giờ.
- Hai tài khoản 70B: khoảng 3,8 giờ mỗi tài khoản.
- Các tài khoản còn lại gần như 0. Quota được làm mới hàng tuần.

---

## 10. Các giả thuyết đã đăng ký, theo phiên bản

| Phiên bản | Giả thuyết (khóa trước khi chạy) | Kết quả |
|---|---|---|
| V10 | tier thắng best-GPTQ ở cùng byte trên Qwen3 và SmolLM2 | Có, ở Qwen3 (2–3 bit). Không phổ quát: SmolLM2 thua 2 ô |
| V11 C1 | Thắng trên từng ô xác nhận (mô hình chưa thấy, ≥ 2 seed) | Phần lớn các ô HOLDS (Qwen2.5-3B, Phi-3.5) |
| V11 C2 | Trung vị ΔNLL gộp < 0 trên các ô xác nhận | HOLDS (17/18 âm) |
| V12 H8 | Llama-3-8B: ≥ 3/4 ô thắng | Không đạt (2 thắng; W4 hòa; W2g128 sụp) |
| V12 HZ | Zero-shot: tier ≥ GPTQ | HOLDS (7/8) |
| V13 H-ORTH-AWQ / ROT / RTN | tier cộng thêm được trên AWQ / rotation / RTN | AWQ không đạt (1 thua ở W4); ROT và RTN HOLDS |
| V13 H-SLIM | tier không kém SliM-LLM | Không đạt (thua Qwen2.5-3B W2g64) |
| V13 H-13B, H-DET | 13B; Fisher tất định | HOLDS |
| V14 H-70B | Llama-3-70B: ≥ 3 thắng, 0 thua trên 4 cặp | 3/3 cặp đã có đều thắng; cặp thứ 4 xem mục 5 |
| V14 H-70B-ZS | Zero-shot 70B không kém hơn | HOLDS (+2,7 điểm) |
| V14 H-2D | tier × SliM thắng SliM (≥ 3/4 ô) | HOLDS (4/4) |
| V14 H-SEED8B | Lợi thế 8B bền qua 3 seed | HOLDS |
| V14 H-SPEED | Kernel ≤ 1,05 × uniform ở M = 1 | Lần đăng ký trước trượt ở W2g64; đạt sau khi khóa protocol (N8) |
| V14 T1 | ΔL ≈ ½ Σ_r f_r E_r (ρ ≥ 0,8; cross-row ≤ 0,2) | ρ đạt (0,90); cross-row trượt (0,32) |

## 11. Suy luận: vì sao phương pháp hoạt động, và vì sao có lúc không

Các ý dưới đây là diễn giải của tôi. Chúng nhất quán với dữ liệu nhưng **chưa được kiểm định riêng**, trừ chỗ có ghi.

1. **Cơ chế cốt lõi: độ nhạy của các hàng rất không đều.**
   - Khai triển bậc hai quanh trọng số gốc cho ΔL ≈ ½ Σ_r f_r · E_r, với f_r là Fisher của đầu ra hàng r và E_r là sai số lượng tử của đầu ra hàng đó (đo trên dữ liệu calibration).
   - Khi f_r phân tán mạnh giữa các hàng (đuôi dày), dồn bit cho hàng nhạy và bớt bit ở hàng ít nhạy giảm ΔL nhiều hơn chi phí 20 bit/hàng của sổ byte.
   - Waterfilling trên đường cong D-R đo thật là lời giải tối ưu của bài toán tách được: min Σ f_r E_r(b_r), ràng buộc Σ b_r ≤ B.
   - T1 xác nhận xếp hạng (ρ = 0,90). Điều này giải thích vì sao phân bổ đúng thứ tự dù độ lớn chưa chính xác.

2. **Vì sao lợi thế giảm dần khi tăng bit:**
   - E_r(b) giảm theo hàm mũ khi b tăng (khoảng 4× mỗi bit).
   - Ở 4 bit, mọi hàng đã có sai số nhỏ, nên chuyển bit giữa các hàng gần như không đổi được tổng ΔL, trong khi vẫn trả chi phí hoán vị và tier id. Đó là N2: hòa hoặc thua nhẹ.
   - Hệ quả thiết kế: chỉ bật tier khi ngân sách ≤ 3,2 bpw. Hoặc giảm phần phụ phí, ví dụ bỏ hoán vị bằng cách nhóm hàng theo block cố định.

3. **Vì sao Fisher, không phải MSE (N4):**
   - Theo MSE, mọi hàng có trọng như nhau, nên bit bị dồn vào hàng có trọng số lớn hoặc khó lượng tử. Đó thường không phải hàng quan trọng với đầu ra.
   - Hàng có MSE thấp nhưng nằm trên đường dẫn quan trọng (q/k của head chú ý mạnh, các kênh outlier) bị bỏ đói bit, nên mô hình sụp.
   - Fisher đầu ra đo đúng đại lượng cần tối thiểu.

4. **Vì sao trực giao với AWQ và rotation:**
   - AWQ và rotation thay đổi **phân phối** trọng số trong từng hàng, tức hình dạng của E_r(b). tier thay đổi **số bit** của từng hàng. Hai việc này tác động lên hai trục khác nhau.
   - Rotation làm phân phối trong hàng gần Gaussian và đồng đều hơn, nhưng không làm f_r đồng đều. Vì vậy lợi thế của tier trên nền rotation còn lớn, ví dụ 70B: 7,25 → 4,62.
   - GPTQ trên nền rotation ở 70B kém bất thường (7,25 so với 5,28 khi không rotation). Có thể rotation ngẫu nhiên tương tác xấu với act-order và nhóm g128 ở 70B. Cần kiểm tra trước khi đưa vào bài.

5. **Vì sao 2-D (tier × SliM) mạnh ở 2 bit:**
   - SliM phân bổ theo **nhóm cột**, dựa trên độ nổi bật của kích hoạt đầu vào. tier phân bổ theo **hàng**, dựa trên độ nhạy của đầu ra.
   - Ở 2 bit, cả hai trục đều có phân tán lớn. Ma trận độ nhạy xấp xỉ hạng 1 (cột × hàng), nên phân bổ 2-D xấp xỉ tốt hơn hẳn phân bổ 1-D.
   - N5 (tier đơn thua SliM ở Qwen W2g64) cho thấy trục cột quan trọng hơn trục hàng ở mô hình đó. P7 cho thấy kết hợp cả hai vượt từng cái riêng.
   - **Cảnh báo:** một phần lợi thế ở W2g64 trong H-2D-b có thể đến từ phần byte dư (mục 6.1).

6. **Vì sao SmolLM2 thua (N1):** có hai giả thuyết, chưa kiểm tra.
   - (a) Fisher theo hàng của SmolLM2 phẳng hơn, nên phụ phí sổ byte nuốt hết lợi ích.
   - (b) Đường cong D-R đo trên C4 không chuyển được sang WikiText2 với mô hình này.
   - Phép thử: tính hệ số Gini hoặc tỷ lệ đuôi của f_r cho từng mô hình, rồi xem có tương quan với ΔNLL qua các mô hình không. Nếu có, đó là tiêu chí để biết trước khi nào nên dùng tier.

7. **Vì sao cross-row lớn (N9):**
   - Sai số của các hàng trong cùng ma trận cộng dồn qua các lớp sau, qua chuẩn hóa và attention softmax. Như vậy số hạng chéo E[δy_r δy_s] khác 0, nhất là giữa các hàng cùng head.
   - Hệ quả: một bộ phân bổ xét tương quan theo khối (block-diagonal Fisher theo head) có thể tốt hơn. Kết quả CNRG ở V10 (tương tác cặp có hệ thống, hỏng chồng hỏng) cùng chiều với điều này.

8. **Vì sao calibration cùng miền quan trọng hơn cách chọn mẫu (N6, P13):** Fisher và đường cong D-R phụ thuộc phân phối đầu vào. Đổi miền thay đổi f_r nhiều hơn mọi cách chọn mẫu bên trong cùng một miền.

## 12. Hướng phát triển (ưu tiên theo giá trị cho bài và chi phí)

**Ngắn hạn, để hoàn thiện bài:**
1. **So sánh 2-D ở đúng cùng byte tại W2g64** (mục 6.1). Rẻ: 2 mô hình × 3 seed, có thể tái dùng đường cong D-R đã lưu.
2. **Làm rõ N13** (Fisher 70B sau AWQ) bằng phân tích trên CPU, từ file `alloc` và Fisher đã lưu nếu có; nếu không thì một phiên 70B ngắn.
3. **Bench tốc độ đầy đủ với kernel mới:** M = 1/8/32, 8B/13B/70B, E2E tokens/s. Báo cáo thẳng cả hai lần đo trước và sau khi khóa protocol.
4. **Viết phần lý thuyết:**
   - Định lý: với ΔL tách được theo hàng và E_r(b) lồi, giảm dần, waterfilling cho lời giải tối ưu. Kèm cận sai số khi có tương quan chéo, đo bằng tỷ lệ cross-row.
   - T1 đã cho dữ liệu thực nghiệm.

**Trung hạn, để mở rộng:**
5. **Fisher theo khối (per-head):** phân bổ có xét tương quan trong head, nhắm vào N9.
6. **Tiêu chí trước khi chạy:** dự đoán lợi ích của tier từ độ phân tán của f_r (giải thích N1); có thể thành một phần bài.
7. **Giảm phụ phí sổ byte:** gán tier theo block 16–32 hàng liền kề thay vì hoán vị tự do. Mất một ít độ linh hoạt nhưng bỏ được 16 bit/hàng, có thể giúp ở W4 và ở kernel.
8. **2-D cho 70B và nhiều seed 70B,** khi có quota: 70B chạy ổn với offload engine, khoảng 2–4 giờ mỗi job.
9. **Kết hợp với lượng tử vector hoặc codebook** (QuIP#, AQLM) ở 2 bit: phân bổ số codebook hoặc độ dài mã theo hàng bằng cùng tiêu chí Fisher.

**Dài hạn, hướng nghiên cứu khác:**
10. **KV cache:** ngân sách bit cho K tăng theo độ dài ngữ cảnh (P14) kết hợp phân bổ theo head bằng Fisher, cùng khung lý thuyết với tier.
11. **Phân bổ giữa các lớp có tương tác** (từ CNRG): mô hình cặp cho các block đầu và cuối.
12. **Chọn tập calibration:** bỏ FORQ (N6); tập trung vào khớp miền giữa dữ liệu calibration và tác vụ.

## 13. Rủi ro cho bài (người review có thể hỏi)

- **H-SPEED sau khi khóa protocol** và baseline được tinh chỉnh lại: phải công khai đầy đủ (N8).
- **Calibration C4, đánh giá WikiText2:** khác với nhiều bài dùng calibration WikiText2. Số tuyệt đối vì vậy cao hơn bảng công bố, nhưng các so sánh nội bộ cùng điều kiện.
- **Phụ phí sổ byte:** đã tính đủ, nên đây là điểm mạnh nếu trình bày rõ.
- **70B chỉ có 1 seed;** H-12 (H8 của V12) không đạt như đã khóa. Phải báo cáo trung thực.
- **SmolLM2 và Phi-3.5 W3:** các phản ví dụ cần nêu trong phần giới hạn.
