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
