# Kế hoạch nghiên cứu V2 — Quantization AI

Ngày: 2026-12-12. Nhánh: `claude/trusting-hopper-fp1hhu`. Kế thừa toàn bộ quy tắc vận hành của V1 (`plan_v1/README.md`, `quy_tac_van_hanh`): token không vào repo/log, tài khoản ẩn danh `v1accN`, **1 job GPU/tài khoản tại một thời điểm**, RTX PRO 6000 internet tắt, cách ≥ 1.5 s giữa các lệnh Kaggle API, không huỷ kernel RUNNING/UNKNOWN.

## 0. Vì sao có V2

| Bằng chứng | Kết luận |
|---|---|
| W0-02 (`plan_v1/w0/W0-02/`) | SDV-KV trùng ~70–75%, FRHTQ trùng ~80% với công trình đã có → cả hai bị loại khỏi lịch GPU (D-V1-03). |
| Falsifier SDV, Qwen3-1.7B (`plan_v1/w2/W2-SDVF/`) | Ở 2 bit, sigma-delta **tệ hơn** RTN (tỉ số lỗi 1.256); luật hồi sinh thất bại → SDV-KV vẫn bị loại (D-V1-06). |
| F1 (`f1/F1_REPORT.md`) | Gate đăng ký trước **ĐẠT**: các checkpoint cùng gắn nhãn "4-bit" trải từ 3.999 → 4.798 bpw linear và 4.42 → 6.00 bpw toàn mô hình. |
| Sàng lọc novelty V2 (`novelty_screen_v2.md`, 32 dòng) | C2 (key nhạy đuôi score) và C3 (bản đồ dễ vỡ của mô hình lai) bị loại (~75–80%). C1 + C4 + C5a sống ở dạng **định luật**, không phải phương pháp (~60–65%). |

V2 có **hai hướng độc lập**. Mỗi hướng có một cổng loại bỏ chạy bằng CPU (0 GPU-h) trước khi dùng GPU.

---

## Hướng A — "Byte-exact Pareto": thứ hạng có đảo khi trục x là byte thật?

**Câu hỏi.** Các bài báo so sánh phương pháp lượng tử ở "cùng 4 bit". Nhưng F1 cho thấy chi phí lưu trữ thật lệch tới 0.8 bpw (linear) và 1.6 bpw (toàn mô hình). Khi vẽ lại chất lượng theo byte serialized, có cặp phương pháp nào **đảo thứ hạng** không?

**Cái mới (sau khi trừ prior art).** Chỉ riêng bảng chi phí phụ thì **không mới**: EXL2/llama.cpp đã báo bpw thật, QuIP#/AQLM đã tính codebook. Phần đóng góp gồm:
1. Một chuẩn đếm byte tái lập được, có hai trục: linear-bpw và whole-model-bpw.
2. Một Pareto chung: cùng một forward bf16, cùng bộ đánh giá, cùng tokenizer.
3. Bằng chứng đảo thứ hạng. Nếu không có lần đảo nào → thu gọn thành phụ lục protocol.

**Thiết kế đo.** Mọi checkpoint được giải lượng tử về W dày (`f2/dequant.py`, PyTorch/numpy thuần) rồi chạy **một** forward Llama-3.1-8B bf16 chung. Khác biệt chất lượng vì vậy chỉ đến từ giá trị đã lưu, không đến từ kernel. Không cần gptqmodel/autoawq/llama.cpp trên ảnh Py3.13 offline.

- Checkpoint (16, đều là Llama-3.1-8B-Instruct): GPTQ×2, AWQ×2, AutoRound 4b, NVFP4×2, MXFP4 (FPQuant), bnb-nf4, unsloth-dynamic, HQQ, AQLM 2x8 và 1x16, GGUF Q4_K_M / Q4_K_S / IQ4_XS / Q3_K_M / IQ2_M / Q2_K, cùng tham chiếu BF16. EXL2 và QTIP là tuỳ chọn (A-opt), chỉ làm nếu viết được bộ giải lượng tử kiểm chứng.
- Đánh giá: PPL WikiText-2 test và C4-val (1100 tài liệu đã khoá ở `plan_v1/w1/W1-01`), ctx 2048, stride 2048; thêm KL(token) so với BF16 trên 512 chuỗi C4-val.
- **Định nghĩa "đảo" (đăng ký trước):** cặp (A, B) sao cho A tốt hơn B ở cùng bit danh nghĩa, nhưng trên trục byte serialized B nằm trên front nội suy của A với khoảng cách ≥ 1% PPL (hoặc ≥ 2% KL). Đánh giá riêng trên từng trục: linear và whole-model.

| Job | Loại | Phụ thuộc | Ước tính | Trần | Gate |
|---|---|---|---|---|---|
| A0 kiểm bộ giải lượng tử trên checkpoint thật (layer 0, so với BF16) + smoke toàn đường ống | CPU container | — | xong | — | **ĐẠT** 13 định dạng (`f2/dequant_check_o_proj.json`); AQLM lỗi lớp cao do PV-tuning nhưng khớp từng dòng với mã tham chiếu `aqlm.utils`; MXFP4 cần chia 3 (quy ước fp_quant). Smoke `tests/smoke_f2_eval.py` ĐẠT |
| A1 dàn checkpoint lên Kaggle (6 kernel CPU có internet, ≤ 3 checkpoint/kernel) | CPU, v1acc1 | A0 | 2–3 h wall | — | sha256 manifest đủ |
| A2 PPL + KL của 16 checkpoint + BF16 | **GPU** | A1 | 4 GPU-h | 6 | **G-A: ≥ 1 lần đảo** → tiếp A3; 0 lần → dừng, chỉ viết protocol |
| A3 kiểm độ bền: 2 tác vụ downstream (ARC-c, HellaSwag dàn offline) cho các cặp đảo | **GPU** | G-A | 3 GPU-h | 6 | đảo vẫn giữ trên ≥ 1 tác vụ |

**Trần hướng A: 12 GPU-h.**

---

## Hướng B — Định luật tương quan lỗi KV theo token (C1 + C4 + C5a)

**Câu hỏi.** Lỗi đọc attention là ‖Σ_t a_t e_t‖. Nếu lỗi lượng tử e_t của các token giống nhau **tương quan dương**, lỗi tăng theo Σa (không bị trung bình hoá). Nếu lỗi được khử tương quan, lỗi chỉ tăng theo ‖a‖₂, và giảm dần khi attention lan rộng ở ngữ cảnh dài. Prior art (AATC 2608.14191, 2611.38968) **giả định** lỗi độc lập theo token. Kết quả về độ dài ngữ cảnh trong tài liệu đang mâu thuẫn: 2505.20276 thấy lỗi tích luỹ, 2609.04098 thấy lỗi bị "rửa trôi".

**Đại lượng đo:** ρ_eff = E_q‖Σ_t a_t e_t‖² / E_q Σ_t a_t²‖e_t‖². Lỗi độc lập cho ρ_eff ≈ 1; lỗi tương quan dương cho ρ_eff ≫ 1.

**Cái mới.** "Dither trên KV" đã có (WitCert 2607.28699, HyperQuant 2606.23406) nên **không** phải đóng góp. Đóng góp là:
1. ρ_eff đo được trên từng head, dự đoán **khi nào** khử tương quan có lợi. Điều này cũng giải thích vì sao dither của HyperQuant đổi dấu khi kết hợp QJL.
2. Dự đoán dấu và độ dốc của ΔNLL theo vị trí từ phép đo ở 2K token.
3. Với dither trừ theo vị trí (không tốn byte), phép hiệu chỉnh sinh của 2605.26266 cho key trở thành **chính xác** thay vì xấp xỉ Taylor.

**Cảnh báo headroom (ghi trước).** Trên Qwen3-1.7B, phía V ở 2 bit chỉ cách FP khoảng 0.13 PPL, nên lợi ích phía V có trần thấp. Giá trị của hướng B nằm ở định luật và ở phía key/ngữ cảnh dài, không nằm ở PPL phía V. Falsifier SDV vừa cho thấy tự tương quan bậc 1 của attention thấp: chỉ 1.6% hàng có ρ₁ ≥ 0.68. Đó là thông tin về a, chưa phải về e; B0 sẽ đo trực tiếp e.

| Job | Loại | Phụ thuộc | Ước tính | Trần | Gate (đăng ký trước) |
|---|---|---|---|---|---|
| B0 đo ρ_eff theo (layer, KV head), RTN 2/3/4 bit cho K và V, so với dither 3 seed; 3 mô hình (Qwen3-1.7B, Llama-3.2-3B, Qwen3.5-4B), dùng lại bộ chụp attention của falsifier V1 | **CPU Kaggle** | — | 1 h/mô hình | 0 GPU-h | **G-B0 (đúng như `kernels/b0_rho_eff.py` tính, ở 2 bit):** *loại B* nếu (i) không mô hình nào có ≥ 10% head với ρ_eff(RTN) > 1.5 ở phía V hoặc K, **hoặc** (ii) dưới 2/3 mô hình có dither thắng RTN (tỉ số lỗi đọc trung bình 3 seed < 1 − 2σ_seed, phía V hoặc phía K chính xác) |
| B1 PPL với KV 2/3 bit kiểu KIVI (K per-channel, V per-token, cùng byte): RTN vs dither theo vị trí, 3 seed | **GPU** | G-B0 | 4 GPU-h | 6 | **G-B1**: dither thắng RTN quá nhiễu seed trên ≥ 2/3 mô hình **và** Spearman(lợi ích theo layer, ρ_eff theo layer) ≥ 0.5 |
| B2 phía key: RTN, RTN + Taylor (2605.26266), dither + hiệu chỉnh chính xác; đo PPL, khối lượng attention trên key lượng tử, max_t q·e_t | **GPU** | G-B0 (song song B1) | 2 GPU-h | 3 | **G-B2**: dither + chính xác < RTN + Taylor quá nhiễu seed |
| B3 định luật độ dài: 2 mô hình × 3 bộ lượng tử (W4, KV2, KV2 + dither); fit ở 2K, kiểm ở 8–32K | **GPU** | G-B1 hoặc G-B2 | 8 GPU-h | 12 | **G-B3**: Spearman(độ dốc dự đoán, độ dốc đo) ≥ 0.5 và sai dấu ở ≤ 1/6 ô |

**Trần hướng B: 21 GPU-h.** Nếu G-B0 trượt, B dừng ở 0 GPU-h.

---

## Lịch (sóng) và song song

```
Sóng 0 (đã xong 12/12, CPU) : F1 ✔, novelty V2 ✔, falsifier SDV (Qwen3-1.7B ✔; 4B, 3B đang chạy)
Sóng 1 (CPU, 0 GPU-h)       : A0 ─► A1 (v1acc1, slot CPU)   ‖   B0 (3 mô hình, CPU)
Sóng 2 (GPU)                : A2 (tài khoản GPU #1)          ‖   B1 → B2 (tài khoản GPU #2)
Sóng 3 (GPU)                : A3 (nếu G-A)                   ‖   B3 (nếu G-B1/G-B2)
Sóng 4 (CPU)                : viết bài, gói artifact tái lập
```

**Tổng trần: 33 GPU-h + 10% dự phòng = 36 GPU-h** (V1 cũ: 120). Mọi gate trượt đều cắt phần GPU phía sau.

## Cần bao nhiêu tài khoản Kaggle

- Đỉnh song song GPU = **2 job** (A2 ‖ B1 ở sóng 2; A3 ‖ B3 ở sóng 3). Với luật 1 job GPU/tài khoản, cần **đúng 2 tài khoản có GPU (RTX)**. Quota 36 GPU-h chia cho 2 tài khoản (~30 h/tuần mỗi tài khoản) xong trong 1 tuần.
- Hiện có 1 tài khoản GPU (v1acc1). Nếu chỉ có 1, kế hoạch vẫn chạy được nhưng tuần tự: ~36 GPU-h > quota 30 h/tuần, nên kéo sang tuần sau (quota làm mới 2026-12-19).
- CPU: 3 tài khoản còn lại đủ cho B0, A1 và các job phụ (mỗi tài khoản tối đa 5 phiên CPU; v1acc1 đang dùng chung với phiên khác).
- **Cần thêm 1 tài khoản GPU.** Cách: một trong v1acc2–4 xác minh số điện thoại trên Kaggle (để bật GPU), rồi vào cuộc thi `generalist-gaming-agent` và chấp nhận luật (để có grant RTX PRO 6000).

## Rủi ro và cách xử lý

| Rủi ro | Xử lý |
|---|---|
| Bộ giải lượng tử sai layout → so sánh vô nghĩa | A0 kiểm từng định dạng trên tensor thật so với BF16 trước khi tốn GPU; định dạng trượt bị loại, không đoán |
| Tham chiếu BF16 là mirror (unsloth), không kiểm được hash với meta-llama | Ghi SA-03; khi giấy phép Llama được duyệt thì đối chiếu sha256 với bản gốc |
| Hàng đợi RTX dài (probe V1 đã chờ > 35 phút) | Đẩy job GPU ngay khi CPU gate xong; chỉ huỷ khi chắc chắn QUEUED; không tự rơi xuống T4/L4 |
| Headroom phía V nhỏ | Báo cáo định luật dù lợi ích PPL nhỏ; phía key (B2) và ngữ cảnh dài (B3) là nơi kỳ vọng lợi ích |
| Trùng prior art xuất hiện sau | Quét lại novelty trước sóng 4; dùng ngưỡng 70% như V1 |

## Truy vết

- F1: `f1/f1_bytes_audit.py`, `f1/checkpoints.json`, `f1/f1_results.csv`, `f1/F1_REPORT.md`
- F2 code: `f2/dequant.py`, `f2/test_dequant.py`, `f2/dequant_check_*.json`
- Novelty V2: `novelty_screen_v2.md`, `novelty_screen_v2.csv`
- Quyết định: `plan_v1/DECISION_LOG.md` (D-V1-06..08), từ đây ghi tiếp ở `DECISION_LOG_V2.md`
