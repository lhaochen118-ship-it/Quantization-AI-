# Lỗi và cách làm tốt của phiên Plan V1/V2 (12–13/12/2026): định dạng `experience_faults/`

- Thư mục `experience_faults/` nằm trên các nhánh khác (ví dụ `claude/adoring-knuth-kq9at3`), chưa có trên nhánh này. Các mục dưới đây viết đúng định dạng `NEW-<yyyymmdd>-<n>`. Cột "File đích" cho biết mục thuộc file chủ đề nào khi gộp.
- Trước mỗi thao tác vận hành, grep cả file này lẫn `experience_faults/`.

| ID | File đích |
|---|---|
| NEW-20261212-1 … 4 | experiences_kaggle_platform.md |
| NEW-20261212-5 … 9 | experiences_code.md |
| NEW-20261212-10 | experiences_accounts.md |
| NEW-20261212-11, 12 | experiences_process.md |
| NEW-20261212-13 | experiences_research_method.md |
| NEW-20261212-14 | experiences_threads.md |

### NEW-20261212-1: Payload 150 KB trong env làm pip con chết với E2BIG
- **Nguồn:** `plan_v2/kernels/b0_rho_eff.py`, D-V2-05 · 12/12 15:59
- **Chuyện gì xảy ra:** B0 v1 trên 3 tài khoản CPU chết ngay khi `pip install`, vì biến `B0_DOCS_B64` (150 KB) bị kế thừa sang tiến trình con. Mất ~1 vòng hàng đợi CPU.
- **Nguyên nhân:** `kag.py build` chèn env thành `os.environ[...]=`, mà mọi subprocess đều kế thừa os.environ.
- **Quy tắc:** Không đưa payload > 100 KB vào env. Nếu buộc phải nhúng thì `os.environ.pop` ở dòng đầu, trước mọi subprocess. Test cục bộ dùng `B0_DOCS_FILE`.

### NEW-20261212-2: Import transformers của image trước khi nâng cấp → module lẫn phiên bản
- **Nguồn:** D-V2-07 · 12/12 16:22
- **Chuyện gì xảy ra:** B0 v2 ImportError. Script import transformers 5.20 của image, rồi pip cài 5.27.1 trong cùng tiến trình.
- **Quy tắc:** Kiểm phiên bản bằng `importlib.metadata.version`. Cài (offline: `--no-index --no-deps` các wheel transformers / huggingface_hub / tokenizers / safetensors / hf_xet) **trước** mọi import transformers.

### NEW-20261212-3: transformers 5.27.1 bật hub kernels mặc định; image RTX có gói `kernels` không tương thích
- **Nguồn:** D-V2-14 · 12/12 19:20
- **Chuyện gì xảy ra:** B1 v1 chết khi load model trên RTX. Mất ~1 h hàng đợi RTX. Smoke test CPU không bắt được, vì môi trường CPU cục bộ không có gói `kernels`.
- **Quy tắc:** Luôn đặt `os.environ["USE_HUB_KERNELS"]="0"` trước import và `from_pretrained(..., use_kernels=False)`. Smoke test phải mô phỏng đúng site-packages của image: cài cả gói `kernels` khi test.

### NEW-20261212-4: Hàng đợi RTX tầng `generalist-gaming-agent` 60–85 phút là bình thường
- **Nguồn:** D-V1-07, D-V2-08 · 12/12
- **Chuyện gì xảy ra:** Probe chờ ~85 phút; F2 eval ~1 h; B1 / R1 tương tự. Tất cả đều chạy xong.
- **Nguyên nhân:** RTX dùng chung qua grant cuộc thi.
- **Quy tắc:**
  - Không huỷ RUNNING/UNKNOWN.
  - ~~Job RTX QUEUED chỉ cân nhắc chuyển khi > 120 phút~~ — **thay bằng quy tắc chủ dự án 2026-12-13 (D-V3-03):** L4 x4 huỷ/đẩy lại khi QUEUED > 30 phút, RTX PRO 6000 khi > 40 phút; 3 lần timeout hoặc 3 lần đẩy lỗi thì đổi tài khoản (`plan_v1/ops/gpu_policy.py`).
  - Vì ngưỡng ngắn hơn thời gian chờ thường gặp, kernel phải resume-safe để đẩy lại không mất công.
  - Gom nhiều mô hình vào một kernel để trả phí hàng đợi một lần.
  - CLI không đọc được log khi RUNNING; kernel giới hạn 12 h. Ghi kết quả nối dần sau mỗi đơn vị.

### NEW-20261212-5: GGUFReader không đọc được file chỉ tải phần header
- **Nguồn:** `plan_v2/f1/f1_bytes_audit.py`
- **Quy tắc:** Đếm byte GGUF bằng parser header tự viết (đọc metadata KV + bảng tensor), không dùng GGUFReader trên file bị cắt.

### NEW-20261212-6: MXFP4 (FP-Quant) lệch hệ số 3
- **Nguồn:** `plan_v2/f2/dequant.py`; fp_quant 0.3.2 linear.py L196
- **Quy tắc:** Scale E8M0 là 2^(e−127)/3; trọng số ở miền Hadamard-32, nên phải áp W @ H. Mọi dequantizer mới phải kiểm trên tensor thật so với BF16 (rel, cos) trước khi dùng.

### NEW-20261212-7: Ngưỡng test cứng làm fail giả (IQ2_M)
- **Chuyện gì xảy ra:** o_proj trong file IQ2_M thực ra lưu dạng IQ3_S, nên sai số thấp hơn ngưỡng dưới.
- **Quy tắc:** Ngưỡng test theo **kiểu tensor thật** đọc từ header, không theo nhãn file. Ngưỡng dưới nới về 0.03.

### NEW-20261212-8: Tên tensor GGUF thiếu ".weight" trong smoke test
- **Quy tắc:** Ánh xạ tên GGUF ↔ HF qua một hàm duy nhất có test, chấp nhận cả hai dạng.

### NEW-20261212-9: autoround-2b cho PPL 2102 dù layer 0 đúng (CHƯA SỬA)
- **Nguồn:** `plan_v2/f2/F2_REPORT.md`
- **Quy tắc:** Kiểm dequant **mọi lớp** (rel/cos theo lớp) chứ không chỉ layer 0. Checkpoint có PPL bất thường (> 3× BF16) thì loại khỏi phân tích, ghi rõ, rồi điều tra.

### NEW-20261212-10: Suýt commit RUNBOOK chứa tên tài khoản thật lên repo công khai
- **Quy tắc:** Mọi file vận hành có tên thật chỉ để ở scratchpad. Trước mọi commit, `git diff --cached | grep -Eic -f <scratchpad>/secrets/names_regex` phải bằng 0. Regex gồm tên thật, tiền tố token Kaggle và mẫu token HF. Khi có tài khoản mới phải thêm tên vào regex ngay.

### NEW-20261212-11: Ghi số vào log trước khi đọc output ("0 flips" thay vì 8)
- **Quy tắc:** Chỉ ghi số liệu sau khi đã in và đọc output thật. Sửa ngay bằng một dòng đính chính.

### NEW-20261212-12: Giờ trong decision log bị ước lượng sai (16:20 thay vì 15:55/15:59)
- **Quy tắc:** Lấy giờ từ `date -u` hoặc từ timestamp của log/kernel, không ước lượng.

### NEW-20261212-13: Lượng tử KV mô phỏng (không có cửa sổ residual FP) phóng đại khoảng cách PPL
- **Nguồn:** so `plan_v2/b1` (mô phỏng: Qwen3-1.7B K16V2 18.63 so với fp 16.33) với `experiments/qlab_docs/KV_SD_MECHANISM.md` (B=128: 9.52 so với 9.39)
- **Quy tắc:** Mọi kết luận về KV cache phải có ít nhất một cấu hình cache thật (residual R, streaming) trước khi đưa vào bài. Mô phỏng chỉ dùng để sàng lọc.

### NEW-20261212-14: Kernel B0 bị kẹt hàng đợi CPU dùng chung, phải chạy bản sao `-r` trên tài khoản khác
- **Nguồn:** D-V2-10
- **Quy tắc:** Tài khoản CPU mà chủ dự án ghi "chỉ 1 phiên" thì coi như hàng đợi lâu. Job CPU gấp đặt trên tài khoản có slot CPU rảnh ngay từ đầu. Chỉ được nhân bản khi đã chờ > 1 h; ghi log; kết quả về trước được tính.

## Cách làm tốt (gộp vào `experience_good/`)
- Gate CPU 0 GPU-h trước mọi bước GPU (G-B0, F1) đã cắt B2 và B3, tiết kiệm ~12 GPU-h.
- Đăng ký trước phép lặp lại nhỏ (R1, ≤ 2 GPU-h) khi gate chính trượt nhưng có tín hiệu cục bộ mạnh: từ 1 mô hình thành 3 mô hình, rẻ và có kỷ luật.
- Cố định luật phân tích (F2 flip rule) trước khi có kết quả, và kiểm nó trên dữ liệu tổng hợp có cài sẵn hiệu ứng.
- Dither tất định theo (seed, layer, side), 3 seed, đo trên cùng các cửa sổ (paired): σ nhỏ, nên kết luận ở mức 5–69σ.
- Driver idempotent + `collect.py` + state JSON: lượt đánh thức nào cũng làm tiếp được sau giới hạn phiên.

### NEW-20261213-1: `now or time.time()` coi thời điểm 0 là "không có"
- **Nguồn:** test `plan_v1/ops/test_gpu_policy.py` · 13/12
- **Chuyện gì xảy ra:** Test timeout 20 phút không huỷ lần nào: `submit(now=0)` ghi `pushed_at` bằng giờ thật vì `0 or time.time()`.
- **Quy tắc:** tham số thời gian/số mặc định dùng `x if x is not None else ...`, không dùng `or`.

### NEW-20261213-2: Worker `multiprocessing` spawn chạy lại toàn bộ script chính
- **Nguồn:** `kernels/multi_gpu.py` · 13/12
- **Chuyện gì xảy ra (phòng ngừa):** Kernel Kaggle là một file script; spawn import lại `__main__` trong mỗi worker.
- **Quy tắc:** mọi việc chạy thật để trong `if __name__ == "__main__":`; worker là hàm cấp module (lambda không pickle được). `kag.wrap_gpu()` assert điều này. Đặt `CUDA_VISIBLE_DEVICES` trong worker trước lần gọi CUDA đầu tiên.

### NEW-20261213-3: Kiểm tra quyền cuộc thi bằng regex trên output dễ âm tính giả
- **Nguồn:** kiểm tra grant L4 x4 · 13/12
- **Chuyện gì xảy ra:** Regex tìm "rules|accept" báo cả 6 tài khoản "NO" dù output liệt kê file bình thường.
- **Quy tắc:** xét rc và 403/Forbidden; xác nhận GPU bằng probe kernel, không bằng quyền đọc file.

### NEW-20261213-4: Kernel L4 x4 bị lùi lặng lẽ về 2× T4 (hai nguyên nhân)
- **Nguồn:** probe `qv3-probe-l4x4` v1acc1 · 13/12; repo HMM-Develop `gpu_dispatch.py` A96 (05/12)
- **Chuyện gì xảy ra:** Push thành công nhưng kernel chạy trên 2× T4 thay vì 4× L4, không có lỗi báo trước.
- **Hai nguyên nhân:**
  1. **Trộn grant (A96):** `competition_sources` chứa cả grant tầng khác → Kaggle hạ xuống T4 (HMM thấy 29/29 kernel). → preflight bắt buộc: đúng một grant của tầng.
  2. **Hết chỗ L4 tạm thời:** trên tài khoản *có* L4, lúc kẹt capacity Kaggle cấp T4. Đây là **infra → đẩy lại**, KHÔNG phải tài khoản thiếu L4.
- **Quy tắc:** mọi kernel L4 x4 gọi `guard(expect=4, name="L4")` đầu tiên. ERROR có `NO_GPU` trong log = infra → đẩy lại, tính 1 lượt trong 3 lượt. Chỉ loại tài khoản khỏi danh sách L4 nếu nó nằm trong tập đã biết không có L4 ((ext-acc), (ext-acc), (ext-acc)) hoặc lặp lại NO_GPU qua nhiều phiên (`gpu_policy.demote_to_rtx`). (Sửa lại kết luận "v1acc1 không có L4" hôm trước — v1acc1 có L4.)

### NEW-20261213-5: Năng lực GPU từng tài khoản đã có nguồn chuẩn (repo HMM)
- **Nguồn:** chủ dự án chỉ 2026-12-13; HMM-Develop `hmm-core-localization` `research/sched/accounts.py`, `gpu_dispatch.py`
- **Quy tắc:** không đoán và không probe mù từng tài khoản. Lấy danh sách L4/RTX/T4 từ HMM, lưu ở `$QV1_WORK/account_rules.json`. Kaggle cho **2 phiên GPU/tài khoản**. Chỉ probe để xác nhận khi nhận tài khoản mới.
