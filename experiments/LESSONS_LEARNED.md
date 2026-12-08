# LESSONS LEARNED — Step-5 pilot runs (V10)

Mục đích: ghi lại **mọi lỗi đã mắc** trong đợt chạy thử nghiệm (07/12/2026): nguyên nhân gốc, hậu quả,
cách sửa và **quy tắc phòng ngừa**. Đọc file này trước mỗi đợt chạy mới. Checklist bắt buộc ở cuối file.

---

## A. Lỗi code đã đẩy lên Kaggle (tốn GPU-giờ và thời gian thật)

| # | Lỗi | Nguyên nhân gốc | Hậu quả | Đã sửa | Quy tắc phòng ngừa |
|---|---|---|---|---|---|
| A1 | `@torch.no_grad()` bị tách khỏi `eval_nll_positions` | Chèn hàm mới `token_nll` bằng thay chuỗi tại mốc `"\ndef eval_nll_positions("`. Decorator nằm *trước* mốc nên rơi sang hàm mới | Autograd giữ toàn bộ đồ thị, gây **OOM ở 4 job KV** (mất ~4 lượt push và ~20 phút) | Gắn lại decorator; thêm test `test_numerics_fp16_and_chunking` gọi trực tiếp `eval_nll_positions` | Không chèn code ngay trước `def` mà không xem dòng phía trên. Sau mỗi sửa bằng script: `ast.parse`, chạy test và đọc lại vùng vừa sửa |
| A2 | OOM khi tính log-softmax full-vocab ở 8192 token (≈4.6 GB fp32) | Giả định GPU lớn (RTX PRO 6000 96 GB); không tính bộ nhớ cho T4 16 GB | `kv-q17b-ctx8k` lỗi 2 lần | `token_nll` / `eval_ppl` / `token_stats` đều tính theo đoạn 512–1024 token | Mọi phép tính `lm_head`/softmax trên vocab 150k **luôn chia đoạn**. Thiết kế bộ nhớ cho GPU nhỏ nhất có thể nhận (T4 16 GB, không có bf16) |
| A3 | κ theo từng tier, không co (`tier_*_calib`) cắt bỏ cả ma trận | ΔNLL đo được ở RTN-4 bit thường ≤ 0 do nhiễu nên κ = 0, khiến tier 0 (bỏ hàng) "miễn phí" với bộ phân bổ | Smoke: 39 ma trận bị cắt, **PPL 6.7 triệu**. 8 job wq đã chạy với code này trước khi phát hiện | Thêm `tier_*_kcal`: κ gộp theo ma trận, kẹp trong [¼, 4] × trung vị cùng loại ma trận. Thêm 8 job bổ sung `-kcal`. Giữ `_calib` làm ablation | Mọi hệ số hiệu chỉnh nhân phải có **sàn/co (shrinkage)**. Trước khi chạy thật phải xem histogram phân bổ (tỉ lệ tier 0). **Không đẩy biến thể mà smoke chưa chạy xong** |
| A4 | Lỗi thụt dòng khi bọc try/except bằng script | Thao tác chuỗi thêm thụt dòng không đều | Bắt được bằng `ast.parse` trước khi push | Viết lại bằng hàm lồng `measure_kappa()` có `finally` khôi phục trọng số | Sửa khối lớn thì viết lại cả khối, không vá thụt dòng bằng thao tác chuỗi |
| A5 | `build_jobs` dùng định dạng `%` va với `%Y` của strftime | Dùng `%` để template mã nguồn | `ValueError` khi build | Dùng `.replace("__PINS__", …)` | Template mã nguồn chỉ dùng placeholder và `.replace` |
| A6 | `capture_layer0_inputs` ép `.view(1,-1)` làm hỏng batch 2D (CNRG) | Hàm dùng chung chỉ được test với 1 dạng input | Bắt được ở smoke | `s.view(1,-1) if s.dim()==1 else s` | Test hàm dùng chung với **mọi shape mà các caller dùng** |
| A7 | Kiểm tra cắt cụt chỉ dùng `eos_token_id` | Chat template Qwen kết thúc lượt bằng `<|im_end|>` | Tỉ lệ cắt cụt bị sai | `eos_ids(tok)` gom mọi token kết thúc | Lấy token kết thúc từ chat template, không chỉ từ `eos_token_id` |
| A8 | Gọi API `is_bf16_supported(including_emulation=…)` không có ở mọi bản torch | Dùng API mới chưa kiểm | Có thể crash trên image cũ | `get_device_capability()[0] >= 8` | Chỉ dùng API ổn định; kiểm phiên bản torch trên image Kaggle (2.11 + cu130) |
| A9 | Hardcode `"cuda"` | — | Không chạy smoke được trên CPU | `DEV` tự chọn; truy vấn bộ nhớ có kiểm `cuda.is_available()` | Không hardcode thiết bị |
| A10 | Fisher OOM trên T4 với Qwen3-1.7B ở ctx 2048 | `model(ids, labels=ids)` dựng logits [2048 × 151 936] fp16, rồi CE upcast fp32 và giữ softmax để backward (~3 GB), cộng activation của 28 layer | 3 job wq Qwen3-1.7B lỗi sau ~40 phút (pass 1 xong, chết ở Fisher) | Loss tự tính từ `model.model(...)` hidden states, CE theo đoạn 1024 vị trí, mỗi đoạn `checkpoint` (logits không bao giờ nằm hết trong bộ nhớ). Nếu vẫn OOM thì **khởi động lại toàn bộ** ước lượng ở ctx/4 (không trộn ctx), ghi `PROV["fisher_ctx"]`. Test: khớp Fisher của HF-loss tới 1e-5, OOM giả lập thì về ctx 512 | Không bao giờ gọi `model(..., labels=...)` khi có backward trên vocab lớn. Mọi đường forward/backward phải có ước lượng bộ nhớ cho T4 |
| A11 | Qwen3-4B OOM ở pass 1 / GPTQ trên T4 | Model 8 GB + **2 bản cache** activation (128×2048×2560 fp16 = 1.3 GB mỗi bản, do list comprehension tạo bản mới trước khi bỏ bản cũ) + bộ đệm GPTQ (`W.repeat(4)`) | 1 job q4b lỗi. Các job q4b đang xếp hàng phải xoá và đẩy lại | Cache cập nhật **tại chỗ**. `cache_device()`: nếu model + 3×cache > 60% VRAM thì cache nằm trong RAM host, stream từng layer (~0.2 s/lượt, không đáng kể). Test: đường cache-host cho trọng số giống hệt bit | Không bao giờ giữ 2 bản của một tensor lớn. Tính `model + cache + tạm` trước khi chạy |
| A12 | Sigma-delta KV chậm 8× (2300 s/cấu hình so với 270 s) | Hồi quy theo token (2048 bước × 28 layer) bị **nghẽn bởi số lần khởi chạy kernel**, batch eval chỉ 2 | `kv-q17b-b2` mất 3 giờ thay vì ~1 giờ | Cấu hình SD dùng batch ×4 và qchunk 128 (cùng bộ nhớ attention). Test: NLL không đổi khi đổi batch | Vòng lặp Python trên GPU thì đo thời gian mỗi bước. Nếu nghẽn ở khởi chạy kernel thì tăng batch |
| A13 | `build_jobs` nhúng `CFG = json.dumps(cfg)` vào mã Python | JSON `false`/`true`/`null` không phải cú pháp Python. Test chỉ chạy qlab/jobs, không chạy script đã build | Job `diag-gptq-*-noact` (`act_order: false`) lỗi `NameError` sau 3 phút | `CFG = json.loads(<chuỗi JSON>)`. `release.py` thêm **plan gate**: build script cho mọi job trong `plan.json`, `ast.parse`, và CFG đánh giá ra phải đúng bằng cfg | Test phải bao cả **artefact thật được đẩy lên** (script đã build), không chỉ thư viện |
| A14 | **Kaggle âm thầm chạy kernel "GPU" trên CPU** với tài khoản không được cấp GPU (acc29, acc16: quota hiện 30 h nhưng `used` mãi 0.00 h). Kernel vẫn báo RUNNING, không lỗi gì | Kernel không tự kiểm có GPU. Bộ điều phối ưu tiên tài khoản nhiều quota nhất, nên **đúng 2 tài khoản này** nhận job GPU. Dấu hiệu `QUOTA … acc29=30.0 acc16=30.0` không đổi suốt 8 giờ đã nằm sẵn trong `events.log` nhưng watcher không kiểm | 4 job (`forq-q17-w3/w4`, `wq-smol17-w2g128/w2g64`) bò trên CPU **7.5 giờ** (bình thường ~1.8 h trên T4), phải xoá và đẩy lại lúc 00:43 | (1) Header kernel GPU: không có `nvidia-smi` hợp lệ thì in `QLAB_NO_GPU` và `exit 3` trong vài giây. `release.py` kiểm guard có mặt trong mọi script build và chạy thử guard. (2) Bộ điều phối: thấy `QLAB_NO_GPU` thì cấm tài khoản cho GPU (`work/nogpu.json`) và đẩy lại, không tính vào retry/stage. (3) Dự phòng: job GPU RUNNING > 1 h mà quota tài khoản (lần đọc mới) không giảm thì xoá, cấm, đẩy lại | Mỗi tài nguyên trả phí/ khan hiếm phải được **xác nhận đang được dùng thật** (quota giảm, `nvidia-smi` trong log), không tin trạng thái RUNNING. Watcher kiểm cả quota tài khoản đang chạy job GPU |
| A15 | Bug của chính bản sửa A14: kiểm "quota đứng yên" đọc `j["pushed_at"]` của **mọi** job, kể cả job TODO chưa từng đẩy | — | Bộ điều phối crash (`KeyError: 'pushed_at'`) 30 s sau khi restart. Phát hiện ngay nhờ đọc `events.log` sau restart | Tách ra hàm `quota_stall_check()` có test với đủ loại trạng thái (TODO thiếu `pushed_at`, DONE, CPU, job cũ thiếu `quota_at_push`, quota cũ, job chạy chưa đủ lâu). Smoke 2 vòng `main()` trên bản sao `state.json` thật, Kaggle giả lập | Mọi sửa bộ điều phối phải chạy **ít nhất 1 vòng `main()` trên bản sao state thật** (mock Kaggle) trước khi restart, không chỉ test hàm lẻ |

### Rủi ro số học đã phòng trước (sửa trước khi gây lỗi)
- **Tràn số fp16 trên T4.** `load_model` chạy thử 1024 token. Nếu có giá trị không hữu hạn thì nạp lại fp32 (nếu vừa bộ nhớ), nếu không vừa thì dừng hẳn. Không bao giờ báo số rác.
- **Underflow gradient fp16 trong Fisher.** Nhân loss với hệ số tĩnh S = 256 rồi chia Fisher cho S², và kiểm tra Fisher hữu hạn. Test so sánh fp16 với fp32 (sai lệch < 5%).
- **Batch sinh văn bản theo bộ nhớ.** Batch tính từ dung lượng KV-cache mỗi chuỗi so với VRAM còn trống, thay vì cố định 32 (cố định thì model 4B trên T4 có nguy cơ OOM).
- **Fisher cho model >2.5B trên GPU <40 GB** dùng ngữ cảnh 512 token (ghi vào `PROV["fisher_ctx"]`).
- **`collect_fp_layer_stats`** giải phóng cache kích hoạt cũ trước bước GPTQ theo nhóm (đỡ ~1.3 GB với model 4B).

## B. Lỗi quy trình / hạ tầng

| # | Lỗi | Hậu quả | Quy tắc |
|---|---|---|---|
| B1 | **Bộ điều phối đọc thẳng `jobs.py` đang sửa mỗi lần push** | Code chưa test (A1) lên Kaggle ngay | **Đã sửa:** `release.py` chạy toàn bộ test rồi mới đóng băng bản sao vào `qlab/release/` (`RELEASE_OK` + sha256). `build_jobs` từ chối build nếu không có release. Quy trình: sửa, `python3 release.py`, xong mới restart bộ điều phối |
| B2 | Tin rằng `--accelerator NvidiaRtxPro6000` cho RTX PRO 6000 | Kaggle **âm thầm cấp T4 x2** (đã xác minh bằng `nvidia-smi`). L4X4/L4/H100 xếp hàng >15 phút. Chiến lược ước tính giờ dựa trên GPU lớn bị sai | Trước khi chạy hàng loạt, **probe 10 giây** in `nvidia-smi -L` cho mọi accelerator. Job ghi `device_info` vào provenance. Ước tính thời gian theo T4 |
| B3 | Probe GPU để lại ở trạng thái QUEUED | Chiếm slot, gây `Maximum batch GPU session count of 2 reached` | Xoá probe ngay sau khi đọc kết quả |
| B4 | Sửa cấu hình bằng `sed` không khớp (`MAX_GPU_PER_ACC` thật ra đọc từ biến môi trường) | Chạy với 1 phiên/tài khoản thay vì 2 | Sau mỗi sửa cấu hình: grep lại và đọc kết quả. Không bỏ qua output báo không khớp |
| B5 | Chạy 2 smoke song song trên 4 CPU | Mỗi smoke chậm 2–3 lần; smoke calib bị kill do hết giờ | Smoke chạy **một cái một lần**, model nhỏ, cấu hình tối thiểu |
| B6 | Đẩy lại sau STUCK làm mất vị trí trong hàng đợi Kaggle | Nhiều vòng chờ 10 phút | Quy tắc 10 phút × 3 là yêu cầu của chủ dự án nên giữ. Theo dõi tỉ lệ STUCK; nếu một accelerator luôn kẹt thì báo lại để cân nhắc |
| B7 | Mỗi worker trong job 2-GPU lặp lại pass 1/Fisher/κ (wq) hoặc eval bf16 + sinh trace (forq) | Lãng phí ~20–40% GPU-giờ (đổi lấy thời gian thực ngắn hơn) | Lần sau: tách giai đoạn chung (pass 1, Fisher, κ, trace) thành artefact dùng chung (Kaggle dataset/output) rồi các worker chỉ chạy biến thể |
| B8 | Trace on-policy của 2 worker forq có thể khác nhau chút do GPU không tất định | Hiệu chỉnh của các run trong worker khác nhau dùng trace hơi khác | Đã ghi sha256 trace vào `calib_info.json` theo worker. Lần sau: sinh trace một lần rồi dùng chung |
| B9 | Tiện ích `sleep` dài bị harness chặn | — | Chờ bằng until-loop chạy nền hoặc Monitor |
| B10 | **Kaggle rate-limit endpoint `kernels status` theo IP** (~110 lời gọi/phút: status + logs cho ~55 job mỗi 60 s) | Từ ~17:16 mọi lời gọi status trả "rate limited". Bộ điều phối coi "không rõ" là "không có output", nên **xoá 288 kernel T4 có thể đang chạy** và đẩy lại liên tục. Mất ~2.7 giờ, không job GPU mới nào chạy xong | Hoàn tất đọc từ endpoint `logs` (không bị giới hạn; chỉ trả nội dung khi notebook đã kết thúc; `__results__.html` + `] DONE` và không có `worker failure`). Status gọi thưa (≤ 1 lần/10 phút/job, rải đều khi restart), gặp rate-limit thì dừng mọi lời gọi status 15 phút. **Trạng thái không rõ không bao giờ dẫn tới xoá.** Chỉ xoá khi status *xác nhận* QUEUED ở chặng chưa cuối. T4 (chặng cuối) không xoá vì đẩy lại chỉ mất chỗ trong hàng đợi. Test giả lập trong `otest` |
| B11 | Watcher nền chỉ bắt `ERROR/COMPLETE`, không bắt **bất thường tần suất** (288 STUCK) | Phát hiện muộn ~2.5 giờ | Watcher phải báo cả khi STUCK/PUSHFAIL vượt ngưỡng, và khi không có `COMPLETE` GPU nào sau thời gian dự kiến |
| B12 | κ-calibration tốn ~4900 s / job q17b trên T4 (≈ 45% thời gian job) | `measure_kappa` chạy *toàn bộ* mô hình cho mỗi (ma trận, tier): 196×3 forward × 8 chuỗi × 2048 token | Lần sau: cache hidden state ở đầu layer li và chỉ chạy layer li..L (giảm ~2×), hoặc probe 4 chuỗi; κ đơn giản (`_kcal`) lại không thắng `tier_row_fisher_234` — cân nhắc bỏ hẳn κ khỏi pipeline chính |
| B13 | Container của phiên Claude bị khởi động lại (01:07–01:10 UTC 08/12): bộ điều phối và watcher chết theo | ~4 phút không theo dõi. Không mất job: kernel Kaggle chạy độc lập, `state.json` được ghi mỗi vòng lặp (ghi atomic qua `os.replace`) | Sau mọi thông báo restart container: `pgrep -f orchestrate.py`, kiểm `state.json` + dòng cuối `events.log`, restart bộ điều phối (lệnh chuẩn có `QLAB_SRC_DIR=…/release`) rồi restart watcher. Trạng thái và token phải nằm ở nơi sống sót qua restart |

## C. Bài học khoa học (không phải lỗi code)

1. **Xấp xỉ Fisher đường chéo + hàng độc lập không dự đoán được ΔNLL ở bit thấp.** `tier_row_fisher` (PPL 163.5) kém GPTQ đồng đều (54.8) trên smoke. Trước khi dùng một proxy để phân bổ phải **kiểm định proxy**: so ΔNLL dự đoán với ΔNLL đo được. Hiện `kappa.pt` lưu cả `dl_pred` (đo / dự đoán) cho mọi ma trận.
2. Hiệu chỉnh từ dữ liệu cần **co về trung vị** (empirical Bayes); tỉ số của các đại lượng nhỏ và nhiễu thì không ổn định.
3. Smoke với calib 4×128 token có Hessian bậc thấp nên không đại diện cho kết quả 128×2048. Chỉ dùng smoke để bắt lỗi, không dùng để kết luận khoa học.

4. **Baseline phải đáng tin trước khi so.** SmolLM2-1.7B W3g128: GPTQ (wt2 22.67) *kém* RTN (18.67), trong khi ở W4g128 GPTQ tốt hơn (9.14 so với 9.46). Đã thêm 3 job chẩn đoán (`diag-gptq-*`: fp32, act_order tắt, damp 0.1) trước khi diễn giải "tier vs GPTQ" trên SmolLM2. **Kết quả:** fp32 cho 23.05 (≈ fp16 22.67), nên số học fp16 không phải nguyên nhân. damp 0.1 cho 25.17, không cứu được. **Tắt act_order cho 12.07.** Kết luận: trên SmolLM2, act_order (nhóm động theo thứ tự hoán vị) là thủ phạm. Do đó mọi ô WQ có thêm baseline GPTQ-noact, và Δ được tính so với **GPTQ tốt nhất**. Lợi thế của tier ở W3g128 giảm từ −0.67 xuống **−0.040 nats**. Bài học: luôn so với *baseline mạnh nhất* trong các thiết lập chuẩn, không phải với một thiết lập mặc định duy nhất.

---

## CHECKLIST BẮT BUỘC TRƯỚC KHI ĐẨY JOB

- [ ] Mọi sửa đổi: `python3 -c "import ast; ast.parse(...)"` và đọc lại diff vùng sửa (decorator, thụt dòng)
- [ ] `python3 release.py` báo `released … sha256=…` (toàn bộ `test_qlab.py` qua)
- [ ] Biến thể mới đã chạy smoke **đến hết** (có dòng `RESULT`) và histogram phân bổ hợp lý (tier 0 < 5%)
- [ ] Ước tính bộ nhớ cho **T4 16 GB fp16**: trọng số + cache kích hoạt + tạm GPTQ + logits theo đoạn
- [ ] Probe accelerator thật (`nvidia-smi -L`) nếu đổi loại GPU, rồi xoá probe
- [ ] Restart bộ điều phối với `QLAB_SRC_DIR=…/release`, `QLAB_MAX_GPU_PER_ACC=2`; kiểm dòng `START` và `PUSH` đầu tiên
- [ ] Sau ~3 phút: xem có `ERROR`/`FAILED` sớm không và đọc ngay `run.log` của job lỗi
- [ ] Không commit token: `grep -r KGAT experiments/` phải rỗng
- [ ] Bộ điều phối: số lời gọi API/phút ước tính < 20. Trạng thái "không rõ" không bao giờ kích hoạt hành động phá huỷ
- [ ] Watcher theo dõi cả tần suất STUCK/PUSHFAIL/RATELIMIT, không chỉ ERROR/COMPLETE
- [ ] Job GPU chạy > 1 h: quota GPU của tài khoản phải giảm (A14). Thời gian chạy vượt 2× ước tính thì điều tra ngay
- [ ] Sửa bộ điều phối: chạy ≥ 1 vòng `main()` với Kaggle giả lập trên bản sao `state.json` thật trước khi restart (A15)
