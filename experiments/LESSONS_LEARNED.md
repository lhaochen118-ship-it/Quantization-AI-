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
| A16 | **Chẩn đoán gốc A14 và B2 (02:14 UTC 08/12):** `--accelerator` được gửi nguyên chuỗi làm `machine_shape`; tài liệu SDK chỉ ghi `NvidiaTeslaT4` (và TPU) là hỗ trợ; RTX/L4 theo nguồn cộng đồng chỉ dành cho một số cuộc thi hoặc admin | Probe trên `acc29`: yêu cầu `NvidiaTeslaT4` thì có **Tesla T4 thật**; yêu cầu `NvidiaRtxPro6000` thì server *ghi nhận* RTX nhưng cấp máy **không GPU**. Tài khoản khác: server ghi đè thành `NvidiaTeslaT4` (`kernels pull -m` cho kernel đẩy `NvidiaL4X4` ra `machine_shape: NvidiaTeslaT4`). 148 lần đẩy RTX và 72 lần L4: **0 lần có RTX/L4**, 100% T4 | Bậc "chỉ T4" (`work/t4only.json`): kernel không GPU sau yêu cầu khác T4 thì tài khoản chỉ được đẩy T4. Không GPU cả khi yêu cầu T4 thì mới cấm hẳn. Kiểm quota đứng yên chỉ so trong cùng chu kỳ (`refreshAt`) và so bằng tuyệt đối: reset tuần nạp lại 30 h không được làm xoá nhầm job | Sau khi đẩy, đọc `machine_shape` server ghi nhận (`kernels pull -m`) và `nvidia-smi` trong log. Không tin tham số mình gửi |
| A17 | **Sửa lại kết luận A16 (chủ dự án phản biện đúng):** lỗi nằm ở code của mình. (1) Tên `NvidiaL4X4` **không tồn tại**: server ghi `machine_shape: None`, và vì metadata có `enable_gpu: true` nên âm thầm cấp T4. 72 lần "L4" thực chất là T4. (2) Metadata gửi đồng thời `enable_gpu: true` (cờ cũ) và accelerator | Probe 02:20–02:30: `NvidiaL4` (enable_gpu false) được ghi nhận là L4 nhưng chạy T4. `NvidiaRtxPro6000` (enable_gpu false) nằm **QUEUED > 10 phút**: có thể 98 lần STUCK trước đây là kernel đang xếp hàng RTX thật, bị quy tắc 10 phút xoá | Không kết luận "nền tảng không hỗ trợ" khi chưa loại hết lỗi phía mình. Mọi tên accelerator phải được kiểm bằng `kernels pull -m` (server ghi gì) và `nvidia-smi`. Trước khi đổi chiến lược, xin cấu hình đã chạy được từ khung chat khác |
| A18 | **Nguyên nhân thật của "không bao giờ được RTX/L4":** metadata thiếu `competition_sources`. RTX PRO 6000 chỉ được cấp với `machine_shape: NvidiaRtxPro6000` + `competition_sources: ["generalist-gaming-agent"]`; L4×4 với `NvidiaL4` + `["gemma-4-developer-agent"]`. Kinh nghiệm này đã có sẵn trong repo HMM-Develop (`research/sched/gpu_dispatch.py`, ledger 107 lần RTX thành công) nhưng mình không đọc trước khi viết bộ điều phối | 148 lần đẩy RTX và 72 lần đẩy L4 đều thành T4 hoặc CPU. 4 job chạy CPU 7.5 giờ. Toàn bộ thí nghiệm chạy trên T4 thay vì RTX 96 GB | Mỗi tầng ghi `machine_shape` + grant vào metadata, bỏ `--accelerator`. Loại tĩnh: `acc29`/`acc16` chỉ T4, `acc27` không L4. Gặp "accept competition rules" thì loại cặp (tài khoản, tầng). NO_GPU trên RTX/L4 tính là 1 lần thử của tầng (~10% phiên ra CPU ngẫu nhiên), không cấm tài khoản; trên T4 thì 2 lần mới cấm. Kiểm quota đứng yên chỉ áp dụng cho T4. Xác minh đầu-cuối 02:36 UTC: probe nhận **NVIDIA RTX PRO 6000 Blackwell**. Bản sao kinh nghiệm HMM ở `experiments/hmm_ref/` | **Trước khi xây hạ tầng, đọc kinh nghiệm hạ tầng đã có trong các repo khác của chủ dự án.** Khi chủ dự án nói "chỗ khác làm được", đi tìm cấu hình chạy được trước, không giả thuyết về nền tảng |
| A19 | Kiểm quyền L4 (08/12, chủ dự án hỏi) | Quyền L4 = đã tham gia cuộc thi `gemma-4-developer-agent` (`userHasEntered`; chấp nhận luật chỉ làm được trên web) **và** còn quota GPU tuần. Hạn chót cuộc thi (02/12) đã qua nhưng grant vẫn hoạt động | `competitions list -s … -v` trên 30 tài khoản: 29/30 đã tham gia cả 2 cuộc thi (L4, RTX), chỉ `acc27` chưa tham gia cuộc thi L4. Probe 02:54 UTC (`NvidiaL4` + grant): `acc12` và `acc02` nhận **4× NVIDIA L4**. `acc21`, `acc11`: push bị từ chối "Maximum weekly GPU quota of 30.00 hours reached" (L4/RTX vẫn trừ quota GPU tuần). `acc29`, `acc16`: đã tham gia nhưng ledger HMM ghi 10/10 lần L4 ra NO_GPU (khớp thông tin chủ dự án: chỉ T4) | Trước khi xếp job vào tầng L4/RTX: kiểm `userHasEntered` cho cuộc thi của tầng và quota > 0. Lỗi quota là điều kiện tài khoản, không phải một lần thử |
| A20 | (1) Job Qwen3-4B trên T4: **κ-calibration 17 363 s (4.8 h) mỗi worker**, cả 2 worker tự lặp lại. Sau 7.0 h mới xong biến thể tier thứ nhất thì cả 2 worker bị **SIGKILL (rc −9) cùng lúc**, 21 s sau khi chuyển biến thể. Nghi hết RAM máy chủ: mỗi worker giữ snapshot trọng số ~7.2 GB + cache kích hoạt trên host; chưa có số đo để xác nhận. (2) Bộ điều phối tự đẩy lại **đúng cấu hình đó** lên T4 nên chắc chắn lặp lỗi. (3) Kernel có grant cuộc thi (RTX/L4) **bị 400 Bad Request khi `enable_internet: true`**; job cần internet (pip, HF) | `wq-q4b-w2g32` mất 7 h (giữ được rtn, gptq, tier_row_fisher). 7 lần đẩy RTX đầu tiên bị 400 | (a) Chạy lại Qwen3-4B trên RTX 96 GB với 5 biến thể chính (bỏ kcal/κ vì không thắng ở 14 ô của 2 model, bỏ row_mse vì luôn sụp), ép fp16 cho cùng dtype với baseline T4; job T4 cũ chạy tiếp với `max_retries=0`. (b) Chế độ **offline**: `assets_kernel.py` (CPU, có internet) dựng model + dữ liệu + wheel ghim phiên bản thành file thật kèm manifest sha256/revision. Kernel RTX/L4 tắt internet, gắn tài nguyên làm `kernel_sources`, header đặt `HF_*_OFFLINE`, cài wheel `--no-index`, lỗi thì dừng hẳn. Kernel tài nguyên **private trên từng tài khoản** (đăng public bị hệ thống quyền chặn). Job có model không có trong tài nguyên thì đi thẳng xuống T4. Test offline đầu-cuối với cache HF rỗng: provenance ghi revision và sha256 khớp manifest | Trước khi đẩy lại một job lỗi: đọc log, xác định nguyên nhân, sửa cấu hình. Không để bộ điều phối tự retry lỗi không phải hạ tầng. Ước lượng thời gian job phải tính cả pha đắt nhất (κ) nhân số worker |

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
- [ ] GPU tầng cao: metadata có `machine_shape` + `competition_sources` đúng tầng (A18); xác nhận tên GPU thật trong log (`nvidia-smi`)
- [ ] Sửa bộ điều phối: chạy ≥ 1 vòng `main()` với Kaggle giả lập trên bản sao `state.json` thật trước khi restart (A15)

### A21. Assets cho kernel offline (RTX/L4): 1 dataset public dùng chung
- Kernel competition-grant (RTX/L4) bắt buộc `enable_internet:false` → model/dữ liệu/wheel phải có sẵn trong /kaggle/input.
- Cách đúng (như HMM `hmm-featbank-v4`): dựng thư mục assets 1 lần (`assets_kernel.py`, manifest có revision+sha256), upload `kaggle datasets create --dir-mode tar --public` lên 1 account; mọi kernel gắn `dataset_sources`. Không cần copy kernel riêng mỗi account.
- Header kernel offline: tìm `qlab_assets_manifest.json` dưới /kaggle/input (recursive), thiếu → exit 4; pip `--no-index --find-links wheels/` lỗi → exit 5 (không để fallback chạy sai config).
- Model không có trong assets → orchestrator nhảy thẳng sang T4 (online), không phí 6 lần thử RTX/L4.

### A22. Fisher fp16 tràn số khi đổi GPU (RTX 96 GB) — 7/7 job RTX chết ở phút 25
- Sự cố: `output_fisher` chọn ctx theo VRAM (`gmem > 40` → 2048, T4 → 512), loss-scale tĩnh 256 cho fp16. Trên RTX, ctx=2048 + scale 256 → gradient fp16 inf → "non-finite Fisher in 50 matrices"; mất ~25 min × 7 job RTX. Test chỉ phủ T4-shape (ctx 512) nên không bắt được.
- Sửa: AMP-style backoff — kiểm tra finite sau MỖI sample (fail fast), non-finite → restart toàn bộ ở scale/16 … tới 1, rồi ctx/4 với scale gốc; không trộn lần thử; ghi `fisher_retries` vào PROV. Test bơm inf (qua o_proj, phía downstream — tensor hook trên chính output q_proj chạy SAU full_backward_hook nên không bắt được) cho cả 2 nhánh.
- Quy tắc: mọi tham số tự chọn theo phần cứng (ctx, batch, loss scale, chunk) phải có test cho TỪNG nhánh phần cứng; số liệu tràn/NaN phải tự phục hồi được, không chỉ raise ở cuối.
- Retry cùng config sau lỗi xác định (deterministic) là phí GPU: đọc log TRƯỚC khi để orchestrator retry.
- Smoke/unit test của orchestrator phải chạy trong thư mục scratch (nó tạo `w/`, `w2/`, `accs.txt`), không chạy trong repo.

### A23. Không chọn biến thể trên tập test (phát hiện khi đối chiếu PROTOCOL của HMM)
- `analyze.py` từng chọn "best tier variant" theo PPL wt2 rồi báo cáo luôn trên wt2 → selection bias có lợi cho phương pháp.
- Sửa: chọn trên C4 (tách biệt), báo cáo wt2; best-GPTQ giữ chọn trên wt2 (bất lợi cho ta = bảo thủ). Qwen3-1.7B vẫn thắng 7/7 sau khi sửa.
- Quy tắc: mọi phép chọn (variant, hyper-param, seed) phải nêu rõ tập dùng để chọn ≠ tập báo cáo; ghi vào bảng.

### A24. Kaggle dataset tự giải nén *.gz khi nhận → kernel offline không tìm thấy file
- Sự cố: dataset `qlab-assets` upload `c4-*.json.gz`; Kaggle lưu thành `c4-*.json` (đã giải nén). Kernel offline đầu tiên dùng dataset chết ở bước tải C4 (~23 min, sau khi load model).
- Sửa: `local_asset` nhận bản không đuôi .gz; `open_text` mở cả hai định dạng; kiểm sha256 NỘI DUNG giải nén (`GZ_CONTENT_SHA256`) vì sha trong manifest là của file .gz. Test cả 2 bố cục + sha sai.
- Quy tắc: sau khi tạo dataset, liệt kê `kaggle datasets files` và đối chiếu với manifest TRƯỚC khi cho job dùng; tốt nhất chạy 1 kernel CPU "asset smoke" (đọc mọi file bằng đúng loader) trước khi đẩy job GPU.
- Tải dữ liệu nên chạy TRƯỚC khi load model (fail fast): lỗi dữ liệu không được để lộ ra sau 20 min load trọng số.

### A25. Kernel RTX treo ở trạng thái RUNNING (2 h, gấp 3 lần bình thường) — watchdog quá lỏng
- Sự cố: `acc13/wq-q4b-w4g128-rtx-2` RUNNING 2 h, trong khi 6 ô cùng loại trên RTX xong trong 36–54 min; không có log giữa chừng. Cảnh báo overrun (> 2×est + 0.5 h = 4.5 h) không bắt được vì `est_h=2.0` là ước lượng cho T4/an toàn.
- Xử lý: `kernels delete` + đưa về TODO cùng tầng RTX (stage_try+1), không tăng `retries` (lỗi hạ tầng, không phải lỗi code).
- Quy tắc: ngưỡng treo phải dựa trên thời gian ĐO ĐƯỢC của cùng họ job TRÊN CÙNG TẦNG (median × 2), không dựa trên `est_h` cố định; RTX q4b đo được ≈ 0.7 h → treo khi > 1.5 h. Đưa vào orchestrator (HMM L22/L39: đọc log khi chạy + huỷ bằng SDK).

### A26. GPTQ Cholesky fail (H không PD) trên T4 fp16 với calib onpolicy (Qwen3-4B) — orchestrator lại retry y nguyên
- Sự cố: `forq-q4-w3` (T4, fp16) worker 1 chết ở 7050 s: `linalg.cholesky ... leading minor of order 2 is not positive-definite` ở run onpolicy; worker 0 xong. Orchestrator coi là ERROR → retry trên T4 (thêm ~8 h chắc chắn lỗi lại). Đã huỷ tay retry, chuyển job sang RTX (bf16), chạy lại cả 5 calib trong 1 job (cùng dtype → so sánh nội bộ vẫn công bằng; kết quả T4 fp16 dở dang không trộn).
- Sửa code: `gptq_quantize` kiểm H finite → `FloatingPointError` rõ ràng (không vá âm thầm); H hữu hạn nhưng không PD → tăng damping ×10 tối đa 3 lần (AutoGPTQ), ghi `gptq_damp_escalations` vào PROV. Lần thử đầu bit-identical với code cũ (test gptq==reference vẫn bit-exact).
- Quy tắc (lần thứ 3: A20, A22, A26): ERROR có Python traceback = lỗi CODE → KHÔNG tự retry với cùng release; chỉ retry khi release sha đã đổi hoặc lỗi là hạ tầng (SIGKILL/NO_GPU/quota). Cần cài vào orchestrator (HMM A_OPS gap #1).
- fp16 trên T4 cho model ≥ 4B là nguồn tràn số lặp lại (A22 Fisher, A26 Hessian): job ≥ 4B nên ưu tiên RTX/L4 (bf16).

### A27. Đã cài phân loại lỗi vào orchestrator (đóng gap #1 của HMM; nguyên nhân A20/A22/A26)
- `classify_error(job)` đọc log của ĐÚNG lần thử này (`kaggle_log.txt`, `<slug>.log`, `run.log`; log các lần cũ cùng thư mục bị bỏ qua):
  - `OOM_SUSPECT`: `rc=-9`/SIGKILL/Killed/OOM/hết đĩa → `NEEDS_FIX`, chờ người quyết (không đẩy lại y nguyên).
  - `CODE`: có Python traceback → `NEEDS_FIX`; TỰ ĐỘNG đưa lại TODO khi `release_sha` (sha256 của release qlab.py+jobs.py, ghi lúc push) thay đổi; tối đa `max_retries+2` lần sau sửa.
  - `INFRA`: còn lại → retry như cũ. Ghi `ERROR_CLASS.txt` + dòng lỗi cuối vào thư mục kết quả; sự kiện `NEEDS_FIX`/`FIXED-REQUEUE`.
- Kiểm trên log THẬT của 4 sự cố (Fisher A22, dataset gz A24, cholesky A26 → CODE; T4 SIGKILL → OOM_SUSPECT) + unit test luồng requeue.

### A28. Không trộn dòng kết quả của 2 lần chạy khác cấu hình trong cùng một ô
- Job T4 gốc bị kill vẫn để lại kết quả của worker sống sót (Fisher ctx 512); bản `-rtx` dùng ctx 2048. `analyze.py` lấy tag gặp trước → ô W2g128 từng hiện tier=145.6 (T4) thay vì 104.0 (RTX), đổi kết luận thắng/thua.
- Sửa: job `-rtx` được xử lý trước → mỗi phương pháp trong một ô đến từ một lần chạy nhất quán. Quy tắc: khi gộp supplement, thứ tự ưu tiên phải tường minh và ghi chú; không dựa vào thứ tự liệt kê file.
- Watcher bỏ sót COMPLETE của job `-rtx` (regex) → đã sửa; mọi hậu tố job mới phải được thêm vào regex watcher.

### A29. Mở rộng sang kiến trúc mới (Phi-3 fused qkv/gate_up) — không được giả định tên lớp Linear
- Phi-3.5 dùng `qkv_proj` và `gate_up_proj` gộp; LINEAR_GROUPS cứng kiểu Llama sẽ bỏ sót lớp → kết quả sai mà vẫn chạy được.
- Cách sửa: `configure_arch(model)` chọn nhóm theo `model_type` và **kiểm tra** tập nn.Linear của mọi decoder layer khớp đúng; lệch → RuntimeError ngay từ đầu.
- Thêm `test_jobs_smoke.py` (job_wq end-to-end trên model ngẫu nhiên tí hon qwen3/llama/qwen2/phi3, seed, tier_group, gptq_noact) và gắn vào `release.py`; chạy trong thư mục tạm, không bao giờ trong repo.
- Seed calib và `tier_group` giờ là tham số cfg, ghi vào PROV → các lần chạy seed khác nhau truy vết được.
- Model có licence hạn chế (Llama-3.2, Qwen2.5-3B) KHÔNG đưa vào dataset public: dùng kernel asset PRIVATE theo từng tài khoản (`QLAB_LOCAL_ROOT` nhiều root).

### A30. NO_OUTPUT_TIMEOUT 600 s quá sát: 18 kernel RTX V11 bị xoá oan sau 10 phút QUEUED
- Thời gian tới output đầu tiên đo được: RTX 608–615 s, T4 664–697 s → ngưỡng 600 s nằm ngay mép; thêm 3 kernel nguồn (~20 GB model) và 18 job RTX đẩy cùng lúc (hàng đợi RTX nghẽn, vẫn QUEUED sau 11 phút) → toàn bộ bị xoá và đẩy lại, mất vị trí trong hàng.
- Xác nhận sau khi sửa: các job RTX của 3 model mới có output đầu tiên sau 1314–1331 s (≈ 22 phút) → với 600 s chúng sẽ bị xoá lần nữa.
- Sửa: `NO_OUTPUT_TIMEOUT` = 1800 s, rồi 3600 s khi đo được 1927–1937 s ở lần đẩy lại (hàng đợi RTX nghẽn) (env `QLAB_NO_OUTPUT_TIMEOUT`). Bài học: ngưỡng watchdog phải ≥ 2–3× thời gian đo được (cùng nguyên tắc A25), không lấy số tròn.

### A31. Repo public: tên tài khoản Kaggle phải được ẩn danh ở MỌI nơi, kể cả kết quả tải về sau này
- Tên thật nằm trong code (`T4_ONLY`), tài liệu, `hmm_ref/` và ~130 file kết quả (`orchestrator_meta.json`, log kernel) mà orchestrator liên tục ghi vào repo → sửa một lần là không đủ.
- Cách làm: ánh xạ cố định `accNN` (giống nhánh main); quy tắc phần cứng theo tài khoản chuyển ra `$QLAB_WORK/account_rules.json` (ngoài repo, thiếu file → orchestrator dừng, không im lặng); hook pre-commit cục bộ ẩn danh mọi file được stage và chặn commit nếu còn tên hoặc token. Bản ánh xạ chứa tên thật nên chỉ ở scratchpad.
- Lịch sử git cũ vẫn còn tên thật: chỉ xoá được bằng cách viết lại lịch sử (force-push) — cần người dùng đồng ý.

### A32. Đã viết lại lịch sử nhánh làm việc để xoá tên tài khoản (người dùng đồng ý, 08/12)
- `git filter-repo` với blob- và message-callback dùng cùng ánh xạ accNN; làm trên bản clone riêng, kiểm tra cây cuối giống hệt và 0 tên còn lại, rồi `--force-with-lease`. main và các nhánh khác vốn sạch.

### A33. Pooling seeds that share eval windows (audit 09/12)
- DerSimonian–Laird assumes independent per-seed estimates; our seeds reuse the same eval windows (ρ up to 0.9) → p-values anti-conservative.
- Correlation-aware re-analysis keeps every C1/C2 verdict (see `analysis/V11_AUDIT.md`). Next protocol: bootstrap windows jointly across seeds.

### A34. V12 locked an infeasible cell (W2g128 for tier {2,3,4})
- At W2g128 the uniform budget is below the minimum cost of tier {2,3,4} (all rows at 2 bit + per-row tier id/perm + g_idx overhead) → `skip tier_row_fisher_234: infeasible budget` on Llama-3-8B. Only the fallback set with the 0-bit tier (`tier_row_fisher`) is feasible there (V10/V11 already showed this).
- Fix for future protocols: check budget feasibility of the primary variant for every locked cell before locking (`lagrangian_alloc` min cost vs `bpw_uniform`); this is a pure CPU computation from the shapes.

### A35. Tier allocation is not bit-reproducible on GPU, and Llama is hypersensitive to it
- Same seed, same calibration sha, same E curves: the output Fisher differs by up to ~2% between runs (bf16 backward on GPU is non-deterministic) → 0.01–0.03% of rows change bit width → Llama-3.2-3B tier PPL 12.62 vs 14.60 (W3g128) and 271 vs 442 (W2g64). Qwen2.5/Phi move ≤2%. GPTQ baselines reproduce exactly.
- This run-to-run noise is part of the between-seed variance pooled in V11 (it widens Llama's CIs, consistent with C1 failing there). Future: deterministic Fisher (fp32 accumulation / torch.use_deterministic_algorithms) or average several Fisher passes.

### A36 (09/12, V13 code) — forward-hook lambdas that return a value silently replace the module output
`register_forward_hook(lambda m, i, o: buf.copy_(i[0]))` returns the tensor from `copy_`, and PyTorch takes a
non-None hook return value as the new module output. In the AWQ port this swapped `gate_proj`'s output for its input
(shape error caught only by the comparison against llm-awq); in the SliM driver a tuple-returning lambda would have
replaced q/gate outputs. **Rule:** hooks that only record must be named functions with no return (or end in
`None`); every new method is compared numerically against its reference implementation before release.

### A37 (09/12, V13 code) — reference repos may not run on current transformers as-is
llm-awq `run_awq` does `layer(inps)[0]`; decoder layers in transformers ≥ 4.48 return a tensor, so `[0]` takes the
first batch row and silently corrupts layer ≥ 2 inputs (here it surfaced as a shape error). When a reference is used
as ground truth, patch only such API drift (documented), and check equality on ≥ 2 layers.

### A38 (09/12, V13 design) — equal-bytes ledgers must match the quantizer's real storage
The uniform budget charges an act-order permutation index (32 bits/column) that RTN/AWQ never store. Giving the
RTN-tier variant that budget would hand it free bits. V13: AWQ-RTN and tier-RTN are charged without the index
(`bpw_uniform_rtn`, `exact_bpw(act_order=False)`); SliM is charged its group-bit ids and 1-bit (scale, mean) pairs.

### A39 (09/12, V13 code) — cache only what fits: SliM KL-search candidates
Caching all candidate matrices of the SliM group search costs (n_groups/2) × |W| × 4 B — about 30 GB for
Llama-2-13B down_proj at g64. Candidates are now processed in chunks of ≤ 4 GB (identical numbers; verified
against the reference with forced 3-candidate chunks). Estimate peak memory per new method at the largest locked
model/cell before release.

### A40 (09/12, V14 planning audit) — model loading was 38.5 % of all V13 GPU hours
Audit of the 42 V13 kernel logs (boot → `model=` line vs `DONE`): **8.9 of 23.2 GPU h were spent loading weights while the GPU idled.**

| model | load time | share of job time |
|---|---|---|
| Llama-2-13B (3 mounted kernel parts, symlinked) | 4 715 s | 62 % |
| Llama-3-8B | 187 s | 12 % |
| Qwen2.5-3B | 100 s | 15 % |

The progress bar shows 60 s for the *first* tensor, i.e. lazy random access (mmap) by `from_pretrained` over the mounted `/kaggle/input` filesystem. At that rate 70B weights would take ~7 h per job.

**Rules:**
1. Read shards sequentially, in large blocks and with several threads, into RAM or local disk before loading.
2. For streamed models, re-shard per layer on a CPU kernel (free) and prefetch layer ℓ+1 during layer ℓ.
3. Every job logs its load time separately, and any job where loading takes more than 10 % of the run is investigated.
4. Before planning GPU budgets, audit where the previous round's GPU time actually went.

### A41 (09/12, V14 Phase-0 probe) — a bug fixed in one script was not fixed in its sibling; the probe lost its last stage
`nll_*.pt` stores Python lists, not tensors. The bug surfaced and was fixed in `theory_v14.py` one hour before the probe ran, but `probe_body.py` kept `v.double()`. The probe crashed after the concurrency stage, so the RTX weight-loading measurement (stage 4) never ran. That cost ~5 min of RTX time; the rest of the probe was kept.

**Rules:**
1. When a data-format bug is found, grep every script that reads that format (`grep -rn "nll_" scratch/ qlab/ analysis/`) and fix them all.
2. Run every new probe end-to-end on CPU against stored files (here: the V13 `nll_*.pt`) before pushing.
3. Put cheap, independent stages first or in separate try-blocks, so one failure does not lose the others.

**Addendum to A40:** `/kaggle/input` is a `fuse.gcsfuse` mount, which is why random, lazy mmap access is so slow. Sequential reads of the per-layer 70B files on a CPU kernel ran at 0.15 GB/s (1 thread) and 0.31 GB/s (8 threads, sha256 included).

### A42 (09/12, V14 70B dry run v1) — GPU OOM in the per-layer stage; the resident-layer budget only covered the forward stages
`load_model_layered(reserve_gb=30)` kept 34/80 Llama-3-70B layers on the GPU. Eval, Fisher (peak 72.4 GB) and zero-shot all passed, then `sequential_quantize` hit OOM in `cholesky_inverse` (3 GB requested with 87.5 GB allocated). The reserve had been sized from the forward pass. It did not count the per-layer GPTQ working set (H per linear, fp32 weight copies, calibration activations) or allocator fragmentation. Cost: about 20 min of RTX time and one re-push.

**Rules:**
1. Size `reserve_gb` from the most memory-hungry stage (the per-layer quantizer), not from eval. 44 GB is used for 70B on the 96 GB RTX.
2. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in every job. It is now set in qlab.py before torch initializes CUDA.
3. A dry run must exercise every stage type a real job will run (load, eval, Fisher, per-layer quantize, snapshot/restore, zero-shot) before the real jobs start.

### A43 (09/12, V14 70B dry run v2) — AWQ feature buffers were sized for small models; OOM at 70B
After the A42 fix, GPTQ ran through, then `awq_transform` hit OOM. The captured layer inputs sit on the GPU: 128×2048 tokens × (3×8192 + 28672) columns in bf16 is 28 GB. `x.abs().float().mean(0)` then asked for another 14 + 28 GB of temporaries. A42 sized the memory budget from GPTQ alone and did not check every per-layer method.

**Fix:** when the model is offloaded, the features go to pinned host RAM (host RAM has room: 100 GB RSS out of 177 GB). Every consumer already moved chunks to the GPU. `x_max` is computed as a chunked fp32 column sum on the GPU. The CPU offload tests remain bit-identical. Resident models (≤ 8B) keep the old code path unchanged.

**Rule:** for each per-layer method, write the peak memory down as a formula (tokens × width × bytes, temporaries included) and evaluate it at the largest model before the dry run. The dry run then confirms the estimate instead of finding the problem.

### A44 (09/12, V14 kernel WP1) — the tier kernel's W2g64 gap was the output permutation and K-imbalance, not "branching"; measure diagnostics in isolation
H-SPEED W2g64 failed (RTX 1.216, L4 1.241). Cause by cause, each found with a diagnostic variant (`<method>@<opt>` in bench_v14):
1. **Uneven autotune space.** `BLOCK_K = min(BLOCK_K, g)` gave uniform g64 the (128,64) shape, and it picked it for every linear. The g128 tier kernels never had it. Fix: `SP_V14_CONFIGS` adds (32,64), (128,64), (256,64) for EVERY method. This also made uniform about 20 % faster on both GPUs. Disclose: the baseline was retuned with the wider space.
2. **Output permutation (about 11 % of the layer on RTX).** Tier rows are sorted by bits, so the result is scattered back to the original order. The tier kernel on an all-2-bit g128 matrix, with vs without a random perm: 1.138 vs 1.024. Cost was the perm load latency on the critical path (after the K loop / in the cast). Partial fix: perm loaded before the K loop + scattered atomics (`perm_mode="atomic"`) → 1.058. Full fix: `qgemm_tier_lohi` (unpack 4). w - z = (a - z_lo) + 4 (p - z_hi), so the low 2-bit plane of ALL rows is stored in original order and processed exactly like uniform (no permutation). Light "hi" items add the 3/4-bit high planes into their rows.
3. **Heavy tiles.** The 3/4-bit items cost 1.5-2x a 2-bit item: balanced K-chunks (`+10*level`), heavy items first.
4. Ruled out on RTX: block-table load latency (replaced by scalar arithmetic, no change); vectorisation (same v4 loads as uniform); merging the high-plane work into the same loop iteration as the low plane (more registers on sm_89, slower on T4, opt-in `unpack=3`).
Result (dev, M=1 layer, tuned over `SP_V14_UNPACKS`): W2g64 RTX 1.042 / L4 1.005, W3g128 RTX 1.015 / L4 1.067. The W3g128 L4 cell got worse because the wider space sped uniform up more than tier. Its per-linear sums are equal (tier 0.577 vs uniform 0.595 ms) but the graph layer is not (0.93x vs 0.83x of the sum): per-linear tuning in isolation (cold L2) is not the layer optimum.
**Infrastructure:** the first two spare accounts were `t4_only` in `work/account_rules.json` (both pushes `QLAB_NO_GPU`). Each dev bench session cost about 15 min of RTX quota (boot + pip + compile), not the 2-3 min of bench time. 10 sessions = 2.5 h. **Rules:** check `account_rules.json` before choosing an account. Read the quota (`kg/whoami.py`) after every 2-3 pushes. Pack more variants per session.
Tool: register counts without a GPU: `triton.compile(ASTSource, GPUTarget("cuda", 89, 32))`, then the bundled `ptxas -v` on `asm["ptx"]`.

### A45 (09/12, V14 70B jobs v1) — all four 70B jobs died silently right after data load (full-model disk snapshot)
The dry run only snapshotted 2 layers. The real jobs snapshot all 80 layers (141 GB) to local disk. Each one died seconds after `model=...` with no traceback, the signature of a host OOM kill. The most likely cause is 141 GB of dirty page cache charged to the container cgroup on top of ~110 GB of pinned, unreclaimable weights (cgroup limit 188 GB). Cost: ~4×5 min of RTX time.

**Fix:** fsync each layer file and `posix_fadvise(DONTNEED)` it after writing and after reading. The snapshot root is checked to be a real disk (not tmpfs) with enough free space. Host memory (max RSS and cgroup `memory.current`) is logged every 20 layers.

**Rules:**
1. A dry run must exercise each stage at full size, at least once, wherever memory or IO scales with model size (snapshot, restore). Two layers are not enough.
2. Log host memory at every stage boundary, so a silent kill can be placed.

### A46 (09/12, V14 70B jobs v2/v3) — the disk snapshot still counted as container memory; replaced by source files + AWQ replay
The new logging (A45) showed where the memory went:
- Pinned host weights appear as `shmem`, 105 GB.
- Every snapshot file written to `/tmp` (overlay) stayed charged as `file` memory, about 1.7 GB per layer. `fsync` + `fadvise(DONTNEED)` did not release it.
- The container reached its limit around snapshot layer 60–80 and was killed without a traceback.
Cost: 2 × 4 short RTX attempts.

**Fix:** offloaded models write no snapshot at all.
- `snapshot_weights(model, from_source=True)` refers to the sha-verified input files, and `restore_weights` re-reads them (≈ 2 min at 1.1 GB/s).
- After AWQ, `from_source="awq"` re-reads the files and replays the recorded AWQ edits (scales + clip values, ≈ 2 GB host) with the same `_awq_apply` code on the same device.
- Tests: the source restore is bit-exact, the AWQ replay is bit-exact, and offloaded AWQ equals resident AWQ.

**Rules:**
1. On Kaggle, local-disk writes on the overlay root are not free of memory accounting. Treat any large temporary file as RAM unless a measurement shows otherwise.
2. When debugging a silent kill, log `memory.stat` (anon / file / shmem), not only RSS.

### A47 (09/12, V14 L70-B v4) — zero-shot token budget too large for 70B on the GPU
`zs_tok_budget` = 262 144 tokens per forward pass means 128×2048 tokens. One MLP intermediate is 14 GiB at 70B width (28 672), and three of them are alive at once. The PPL eval at bs 16 passed; the zero-shot pass then hit OOM. The dry run scored only 20 items, so the batch was never full. Fix: 65 536 tokens (memory only, the same for every 70B configuration; protocol amended before any 70B result). Speed cost is small: compute per batch (~22 s) still dwarfs the 2 s host→GPU stream of the offloaded layers.

**Rule:** a dry run must use the production batch size for every batched stage, with enough items to fill one full batch.

### A48 (10/12, V14 L70-A) — the 70B AWQ job was killed by the host OOM killer after 3 of 4 variants
`shmem` stayed at 135 GB after AWQ: 105 GB of offloaded weights plus about 30 GB of AWQ feature buffers. The feature buffers were freed after the transform, but they were pinned, so the CUDA host caching allocator kept the blocks. Max RSS reached 180 GB of 188 GB, and the process was killed during the 4th variant (`tier_row_fisher_234_rtnq`). Results of the first 3 variants were kept.

**Fix:**
- The AWQ feature buffers are no longer pinned (values unchanged).
- `gc.collect()` + `torch._C._host_emptyCache()` run after AWQ.
- The missing variant is re-run alone as `v14-l70-a2`.

**Rule:** pinned host memory is never returned to the OS while the process lives. Pin only buffers that last the whole job.
