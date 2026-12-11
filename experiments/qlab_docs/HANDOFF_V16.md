# HANDOFF V16: chuyển giao toàn bộ ngữ cảnh cho khung chat mới

_Cập nhật lần cuối: 11/12/2026 ~05:15 UTC._

**Nhánh:**
- `claude/focused-sagan-wln53f` (nhánh làm việc).
- `claude/robust-fisher-seqnorm-allocation` (bản sao, đặt theo hướng hiện tại).

**Không mở PR** khi chưa hỏi chủ dự án.

## 0. Đọc theo thứ tự

1. `CLAUDE.md` và `README.md`: quy tắc dự án. Ghi chú: CLAUDE.md có tên tài khoản thật; đây là file của chủ dự án, chưa sửa, cần hỏi chủ dự án.
2. `experiments/qlab_docs/REPORT_V15_V16.md`: **toàn bộ giả thuyết, kết quả, suy luận, đánh giá NeurIPS, việc tiếp.**
3. `experiments/qlab_docs/DIRECTIONS_V16.md`: 27 hướng D1–D27 và bảng kết luận ở §7.
4. `experiments/qlab_docs/RESULTS_V15.md`, `RESULTS_V16.md`: bảng số sinh tự động (đừng sửa tay; chạy lại analyze).
5. `experiments/qlab_docs/PROTOCOL_V15.md`: giả thuyết đã đăng ký và cách kiểm định.
6. `experiments/qlab_docs/HANDOFF.md`: lịch sử V10–V14.
7. Kinh nghiệm:
   - lỗi QL-A49 đến QL-A55 trong `experience_faults/`;
   - cách hay trong `experience_good/`;
   - kết quả trong `positive_findings/tier_quant_V15.md`, `tier_quant_V16.md` và `negative_findings/tier_quant_V15.md` (có V16-N*).

## 1. Hướng nghiên cứu hiện tại (1 đoạn)

Phân bổ bit hỗn hợp theo hàng (tier_row_fisher_234) thắng GPTQ ở cùng byte trên Llama, Qwen2.5, Llama-3.2, SmolLM2 và Llama-3-70B, nhưng thua trên Qwen3-4B.

Đã khoanh được nguyên nhân: **bộ ước lượng Fisher gộp theo token bị vài chuỗi calib đuôi nặng chi phối** (lệch, không phải phương sai).

**Cách sửa: `seqnorm`**, chuẩn hoá Fisher theo từng chuỗi. Chỉ dùng C4 mà lấp 124% khoảng tier→oracle trên Qwen3-4B W3 (9,945 → 9,227, GPTQ 9,711), giữ lợi ở các mô hình khác, và cải thiện zero-shot và GSM8K.

**Ngoại lệ mở:** Llama-3-8B W2, seqnorm 74,3 so với tier 51,9.

**Khung bài:** "bit allocation is a robust-estimation problem".

## 2. Trạng thái tại lúc chuyển giao (cập nhật 11/12/2026 ~05:15 UTC)

**Job:**
- Plan V16 (`experiments/qlab/plan_v16.json`, 128 job): **127 DONE**, tất cả đã có kết quả trên repo và trong `RESULTS_V15/V16.md`.
- Còn đúng 1 job: `v16-fe-l32-w3g128-s0` (Llama-3.2-3B W3g128 s0, nghiên cứu bộ ước lượng Fisher), kernel `acc59/v16-fe-l32-w3g128-s0-0` trên T4.
  - Đẩy lúc 10/12 21:30 UTC. Lúc 05:05 UTC 11/12 Kaggle báo vẫn RUNNING (khoảng 7,5 h, vượt ước tính 5 h).
  - Kaggle tự dừng phiên ở 12 h, tức khoảng **09:30 UTC 11/12**. Nếu bị dừng: chạy lại với `est_h` 10, tách bớt `fisher_srcs`.
  - Khi xong: `kaggle kernels output acc59/<slug>` (thay tên thật, token qua biến môi trường) vào `experiments/results/v16-fe-l32-w3g128-s0/`, rồi `python3 experiments/qlab/analyze_v16.py`, rồi commit. Hoặc bật orchestrator một lần, nó tự tải.
- **Chưa có plan V17.** Việc tiếp ở §5.

**Orchestrator và lịch kiểm tra:**
- **Orchestrator ĐÃ DỪNG** theo lệnh chủ dự án (11/12 ~05:00 UTC).
- **Lịch kiểm tra hằng giờ `trig_01Auku6kk6PhojcbUWJMUwRh` ĐÃ TẮT** (enabled=false, không xoá). Lịch này bắn vào session cũ; session mới nên tạo lịch riêng.
- **Container bị thu hồi khi chat rảnh** (QL-A57): orchestrator chỉ sống trong lúc có lượt chat. Đợt sau cần lịch kiểm tra ≤ 30 phút, hoặc chạy orchestrator ở nơi bền. Chủ dự án chưa chọn cách nào.
- State orchestrator ở `/tmp/qlab_work` của container cũ, không theo sang khung chat mới. Bản ẩn danh của luật tài khoản và asset nằm ở `experiments/qlab/ops/`.

**Quota GPU** (lần đọc 03:09 UTC 11/12; reset 12/12 00:00 UTC):
- Khoảng 13 tài khoản RTX chính còn 20–28 h.
- acc59 (T4) còn 12,3 h. acc60 (T4) còn 19,3 h.
- **Gần cạn, chỉ còn dùng CPU:** acc58 0,2 h; acc57 0,3 h; acc56 0,4 h; acc55 0,5 h; acc52 0,6 h; acc54 0,9 h; acc51 1,4 h; acc53 1,8 h.
- acc61: bị cấm GPU (2 lần NO_GPU trên T4), còn 30 h nhưng chỉ dùng CPU.

**Thay đổi tài khoản:**
- acc42 đã được chủ dự án verify và accept luật cuộc thi, nên **đã gỡ khỏi danh sách loại RTX** (`excluded.json`). Xem bổ sung trong QL-A51.

**Code mới trong `orchestrate.py`** (11/12; `test_orchestrate_policy` ALL OK):
- `avoid_acc` / `MOVE-ACC`: sau 5 lần RTX thất bại (và đã kiểm tra code), job chuyển sang tài khoản khác.
- `held_by_sibling` / `HOLD-SIBLING`: một job lỗi CODE thì giữ các job cùng mô hình và cùng đường chạy cho tới khi có release mới (QL-A58).
- `ops/start_orch.sh` từ chối chạy khi `QLAB_ACC_ENV` rỗng (QL-A57 mục 6).
- Chưa làm: đồng bộ slot bằng `kernels list --mine` (QL-A59).

**Ẩn danh:**
- Repo không còn tên tài khoản thật, trừ `CLAUDE.md`. Đây là file của chủ dự án và vẫn ghi tên 2 tài khoản T4.
- Lịch sử git cũ còn tên thật. Xoá cần rewrite history; đã hỏi chủ dự án nhưng chưa có trả lời.
- 12 đường dẫn trong `experience_*` trỏ tới tài liệu các hướng CPU đã tách sang khung chat khác (`direction_c`, `vector_search`, ...). Không phải nội dung bị mất; chưa sửa.

## 3. Hạ tầng

### Orchestrator

- Script: `experiments/qlab/orchestrate.py`.
- Đọc plan qua `QLAB_PLAN`, state ở `QLAB_WORK` (mặc định `/tmp/qlab_work`).
- Tài khoản qua biến môi trường `QLAB_ACC_ENV`: mỗi dòng `user:token`. **Không bao giờ là file trong repo.**
- Luật chính:
  - tối đa 2 GPU và 5 CPU mỗi tài khoản;
  - hàng đợi RTX quá 35 phút thì huỷ và đẩy lại (`QLAB_QUEUE_TIMEOUT_RTX=2100`);
  - **không dùng L4** (`QLAB_USE_L4=0`, lệnh của chủ dự án);
  - cách nhau ít nhất 1,5 s giữa các lần gọi API (`QLAB_API_GAP`);
  - job `t4_ok` hoặc `t4_only` ưu tiên tài khoản T4, trừ job có `no_t4` (QL-A53).
- `account_rules.json` (trong WORK): `t4_only` gồm 3 tài khoản, `no_l4` gồm 16. Tạo lại theo `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`.
- Bản ẩn danh của `account_rules.json`, `assets.json` (mô hình đã stage offline theo tài khoản) và `start_orch.sh` nằm ở `experiments/qlab/ops/`. Khi dùng, thay accNN bằng tên thật (bảng ánh xạ ngoài repo, chủ dự án giữ).

**Lệnh khởi động (container cũ):**
```bash
cd experiments/qlab; export QLAB_PLAN=$PWD/plan_v16.json; export QLAB_ACC_ENV="<user:token mỗi dòng, chủ dự án cấp>"; nohup python3 orchestrate.py > /tmp/qlab_work/orch.log 2>&1 &
```

### Môi trường Kaggle

- RTX PRO 6000 **không có internet**. Mô hình phải được stage offline thành dataset (QL-A54). Mô hình chưa stage thì cho chạy T4.
- T4 có internet.

### Release

- `python3 experiments/qlab/release.py` chạy `test_v15`, `test_v16`, `test_offload`, `test_orchestrate_policy`, rồi đóng gói `experiments/qlab/release/`.
- **Phải xanh trước mỗi lần đẩy.** Mỗi job tải đúng bản release (sha ghi trong provenance).

### Plan và phân tích

- `make_plan_v16.py` → `plan_v16.json`. Thêm wave mới bằng cách thêm hàm và slug `v17-*`; nên tạo `make_plan_v17.py`.
- `analyze_v15.py` → `RESULTS_V15.md` + `results_v15.json`.
- `analyze_v16.py` → `RESULTS_V16.md` + `results_v16.json`.

### Cú pháp `fisher_srcs`

- Dạng: `<src>[_true][_skipK][_seqnorm|_mom][_nN][_sS]`, với src ∈ {c4, wikitext2, gsm8k, mixgsm, mixwt, oracle}.
- Biến thể phân bổ: `tierF__<spec>`, `tierP__NN`, `tierS__NN`, `tierC__NN`, `tierM`, `tier_row_kcal_234`, `tier_refish_234`, `tier_refishgm_234`, `tier_row_fisher_<digits>`.
- Rate sweep: `budget_add_bpw`.

### Tài khoản

- Mọi tên tài khoản Kaggle trong repo phải ẩn danh thành `accNN` (QL-A31, QL-A55).
- Bảng ánh xạ tên thật chỉ nằm ngoài repo.
- Có hook `.git/hooks/pre-commit` cục bộ: tự ẩn danh và chặn token. **Hook không theo clone;** container mới phải tự kiểm `git grep` trước khi commit.
- Lịch sử git cũ vẫn còn tên thật. Xoá cần rewrite history, phải hỏi chủ dự án.

## 4. Lỗi gần đây (không lặp lại)

| ID | Lỗi |
|---|---|
| QL-A49–A51 | Xem `experience_faults/` |
| QL-A52 | Đường dẫn test gắn với session id |
| QL-A53 | Job margin OOM trên T4; `t4_ok` ghi đè `no_t4` |
| QL-A54 | Job RTX cho mô hình chưa stage offline kẹt ở TODO |
| QL-A55 | Tên tài khoản thật lọt vào khoảng 512 file kết quả và log |
| QL-A56 | Tổng quát: sửa một chỗ quên chỗ tương tự (grep mọi nơi + assert bất biến) |
| QL-A57 | Container restart giết orchestrator; slot trống phải lấp ngay |
| QL-A58 | Asset offload thiếu; lỗi lặp ở job anh em → giữ job anh em khi có NEEDS_FIX |
| QL-A59 | PUSHFAIL vì đếm slot lệch → đồng bộ bằng kernels list |
| QL-A60 | Không sleep/poll trong turn |

## 5. Việc tiếp: cấu hình job cụ thể (wave V17 đề xuất)

Thứ tự ưu tiên giống REPORT §6.

1. **Seqnorm một phần (sửa Llama W2).**
   - Code: thêm `agg="seqpow"` và `FISHER_OPTS["beta"]`. Trọng số chuỗi `w_s = (Σ v_s)^(−β)`. Spec mới `c4_seqpow<β×100>`. Thêm test vào test_v16.
   - Job: `{model: llama3-8b, cell: w2g64, seeds 0–2, fisher_srcs: [c4, c4_seqnorm, c4_seqpow25, c4_seqpow50, c4_seqpow75]}`, cộng cùng cấu hình cho Qwen3-4B W3/W2 và Qwen2.5-3B W2.
   - Chọn β bằng C4-val PPL (không nhìn WikiText).
2. **Seed bổ sung:** Llama-3-8B W3 s1/s2 (agg), Llama-3-8B W2 s1/s2 (conf), Llama-3.2-3B W3 s1/s2 (T4, `t4_only`, est_h 5).
3. **70B seqnorm:** sao cấu hình `v15-l70-*`, thêm `fisher_srcs=["c4_seqnorm"]`, seed 0–2.
4. **Mô hình mới:** stage offline Llama-3.1-8B, Qwen2.5-7B, Mistral-7B rồi chạy agg W3/W2.
5. **Baseline:** SqueezeLLM, OmniQuant, GPTVQ/AQLM. Ghép tier+seqnorm lên AWQ/rot base cho 3 seed.
6. **Eval:** zero-shot và GSM8K cho Llama-3-8B và Qwen2.5 (gptq / tier / seqnorm); MMLU.
7. **Cơ chế:** log năng lượng gradient theo chuỗi và vị trí vào `fisher_diag.json`. Kiểm định D26.
8. Lý thuyết, rà độ mới, kernel tốc độ.

Mỗi wave mới: chạy `release.py` (xanh) → plan → orchestrator → analyze → cập nhật DIRECTIONS, findings và REPORT → commit.

## 6. Quy tắc bắt buộc (nhắc lại)

- Token Kaggle và HF **không bao giờ** ghi vào file, repo hay memory. Chỉ truyền qua biến môi trường.
- Repo public. Email người dùng là riêng tư. Không ghi tên model AI vào commit.
- Commit kết thúc bằng footer Co-Authored-By / Claude-Session (xem lịch sử).
- Push `git push -u origin <nhánh>`. Không mở PR.
- Không huỷ kernel đang RUNNING của mình.
- RTX hàng đợi > 35 phút → huỷ, kiểm tra toàn bộ code, sửa triệt để, đẩy lại; 5 lần không được → tài khoản khác (`MOVE-ACC`). Hết phiên → đẩy job mới ngay.
- Không sleep hoặc poll trong turn. Dùng background loop hoặc lịch hẹn.
- Tự cập nhật `experience_*`, `*_findings` khi có lỗi hoặc kết quả mới.
- Trả lời chủ dự án bằng tiếng Việt.
- Chế độ tự chủ: chủ dự án cho phép tự chạy, tự đánh giá, tự nghĩ hướng mới. Nhưng **đổi hướng nghiên cứu lớn, mở PR, xoá dữ liệu: hỏi trước.**
