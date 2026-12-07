# 05 — Exploratory Experiments

**Quantization AI | V8 | 05/12/2026 | BLOCKED — CPU diagnostics only**

## 01 | Executive summary

**Gate: BLOCKED (partial CPU execution).** Người dùng đã cho phép Bước 5. Đã mở lại gói V7, xác minh manifest và giữ nguyên pilot gốc. Không có CUDA hoặc quyền GPU được xác minh; runtime DNS không truy cập được checkpoint và repo. Chạy hai lần cùng diagnostic CPU cho SEA, PGRE và CNRG, tổng 9 lần train nhỏ mỗi lượt (6 mạng digits, 3 policy synthetic), 234 dòng metrics, 7 CSV khớp byte-for-byte. Không chạy Bước 6, không chọn main/backup.

Ngân sách thực tế: 0 GPU-hours. Thời gian wall-clock trong chương trình CPU lần 1: 7.010 s; lần 2: 6.994 s (không gồm import, không phải benchmark throughput). 900h/tuần là quota do chủ dự án cung cấp chưa xác minh, 360h screening và 180h shared baseline chưa mở.

Phán quyết khoa học: SEA mixed, PGRE inconclusive, CNRG negative đối với proxy đã kiểm tra. Cả ba LLM hypotheses vẫn UNTESTED/BLOCKED. Không dùng kết quả mô hình nhỏ để bác bỏ hay xác nhận hiệu quả trên Qwen/Llama.

## 02 | Protocol và admission

V7 yêu cầu Qwen3-1.7B và Llama-3.2-3B cho nhóm A; Qwen3-4B và Llama-3.2-3B-Instruct cho C. C4/WikiText/ARC/HellaSwag/GSM8K và mock tool splits phải được pin/hash. Các tầng 12+36+72h mỗi ứng viên chỉ mở sau khi qua gate trước. Toàn bộ điều kiện này còn bị chặn.

Admission thực tế: PyTorch 2.10.0+cpu, cuda.is_available=False, 0 thiết bị; nvidia-smi không tồn tại; không thấy credentials/cache phù hợp. Curl tới Hugging Face và GitHub trả lỗi DNS 6. Public HTML có thể đọc bằng web; không đồng nghĩa runtime tải model hoặc chạy repo được. Không kiểm tra được provider, license, revision và quota reset.

Amendment được ghi rõ: thực nghiệm CPU chẩn đoán cơ chế, không phải thay thế pilot. Không đọc final-test. Seeds 11/23/37, torch deterministic, một thread. Digits từ sklearn, split 60/20/20 train/cal/dev theo seed, disjoint trong seed (không độc lập giữa seeds). MLP 6 block 64x64, plain và residual h+0.4 ReLU(Wh+b); Adam 40 epochs, lr .003, batch 128. Synthetic policy 2400 train/600 cal/800 dev; 20% demo lỗi có chủ đích.

Quantization RTN symmetric W3/4/8, scale FP16 per-row group; roundtrip kiểm tra code integer. Custom bit payload cộng scale và mọi tham số FP32 không lượng tử hóa; không tính external layout/header, không phải format triển khai. Decode FP32 để tính toán, không đo latency, memory VRAM hay tokens/s. Tất cả lựa chọn model/candidate bằng calibration, dev oracle chỉ để tính regret hồi cứu. Không claim comparable throughput.

## 03 | SEA-PTQ: Signed Execution-Advantage

Mục tiêu hẹp: signed action utility có cải thiện chọn cấu hình so với giữ nguyên dense decision hay không? Môi trường CPU chỉ có 4 action và utility nhị phân, action tương đương được định nghĩa bằng cùng success. Dùng 16 cấu hình W3G32 clipping, cùng 17,680 bytes (payload custom). Objective signed: minimize -E[sum p_q(a|s)(U(s,a)-U(s,a_dense))]. Unsigned dùng |U-U_dense|; KL, flip và RTN là controls chẩn đoán. Không phải OnPTQ reproduction.

Dữ liệu dev, tỷ lệ thành công (%):

| Seed | FP32 | RTN | KL | Flip | Unsigned | Signed |

| --- | --- | --- | --- | --- | --- | --- |

| sea-11 | 76.875 | 79.625 | 75.500 | 79.500 | 78.500 | 81.500 |

| sea-23 | 81.125 | 79.000 | 81.750 | 81.750 | 81.375 | 80.500 |

| sea-37 | 78.625 | 77.375 | 77.125 | 78.125 | 78.125 | 78.125 |

Signed vs unsigned: +3.00 pp (seed 11; CI [0.875, 5.00]), -0.875 pp (23; [-2.50, 1.00]), 0 pp (37; same candidate). Signed vs flip +2.00, -1.25, 0 pp. Mean signed 80.04%, flip 79.79%, unsigned 79.33%. Bootstrap 2,000 paired resamples within seed, unadjusted, not confirmatory. Seed 11 gain vs strongest observed control only +1.875 pp. Seed 23 worse than KL/flip; seed 37 identical unsigned/flip. No robust advantage. Exact utility and injected demo noise make toy setting optimistic; no long rollout, no AUPRC or teacher-token parity. Original cheap gate untested.

## 04 | PGRE: Packable Granularity Return Envelope

Câu hỏi: local correction có vượt global granularity tại cùng giới hạn byte? Mỗi mạng có 128 cấu hình: hai tập con 64 (W4G16 hoặc W8G32 patch lên anchor W4G32), trùng anchor một lần, thêm global W4G8. Tổng 768 cấu hình. Cùng budget upper bound, chọn từng arm bằng cal NLL. Global: chỉ 4 cấu hình đồng nhất; local: mixed subsets; oracle restricted set trên dev. Không dùng oracle để chọn.

Payload minh họa trên digits: FP32 119,080 bytes; W4G32 34,600; W4G16 36,136; W4G8 39,208; W8G32 46,888. Ba caps 36,136 / 39,208 / 40,744 bytes. 18 dòng so sánh (6 mạng x 3 budget).

| Family | Rows | Local wins | Global wins | Mean G−L |

| --- | --- | --- | --- | --- |

| plain | 9 | 3 | 6 | -0.001871 |

| residual | 9 | 9 | 0 | +0.002479 |

12/18 local wins, 6/18 global wins; no exact byte match (0/18). These repeated rows are correlated. Mean regret of always-global 0.003982; selecting either via cal NLL 0.003888 (~2.38% reduction, below 15% target even as diagnostic). No fitted crossover rule or uncertainty; 6 models but same dataset. Plain seed 37 weak dense accuracy (79.72%). Under budget cap does not establish matched byte crossover, nor refute N303. No GPTQ/BALANCER or task noninferiority. Original gate blocked.

## 05 | CNRG: Conditional Nonlocal Residual Graph

6 block, anchor W4G32, toggle W8G32; chọn 3 trong 6: 20 feasible plans với cùng byte. Trên mỗi mạng đo 1 anchor + 6 single forwards; random 8/15 pairs. Vector residual r_ij=z_ij-z_i-z_j+z_0. So vector-additive, vector-pair, loss-pair (scalar correction to additive-logit loss) và direct search 15 configs. Pair và direct dùng 15 profiling queries, additive 7. Oracle 20 plans trên dev là evaluation ngoài budget profiling, không dùng để chọn.

120 triples = 6 x 20, cũng nằm trong PGRE grid; không cộng như thí nghiệm độc lập. Đây chỉ là một anchor và cạnh ngẫu nhiên, chưa có chọn cạnh theo stability, far/adjacent control hay second anchor. NLL ở đây là nats/example, không phải nats/token.

| Arm | Mean cal RMSE | Mean dev regret | Profile queries |

| --- | --- | --- | --- |

| vector_additive | 0.00027026 | 0.00392606 | 7 |

| vector_pair | 0.00017734 | 0.00392606 | 15 |

| loss_pair | 0.00017829 | 0.00392606 | 15 |

| direct_15 | N/A | 0.00375814 | 15 |

Vector pair improves average RMSE ~34.4%, 5/6 models; residual seed 11 worsens 18.3%. All three proxy arms have identical dev regret per run. Direct search beats them on residual seed 11, ties other five. Thus pair prediction improvement did not translate to better allocation in this grid. Not enough to reject full conditional graph or claim novelty over CoopQ/CASA. No CNRG promotion based on RMSE; original LLM gate blocked.

## 06 | Closest baseline audit

Mở lại tám nguồn công khai (selected sections hoặc abstract, không full-code audit). Không công trình nào được reproduce. Các control bắt buộc vẫn giữ nguyên. Không xem các toy comparators là official methods.

| Method | Remaining comparator requirement |

| --- | --- |

| CoopQ/SPQE | Shapley progressive quantization, binary quadratic allocation; match total forward queries, not only swaps. |

| CASA | Keep cross-layer refinement and actual calibration acceptance as required comparator; not reimplemented. |

| MixQuant v2 | Context-aware distortion and plan-aware parameters occupy generic conditional sensitivity; no runtime parity. |

| OnPTQ | Consequence-only, mismatch, near miss and random at fixed state budget; full method is not a simple unsigned utility score. |

| FragCal-DC | Recipe can be pinned from appendix, but download, terms and artifact hashes still unverified. Task-targeted calibration mandatory. |

| DPQ | Low-margin selection and anchor mixture within fixed GPTQ; distinct from candidate scoring. |

| BALANCER | Rank/bit gain curves from calibration; requires actual export parity; no reproduction. |

| Quantization Damage | Global granularity strong RTN comparator; local digits results cannot refute LLM-specific claim. |

Nguồn và phạm vi kiểm tra: closest_baseline_admission.csv. OnPTQ App D.5 uses fixed-state mismatch/consequence/random; DPQ §4.2 selects by doubt and anchors; FragCal-DC App E lists pinned upstream revisions. No actual download or license verification.

## 07 | Gate, resource và next action

Cả ba LLM tracks: BLOCKED_NOT_RUN. Không áp ngưỡng kill trên mô hình nhỏ thay cho LLM. Kết quả CPU hướng dẫn giảm lãng phí: nếu SEA không vượt strong controls khi có rollout thật, dừng; PGRE phải chứng minh crossover có byte parity, không dùng cap-only như bằng chứng; CNRG ưu tiên oracle regret hơn RMSE.

Ngân sách chưa đặt lịch: shared 180h, mỗi ứng viên 120h, discovery 120h, prototype 60h, reserve 180h. 30 aliases theo V7, 30h mỗi acc do user báo, actual=0, remaining verified=UNKNOWN. Không tự động tiêu hết quota.

Next action trong cùng Bước 5: cung cấp hoặc kết nối môi trường GPU được phép dùng; kiểm tra SKU/quota/license; pin model/data/code, freeze split hashes; smoke BF16 + RTN rồi kiểm tra parity và strong controls; chỉ sau đó mở cheap tier 12h. Không bắt đầu Bước 6 vì chưa có bằng chứng đạt gate.

Deliverables: report PDF/MD, baseline_results.csv (CPU only), hypothesis_validation.csv (CSV thay XLSX để dễ diff và tái lập), preliminary_findings.md, failed_experiments.md, raw_results/, src/, registry, GPU ledger, closest_baseline_admission.csv, limitations, reproduce_cpu.md, remote_admission.md và state/manifest. V7 được lưu nguyên byte trong V8 kể cả live controls chuyển vào archive/V7.

## Sources (selected public pages)

- CoopQ/SPQE: https://arxiv.org/html/2509.15455 (Methods headings; SPQE sampling and diagonal shrinkage ablation)

- CASA: https://arxiv.org/html/2609.25916 (TOC and opening; prior V7 selected §4.2)

- MixQuant v2: https://arxiv.org/html/2607.23047 (TOC §4.1–4.2; prior V7 selected methods)

- OnPTQ: https://arxiv.org/html/2609.36828 (Appendix D.5 Table 9; D.6; setup headings)

- FragCal-DC: https://arxiv.org/html/2611.11079 (Appendix E.1–E.2; checksums and upstream revisions)

- DPQ: https://arxiv.org/html/2608.21019 (§4.1–4.2)

- BALANCER: https://ijcai.org/proceedings/2026/475 (Official proceedings abstract)

- Quantization Damage: https://arxiv.org/html/2609.01587 (TOC and opening; prior V7 §4–5)

## Limitations

See limitations.md and failed_experiments.md; no original pilot gate passed.
