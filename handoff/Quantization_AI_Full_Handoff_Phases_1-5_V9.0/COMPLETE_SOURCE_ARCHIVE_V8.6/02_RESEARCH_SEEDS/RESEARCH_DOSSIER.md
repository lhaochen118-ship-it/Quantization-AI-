# Research dossier — những gì đã suy luận và các đầu mối đã tìm

**Trạng thái:** toàn bộ candidate, ranking, proposed method, mathematical hypotheses và experiment designs dưới đây là đề xuất, không phải findings thực nghiệm. Paper metadata có trạng thái riêng trong CSV. Không được dùng nguồn chưa xác minh như citation trong manuscript.

## 1. Bản đồ lĩnh vực và xếp hạng V1

Weight (INT4/2/binary), activation/outliers/transforms, KV/state/long context, QAT, error geometry, mixed precision, LLM/DiT/MoE/SSM, GPU/CPU/NPU systems. Các điểm ưu tiên chủ quan ban đầu (novelty 30%, importance 25%, theory 20%, feasibility 15%, deployment 10%): temporal hybrid 93; error geometry 91; reasoning/agent 88; hardware-constrained precision 86; recurrent/world model 85; distribution robustness 83; diffusion trajectory 82; MoE 80; ultra-low-bit training-free 79; low-rank compensation 78; adaptive KV 77; joint pruning–quantization–low-rank 76; data-efficient QAT 75; multimodal 74; agent-driven discovery 70. Các điểm này không phải xác suất accept và đã bị thay thế bởi lựa chọn cạnh tranh V2/V3 do literature overlap.

## 2. Candidate A — Function & Geometry-Aware Quantization (ưu tiên sơ bộ V2)

Working title: Beyond Reconstruction Error: Function-Aware Quantization for Large Language Models. FPTQuant, Dissecting Quantization Error, WUSH, DRQ, QuaRot, SpinQuant, Preserve-Then-Quantize là closest-work seeds. FPTQuant official ICML page cho thấy các phép biến đổi bảo toàn hàm nhẹ cho attention; đây là điểm xuất phát, không phải novelty của ta.

- A1: Cùng local MSE, sai số khác hướng có thể tạo output degradation khác nhau. Control: matched norm, cùng layer, nhiều direction/random seeds.
- A2: Tương tác sai số liên layer có cấu trúc; đo single vs joint quantization và interaction contrast, kiểm soát nonlinear metric.
- A3: Transform/calibration tối ưu trên một domain không chuyển tốt sang domain khác; đo calibration vs held-out domains.
- A4: Low-rank/structured transform bảo vệ functional subspace tại overhead thấp; đối chiếu magnitude/MSE/Fisher-aware methods, same budget.
- A5: Joint geometry, bit allocation, hardware cost có lợi hơn từng phần riêng; chỉ làm nếu pilot chứng minh trade-off.

Mục tiêu ứng viên: thay ||Y−Yhat||² bằng E[ΔYᵀ G ΔY], G xấp xỉ Fisher/Gauss–Newton/low-rank sensitivity. Đây là objective quen thuộc, không tự nó tạo novelty. Cần tìm cross-layer error geometry hoặc distribution-dependent mechanism mới, dự báo được lỗi trên held-out và dẫn đến thuật toán có chi phí thấp. Khảo sát Hessian-aware PTQ và recent robust methods thật kỹ.

Pilot: hai checkpoint nhỏ khác family; RTN/closest rotation baseline; matched-MSE noise injection, layer pairs, domain shift; đo NLL/KL và task metric. Nếu G không dự đoán tốt hơn MSE trên held-out, hoặc closest paper đã làm tương tự, kill/revise. Nếu có bằng chứng, thử structured transform/precision allocation, chỉ một core module trước.

## 3. Candidate B — Temporal Error Structure & Recurrent-State Quantization

Working titles V1: Beyond Local Reconstruction: Temporal Stability-Aware Quantization for Hybrid Language Models; TrajQuant (chưa kiểm tra trùng tên). V2: Structured Temporal Error Compensation for Low-Bit Hybrid Language Models.

V1 đề xuất mô hình hóa joint KV/state error; V2 giảm ưu tiên vì STEPQuant, LoReS và joint KV/state đã trực tiếp nghiên cứu. Nguồn joint paper ngày 28/11/2026 cần đọc full-text để kiểm chứng nhận định trước rằng coupling yếu trong setting của tác giả; không coi nhận định này là quy luật tổng quát.

- B1: temporal quantization error có correlation không độc lập; đo autocorrelation theo layer/horizon, đối chiếu rounding.
- B2: cùng norm nhưng hướng/dấu khác cho long-horizon impact khác nhau; matched norm intervention.
- B3: khai thác cross-time terms để giảm compensation overhead; low-rank correction đối chiếu full feedback và no feedback cùng actual memory.
- B4: state/horizon khác nhau cần precision khác nhau; static vs adaptive policy, tính metadata/kernel overhead.
- B5: NLL không phản ánh đầy đủ reasoning/state retention; teacher-forced vs free-running và long-context control.

Toán học sơ bộ: h_t=f(h_{t−1},x_t), hhat_t=Q_b(f(hhat_{t−1},x_t)). Với cùng input sequence, e_t=hhat_t−h_t ≈ J_t e_{t−1}+ε_t (bỏ remainder bậc cao; ε_t là sai số mới tại trạng thái đã perturbed). Nếu e_0=0, e_T ≈ Σ_{k=1}^T (J_T ... J_{k+1}) ε_k, tích rỗng là identity. Với A_t là ánh xạ sensitivity từ state error đến output tại T, δy_T≈Σ A_t ε_t. E||δy_T||² ≈ Σ E||A_t ε_t||² + 2 Σ_{s<t} E[ε_sᵀ A_sᵀ A_t ε_t]. Đây là khai triển đại số quen thuộc, không phải theorem nguyên bản. Free-running token đổi cần phân tích riêng, không áp dụng tuyến tính hóa cố định input một cách máy móc.

Joint factorial test: FP KV/FP state (control), INT4 KV/FP state (A), FP KV/INT4 state (B), INT4/INT4 (AB). Nếu D là degradation so với control trên cùng metric, I=D_AB−D_A−D_B. I khác 0 không tự chứng minh causal mechanism; kiểm soát nonlinear metric, pair prompts, CI, memory budget, architecture. Nếu interaction yếu như closest work, không cố phát triển coupling method.

TrajQuant conceptual pipeline: pretrained → trajectory profiler → cheap temporal sensitivity estimator → precision/transform optimization → quantized checkpoint → scientific/hardware evaluation. Objective candidate L_trajectory+λL_stability+μL_output, Memory≤Mmax, Latency≤Tmax. Chưa có implementation. Cần estimator đủ chính xác/rẻ và khác biệt với Gramian, STEPQuant, LoReS, residual/update preservation. Đo 16/128/512/2048 steps nếu context/VRAM cho phép, recurrent models và hybrid; KV-only baseline phù hợp.

## 4. Candidate C — Decision-Preserving Quantization

Working title: Quantizing Decisions, Not Just Weights: Preserving Behavioral Reliability in Low-Bit LLMs. Tận dụng kinh nghiệm Qwen/business agent nếu user cho phép sử dụng artifacts cũ. Không cần phụ thuộc dataset riêng.

- C1: PPL không đủ dự báo reasoning accuracy, kiểm tra nhiều configs và tasks held-out.
- C2: một số token quyết định ảnh hưởng lớn đến rollout, đo perturbation matched-norm và decision flips.
- C3: calibration thông thường phân bổ budget vào token ít ảnh hưởng, so cùng calibration tokens.
- C4: counterfactual rollout dự báo hậu quả của flip tốt hơn margin/entropy đơn thuần; tránh đánh giá theo ground-truth test.
- C5: static checkpoint bảo toàn decision không cần dynamic inference routing; nếu không thắng, xem xét giới hạn.

Objective candidate: Σ_t w_t KL(p_t || phat_t), w_t dựa trên downstream consequence của intervention, không chỉ entropy/margin. So với generic logit distillation, critical-step, uncertainty-aware, on-policy/reasoning QAT (Right On Q). Tránh khẳng định counterfactual calibration mới khi chưa novelty audit. Pilot: matched teacher-forced NLL, free-running reasoning/task success, logit margin/flip, tool schema validity nếu liên quan; paired seeds/token budget.

## 5. Danh mục 30 research hypotheses (V1)

| ID | Ý tưởng | Thí nghiệm bác bỏ đầu tiên |
|---|---|---|
| A01 | Functional subspace quantization | Nhiễu norm bằng nhau trong các eigenspace |
| A02 | Directional error | Cùng MSE, khác hướng, đo output |
| A03 | Nonlinear sensitivity geometry | First vs second order prediction |
| A04 | Cross-layer error cancellation | Single/joint perturbation, interaction |
| A05 | Error spectrum optimization | Spectrum vs downstream correlation |
| A06 | Equivalence-class quantization | Fixed vs learned vs structured transform |
| B01 | Horizon-aware allocation | Impact qua 16–2048 bước |
| B02 | State stability | Repeated quantization theo horizon |
| B03 | Coupled-memory quantization | Factorial KV/state experiment |
| B04 | Error-feedback subspace | Full/low-rank/no feedback matched memory |
| B05 | Temporal error correlation | Autocorrelation và rounding control |
| B06 | Stability-constrained bits | Bound prediction trên toy state |
| C01 | Decision preservation | Critical vs normal token perturbation |
| C02 | Tool-call boundary | Tool-selection/arguments sai dù PPL gần nhau |
| C03 | Quantized reasoning recovery | Targeted vs generic QAT cùng compute |
| C04 | Uncertainty preservation | ECE/Brier/selective accuracy |
| C05 | Semantic drift | Teacher-forced vs free-running |
| C06 | Counterfactual calibration | Random/margin/entropy calibration control |
| D01 | Latency-constrained bit search | Latency lookup thực tế |
| D02 | Kernel-aligned transform | Dense/block/fused overhead |
| D03 | Joint weight/activation/state budget | Pareto frontier cùng memory |
| D04 | Energy-aware quantization | Power/runtime đo thật |
| D05 | Workload-aware precision | Batch/context/concurrency sweep có chọn lọc |
| D06 | Cross-device compiler | Export 2 backend nếu khả thi |
| E01 | Expert-routing preservation | Routing mismatch |
| E02 | Expert co-activation | Frequency vs co-activation sensitivity |
| E03 | Cross-modal error geometry | Encoder/projector/LLM perturbation |
| E04 | World model rollout stability | Rollout error theo prediction horizon |
| E05 | Calibration-free sensitivity transfer | Small→large family transfer |
| E06 | Unified sequence quantization | Estimator dự báo trên LLM/recurrent/diffusion |

Đây không phải 30 module phải triển khai. Ý tưởng ưu tiên cũ B01+B03+B06, A01+A02+A06, C01+C02+C06; D01+D02+D03 hỗ trợ deployment. Sau literature cập nhật V2, A được ưu tiên sơ bộ nhưng B/C cạnh tranh. Các hướng MoE, diffusion, world model, sub-1-bit, pruning+quantization và agent discovery chỉ mở lại nếu có evidence mới vượt trội.

## 6. Experimental seeds E01–E12

E01 layer sensitivity; E02 matched-MSE directional noise; E03 temporal noise injection; E04 KV/state factorial; E05 cross-layer cancellation; E06 context length scaling; E07 teacher forcing vs free-running; E08 bit sensitivity; E09 calibration distribution shift; E10 Jacobian/sensitivity approximation vs actual damage; E11 hardware profiling; E12 cross-architecture validation. Thêm decision flip/logit margin và prototype comparison cho C. Mỗi ID là nhóm thí nghiệm, không phải job đã chạy. Đăng ký experiment riêng theo template, có controls và kill criteria.

## 7. Những nguy cơ novelty cần đặc biệt chú ý

Rotation/outlier suppression, Hessian/Fisher, mixed precision, low-rank correction, adaptive KV, on-policy calibration, agent-based search, robust distribution shift, recurrent dynamics và diffusion error propagation đã có nhiều nghiên cứu. Các seed QDA, DRQ, Right On Q, LoReS, STEPQuant, joint KV/state, Q-Sched phải kiểm tra trực tiếp. Không gọi novelty là "kết hợp A+B" nếu không có nguyên lý mới, kết quả mới hoặc giải quyết gap rõ ràng. Tìm backward/forward citations, concurrent preprints, code commits và rebuttal/appendix.

## 8. Engineering direction

Tận dụng FastForward/FPTQuant hoặc TorchAO/HF/LLM Compressor. Phân tích model loader → calibration → trace → sensitivity → scales/rounding/transforms → fake quant → packing/export → real kernel → evaluation. Chỉ viết custom kernel nếu lợi ích không thể đạt qua backend hiện có. API mong muốn: QuantConfig(target_memory_gb, weight_bits, state_bits, objective, backend), profile(model, calibration_data), optimize(), export(path). API minh họa, không phải code hoạt động. Sản phẩm cuối cần ít nhất CLI hoặc reproducibility script, config, tests, license, checkpoint creation và limitations.
