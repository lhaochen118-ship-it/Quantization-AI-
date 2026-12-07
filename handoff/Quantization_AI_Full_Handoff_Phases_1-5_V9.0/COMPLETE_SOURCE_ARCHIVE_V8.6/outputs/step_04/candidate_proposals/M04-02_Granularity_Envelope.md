# M04-02 — Packable Granularity Return Envelope (PGRE)

**Pilot 2 / I04-05** · G03-04/03/05 · I04-06/07/09/10/12. Điểm 88/100. 

## Câu hỏi khoa học
N303 cho thấy chi phí tăng granularity toàn cục hiệu quả hơn local 8-bit layer repair ở một chế độ RTN W4 cụ thể. BALANCER đã có gain curve theo rank/bit. Câu hỏi còn lại: có thể dự báo **crossover** giữa global granularity và local correction tại budget thực, ở quantizer mạnh và nhiều regime, trước khi chạy search tốn kém hay không? Không mặc định crossover tồn tại.

## Mô hình toán
W_l kích thước m_l×n_l; với b bits, group g và aligned row packing, C_l(b,g)=m_l ceil(n_l b/8) + m_l ceil(n_l/g)(s_bytes+z_bytes)+padding/header (formula chỉ là estimator cho row packing; phải thay bằng exact pack bytes). B=Σ_l C_l + unquantized tensors + tokenizer excluded consistently; low-rank factors nếu lưu riêng phải thêm r(m_l+n_l)·dtype_bytes và metadata. Nếu merge rồi quantize lại phải đo chất lượng của weight cuối, không tính logical rank là bytes triển khai.

G(B)=min_{g in legal global plans, C≤B} L_dev(g); S(B)=min_{legal selective plans, C≤B} L_dev(s). Δ(B)=G(B)−S(B), dương nghĩa local tốt hơn. Discrete marginal gain η=(L(b)−L(b'))/(C(b')−C(b)) với denominator >0; zero-cost alternatives so loss riêng. Dự báo crossover bằng 3 features fit cal: slope global gần anchor, concentration Gini của positive patch gains, và interaction/saturation ratio từ two-patch check. Fit logistic monotone khi hợp lý hoặc ridge; không chọn threshold bằng test. Nếu score confidence thấp, always-global. Hurdle decision so best baseline measured at comparable bytes. Tách gain curves estimated by cal from exact held-out losses.

Mệnh đề có điều kiện: nếu mọi feasible local sequence có marginal gain per byte ≤u, tổng gain ≤u·ΔB (telescoping). Một global action cost ≤ΔB với gain >uΔB thắng mọi local sequence thuộc assumption. Single-layer restoration không đảm bảo bound u; interaction có thể phá. Test kiểm tra u bằng small exact subsets, không gọi theorem mới.

## Thuật toán
1. W4 and W3 legal grids; build global per-row/g128/g64/g32 (skip unsupported), scale formats consistent. 3 budgets actual bytes chosen from intersection feasible ranges; record slack.
2. Calibrate candidate actions on 64 chunks: global sweep, 8 local patches by module/row blocks, optional BALANCER-compatible correction after checking export. Measure sparse marginal gains and one joint patch subset; use 2nd calibration half to validate prediction. No fractional layer. Same calibration reuse across arms.
3. Fit a small 3-feature crossover rule with only fit budgets/model family; leave budget interval and family out. Choose global or feasible patch allocation; compare against always-global, greedy local, strongest joint rank/bit baseline. Candidate may abstain to global if no evidence; record abstain frequency.
4. Evaluate same integer B upper bound and plot actual (bytes,NLL,task accuracy) Pareto; matched tolerance ≤0.01 bpw or show unmatched frontier explicitly. Test global saturation: g32 vs g64 etc, assess quantizer-specific group legality.

## Chi phí & controls
O((G+P+J)F(n)+solver) for G global candidates, P sampled patches, J joint checks; no full combinatorial sweep except oracle on 6 blocks. Two PTQ backends RTN/GPTQ required; AWQ W4, D2Quant comparable sub-4, BALANCER (actual export), DRQ optional robust baseline. Same quantized masks and all scales/padding. N303 uses interpolation; recreate its logical setting separately as sanity, never report as real pack. P041 and P044 allocation warnings. Evaluate WikiText-2 held-out and held-out C4 chunks, downstream ARC-Easy/HellaSwag subset; use actual bytes and task noninferiority. If low-rank runtime unavailable, label as analysis, no deployment claim. 

Counterexample: budget +100 bytes, global gain 0.2, two local patches individually gain 0.12 each but joint gain 0.05 due redundant errors. Greedy local wrongly predicts 0.24. Or localized unique error gives one patch gain 0.4; always-global then loses. Neither establishes real crossover. Scale rounding/clipping and model dimensions may confound; factorial fix codes and group metadata, then compare full calibrated arms.

## Gate
Cheap: reproduce direction of N303 in at least one RTN setting, inspect storage ledger and 3 legal budgets; if no feasible match, stop. Pilot: local vs global differences exceed paired uncertainty in at least one regime; learned rule reduces held-out oracle regret ≥15% vs always-global and best fixed alternative on two families, ΔNLL ≥0.005 where regret denominator tiny, downstream noninferiority within 1 pp. If no crossover exists, report negative result and prefer global. A rule that always selects global is not novel. 120h cap.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.
