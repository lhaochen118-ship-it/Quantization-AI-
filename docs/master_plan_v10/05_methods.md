# Phần V. Phát triển phương pháp chuyên sâu

Phần này phát triển bảy hướng. Mỗi hướng gồm: phát biểu bài toán, toán, mục tiêu, thuật toán, giả mã, lý thuyết (chỉ khi có nghĩa), độ phức tạp, chế độ thất bại và giới hạn phần cứng. Ký hiệu theo Phần II.

## V.1 KRONOS-Tier: phân bổ bit theo độ cong Kronecker có cấu trúc module (hướng chính)

### V.1.1 Phát biểu

Cho một mô hình với các ma trận $W^{(\ell)}\in\mathbb R^{m_\ell\times n_\ell}$, một tập định dạng $\mathcal B$ (ví dụ {2,3,4} INT nhóm $g$), và ngân sách byte $B$ tính bằng sổ byte thật: trọng số, scale, zero, chỉ số tier, metadata hoán vị.

Ta tìm một phân bổ $\{b_u\}$ trên các **đơn vị phân bổ** $u$ (hàng, nhóm cột, hoặc ô hàng × nhóm cột) để tối thiểu
$$\mathcal J(\{b_u\}) = \tfrac12\sum_u \omega_u\,E_u(b_u)\quad\text{s.t.}\quad \sum_u C_u(b_u) \le B.$$

- $E_u(b)$ là sai số đầu ra **đo được** khi lượng tử đơn vị $u$ ở $b$ bit bằng backend (GPTQ, hoặc backend khác trong A-05).
- $\omega_u$ là trọng số độ cong:
  - $\omega_r = f_r$ cho hàng (tier hiện tại);
  - $\omega_c = e^{\beta_c}$ cho cột;
  - $\omega_{rc} = e^{\alpha_r+\beta_c}$ cho ô.
- Với k_proj/v_proj, $f_r$ được tính **sau khi loại token sink** nếu chế độ bảo vệ sink bật (A-07).

### V.1.2 Lý thuyết

**[MATH] Định lý V.1 (tối ưu dưới K-FAC với G chéo).** Giả sử:

- (i) $F = A\otimes G$;
- (ii) $G = \operatorname{diag}(f)$;
- (iii) sai số giữa các hàng không tương quan dưới metric $A$. Với GPTQ, điều này đúng theo cấu trúc vì mỗi hàng được lượng tử độc lập với cùng $H = A$.

Khi đó $\mathbb E\,\Delta L = \frac12\sum_r f_r E_r(b_r) + o(\|\Delta\|^2)$. Lời giải của bài toán knapsack nhiều lựa chọn trên $\{(E_r(b), C_r(b))\}$ đạt tối ưu toàn cục **của xấp xỉ bậc hai**, với khoảng cách đối ngẫu có thể chứng nhận.

*Chứng minh:* thay (ii) vào $\operatorname{tr}(G\Delta A\Delta^\top)$; tính tách được của tổng và knapsack nhiều lựa chọn; Lagrangian cho cận dưới $\max_\lambda\sum_r\min_b(f_rE_r(b)+\lambda C_r(b))-\lambda B$. Đã đo: khoảng cách ≤ 1,9e-6 (T2).

**[MATH] Mệnh đề V.2 (tách được trong log ⇒ phân bổ cộng tính).** Giả sử thêm:

- độ nhạy phần tử có dạng $s_{rc} = e^{\alpha_r+\beta_c}$;
- phương sai trọng số có dạng $\sigma_{rc}^2 = e^{\gamma_r+\delta_c}$;
- mô hình rate cao $E = \sigma^2 4^{-b}$.

Khi đó lời giải liên tục là
$$b_{rc}^\star = \theta + \frac{\alpha_r+\gamma_r}{2\ln 2} + \frac{\beta_c+\delta_c}{2\ln 2} = \theta + u_r + v_c.$$

Tức là **bit tối ưu là tổng của một độ lệch theo hàng và một độ lệch theo cột**.

*Hệ quả:*

- Lưới (tier hàng) × (tier cột) có thể biểu diễn chính xác lời giải liên tục. Không cần mỗi ô một bit tự do. Metadata chỉ là $O(m+n)$ thay vì $O(mn/g)$.
- Nếu $\operatorname{var}(v)\ll\operatorname{var}(u)$ thì tier hàng là đủ. Đó là trường hợp q_proj.
- Nếu $\operatorname{var}(u)\ll\operatorname{var}(v)$ thì tier cột (nhóm) là đủ. Đó là trường hợp o_proj và down_proj.

Đây là cơ sở toán cho "chọn trục theo module". Ở rate thấp, phần rời rạc được xử lý bằng knapsack, không dùng công thức đóng (vì N7).

**[MATH] Mệnh đề V.3 (tách sink).** Nếu $k_0, v_0$ (của token sink) được cung cấp chính xác, tức là precompute từ FP16 và lưu trong cache, thì $\partial L/\partial W_k$ không còn số hạng qua $t=0$. Fisher hiệu dụng khi đó là $f_r^{\text{eff}} = \sum_{t\ge1}g_{tr}^2$.

Theo D-KTOK [PRE], $f^{\text{eff}}\approx 0{,}1\,f$ với k/v. Phân bổ tối ưu sẽ hạ bit k/v và đẩy bit sang module khác. Chi phí của sink là $2\,L\,H_{kv}\,d$ giá trị FP16 mỗi sink. Với Llama-3-8B (32 lớp, 8 head KV, d = 128) con số này là 128 KB, không đáng kể so với khoảng 3 GB.

**[MATH] Mệnh đề V.4 (kẹp tập bit).** Với $\mathcal B = \{b_{\min},\dots,b_{\max}\}$ và ngân sách $\bar b = b_{\max} - \epsilon_{\text{ledger}}$, mọi phân bổ khả thi chỉ có thể *hạ* bit so với uniform $b_{\max}$. Do đó
$$\mathcal J_{\text{tier}} - \mathcal J_{\text{uni}} \ge -\sum_{r\in\mathcal D}f_r\,[E_r(b_{\max}) - E_r(b_{\max})] + \sum_{r\in\mathcal D} f_r[E_r(b_r) - E_r(b_{\max})] \ge 0.$$

Lợi ích vì vậy **không thể âm hơn 0** khi ngân sách chạm trần của tập bit. Ở ngân sách gần trần, lợi chỉ đến từ việc giải phóng byte ledger, nên rất nhỏ.

**Dự đoán:** dịch $\mathcal B$ lên {3,4,5,6} khôi phục lợi ở W4 (H-BE1, E03).

### V.1.3 Thuật toán

```text
KRONOS-Tier(model, calib, budget B, formats 𝓑, mode ∈ {row, col, grid, auto}, sink_protect ∈ {on, off})
 1  Fisher pass (1 forward+backward per calib sample, deterministic):
      for each linear W: accumulate f_r = Σ_t g_tr^2 ; a_c = Σ_t x_tc^2 ;
                         if mode ∈ {grid, auto}: s_rc = Σ_t g_tr^2 x_tc^2 (block-accumulated, fp32)
      if sink_protect: for W ∈ {k_proj, v_proj}: exclude t = 0 (and other designated sinks) from f, s
 2  Log-rank-1 fit (mode grid/auto): α_r = mean_c log s_rc − μ ; β_c = mean_r log s_rc − μ ; R² per matrix
 3  Axis choice (mode auto): ratio ρ = var(α)/var(β);
      row-tier if ρ > τ_hi ; col-tier if ρ < τ_lo ; grid otherwise        (τ's fixed in protocol, e.g. 4 and 1/4)
 4  D–R pass: for each unit u and b ∈ 𝓑: E_u(b) = ‖(W_u − Q_b(W_u)) X‖² via backend (GPTQ default; reuse H = XXᵀ)
 5  Cost ledger: C_u(b) = exact bytes incl. scale/zero/tier-index/permutation metadata
 6  Multiple-choice knapsack via Lagrangian bisection on λ (+ greedy repair to hit B exactly);
      record dual bound and gap
 7  Sequential quantization (layer by layer, inputs from already-quantized prefix) with the chosen b_u
 8  Pack: permute rows/cols into tier-homogeneous blocks; emit kernel layout + ledger audit
 9  (sink_protect) precompute FP16 sink K/V for designated sink positions; store with checkpoint
```

**Ghi chú triển khai.**

- Bước 1 và bước 4 đã có trong qlab: `output_fisher`, `row_output_error`, `lagrangian_alloc`, `tier_slim.py`.
- Phần mới:
  - tích luỹ $s_{rc}$ theo khối (với 70B dùng block 1024 × 1024 trên GPU và cộng dồn sang CPU);
  - fit hạng-1-log;
  - chế độ `auto`;
  - mask sink.

### V.1.4 Độ phức tạp

| Bước | Chi phí |
|---|---|
| Fisher pass | $O(N_{\text{cal}}\cdot\text{FLOPs}_{\text{fwd+bwd}})$, khoảng 1–2× thời gian GPTQ ([VSF] §11) |
| $s_{rc}$ | Thêm $O(mn\,T)$ FLOPs mỗi lớp. Bộ nhớ: $mn$ fp32 cho mỗi ma trận đang xử lý |
| D–R pass | $|\mathcal B|$ lần GPTQ mỗi lớp, khoảng 3× GPTQ |
| Knapsack | $O(U|\mathcal B|\log(1/\epsilon))$, không đáng kể |
| Suy luận | Như tier hiện tại; kernel xem V.6 |

### V.1.5 Chế độ thất bại

1. Cấu trúc module của D-KFAC (0,6B) không lặp lại ở 8B/70B. E04 kiểm tra trước khi đầu tư.
2. Trục cột xung đột với act-order: GPTQ hoán vị cột theo diag(H). Cần cố định thứ tự hoặc hoán vị sau khi gán tier cột (tier_slim đã xử lý một phần).
3. Nhiều sink (sink giữa ngữ cảnh, token phân cách). Cần phát hiện sink theo năng lượng gradient, không giả định chỉ có token 0.
4. Lợi bị nuốt bởi backend mạnh (A-05).
5. Ledger: metadata cột cộng metadata hàng có thể vượt lợi ở W3g128. Luôn báo cáo bpw thật.

### V.1.6 Mở rộng (A-03): cơ sở riêng của G

- Tại $v\to o$ (theo head): đặt $W_v' = U^\top W_v$ và $W_o' = W_oU$, với $U$ là vector riêng của $G_v$ theo head. Hàm số không đổi, $G_v$ chéo hoá.
- Tại residual stream: dùng $U$ toàn cục (như $R_1$ của SpinQuant/QuaRot) nhưng chọn theo $G$ thay vì Hadamard ngẫu nhiên. Rủi ro: làm mất tính "phẳng outlier". Cần so sánh với Hadamard.
- Không áp dụng cho gate/up (có phi tuyến theo phần tử).

### V.1.7 Phần cứng

- **Tier hàng (INT):** kernel GEMV hiện có, ngang uniform ở M = 1.
- **Tier cột (nhóm):** mỗi K-slice đồng nhất bit nên hợp với GEMM tensor core sau giải lượng tử theo slice. Ở M ≥ 8, đây có thể là *lợi thế* của tier cột so với tier hàng (V.6).
- **Lưới:** cần kernel 2 cấp. Đề xuất chỉ dùng lưới khi lợi ≥ 0,02 ΔNLL so với một trục.

## V.2 MCC: đo và lý thuyết vượt biên (khám phá)

### V.2.1 Phát biểu

Với cặp mô hình (FP, Q) và tập prompt $\mathcal P$, ta muốn ước lượng, cho mỗi loại biên $\tau\in\{\text{logit},\text{attn},\text{gate},\text{router},\text{commit}\}$:

- tỉ lệ vượt biên $\pi_\tau$;
- phân phối biên $p_\tau(m)$;
- thang nhiễu $\sigma_\tau(b)$;
- hệ số co $c_\tau(b)$;
- khả năng dự đoán Δacc so với KL trung bình.

### V.2.2 Phương pháp đo (forward ghép, không trôi)

```text
MCC(FP, Q, prompts, gen_len)
 1  For each prompt: generate reference continuation y* with FP (greedy and T=0.7 samples, fixed seeds)
 2  Teacher-force y* through FP and Q in lockstep (same prefix) — removes trajectory drift
 3  Hooks record per position t:
      logit margin m_t = z_(1) − z_(2) (FP) and m'_t (Q) ; KL_t ; TV_t
      per head: top-1 key index & score margin (FP), whether Q's top-1 differs
      SwiGLU: sign(gate pre-activation) agreement rate per layer
      MoE: top-k set agreement, router margin
      commit tokens: EOS, answer delimiters, final number tokens (tagged by regex on y*)
 4  Coupled free-running pass (Gumbel-coupled sampling, 2502.01754) → first-fork position, post-fork harm
      (does Q's trajectory still reach correct answer?)
 5  Fit per type: m' = c·m + β + σ·ξ (robust regression on positions with |m| in central range)
 6  Report: π_τ, c_τ, σ_τ, p_τ(0), and leave-one-config-out prediction of Δacc
```

### V.2.3 Lý thuyết đi kèm

- Mệnh đề II.1: TV và lật là bậc một; KL là bậc hai.
- Mệnh đề II.4: vách đá.
- Luật N*.

**[MATH] Bổ đề V.5 (tách biệt phân phối thiệt hại).** Với hai cấu hình Q₁ và Q₂ có cùng $\mathbb E[\mathrm{KL}_t]$:

- Q₁ có nhiễu đều với độ lớn $\sigma_1$ trên mọi vị trí.
- Q₂ có nhiễu $\sigma_2 = \sigma_1/\sqrt{q}$ trên một phần $q$ vị trí, và bằng 0 ở các vị trí còn lại.

Tỉ lệ lật khi đó là
$$\pi_1 \approx p_m(0)\sigma_1/\sqrt\pi \quad\text{và}\quad \pi_2 \approx q\,p_m(0)\,\sigma_1/\sqrt{q\pi} = \sqrt q\,\pi_1.$$

Vậy với cùng KL, **nhiễu tập trung gây ít lật hơn** (vì $\sqrt q < 1$) ở chế độ nhiễu nhỏ. Ngược lại, ở chế độ nhiễu lớn ($\sigma\gtrsim m$), $\Phi$ bão hoà và quan hệ đảo chiều.

Hệ quả kiểm được: thứ hạng giữa "lượng tử đều" và "lượng tử tập trung" (ví dụ tier so với uniform) **đảo chiều** giữa 3 bit và 2 bit nếu đo bằng lật thay vì KL. Đây là một dự đoán sắc của lý thuyết hai chế độ (E09).

### V.2.4 Độ phức tạp và thất bại

- **Chi phí:** chỉ forward. Hook attention cần giữ top-2 mỗi hàng score (không lưu toàn bộ ma trận). Bộ nhớ $O(T\cdot H)$ mỗi lớp.
- **Thất bại:**
  - Teacher forcing che mất hiệu ứng tích luỹ. Bước 4 bù lại.
  - Nhãn "token cam kết" theo regex có thể sai trên MATH. Dùng bộ trích đáp án của qlab (`extract_answer`).
  - Head "argmax-like" ít. Lọc head có entropy attention thấp.

## V.3 Margin-Aware Tier (MA-Tier): phân bổ theo rủi ro vượt biên

### V.3.1 Mục tiêu

Thay $\tfrac12\sum_r f_rE_r$ bằng rủi ro vượt biên kỳ vọng trên tập calibration:
$$\mathcal R(\{b_r\}) = \sum_{t}h_t\,\Phi\!\left(-\frac{m_t}{\sigma_t(\{b_r\})}\right),\qquad \sigma_t^2 = \sum_r \Big(\frac{\partial m_t}{\partial y_r}\Big)^2 E_r(b_r)/n_{\text{eff}}.$$

Ở đây $h_t$ là trọng số hại: 1 cho token cam kết, $\eta<1$ cho token khác, hoặc học từ dữ liệu E08.

### V.3.2 Thuật toán (đa vòng, MM / Lagrangian)

```text
MA-Tier(model, calib_traces, B)
 1  Teacher-forced pass on calib traces: margins m_t, per-row margin Jacobians J_tr = ∂m_t/∂y_r
    (one backward per *selected* position: top-K risk positions by small m_t, K ≈ 2–8k tokens)
 2  Initialize with KRONOS-Tier allocation b^(0)
 3  repeat (≤ 5 iters):
      σ_t from current b ; weights ω_r = Σ_t h_t φ(m_t/σ_t) m_t/σ_t^3 · J_tr^2        # dR/dE_r
      solve knapsack with ω_r in place of f_r  → b^(k+1)
    until allocation stable
 4  Quantize sequentially; evaluate MCC + accuracy
```

### V.3.3 Lý thuyết và thất bại

- **[MATH]** Khi $\sigma_t\ll m_t$ với mọi $t$, $\omega_r$ suy biến thành trọng số đuôi Gauss $\propto\phi(m/\sigma)$ của các vị trí *biên nhỏ nhất*. Đây là "tập trung vào vị trí nguy hiểm".
- Khi $\sigma\gtrsim m$, trọng số trải đều và tiến về dạng Fisher. MA-Tier vì vậy **nội suy** giữa hai chế độ.
- **Thất bại:**
  - Dồn trọng số vào rất ít token: bài học của QWER (bản đầu dồn vào 3% token và thất bại khi kiểm tra holdout). Cần chặn: trộn $\omega = (1-\lambda)f + \lambda\omega^{\text{MA}}$ với $\lambda$ chọn trên validation, và yêu cầu tối thiểu 256 vị trí hiệu dụng.
  - Jacobian theo biên tốn bộ nhớ: chọn vị trí theo top-K.
- **Phần cứng:** giống tier (chỉ thay trọng số).

## V.4 Lượng tử K nhận biết đuôi và luật độ dài attention

### V.4.1 Thước đo

Cho query $q$ (lấy từ calibration) và sai số key $e_j$, score error là $\varepsilon_j = q^\top e_j/\sqrt d$. Ba thước đo:

- $\mathrm{Tail}_{99.9}(\varepsilon)$;
- $\mathbb E[\max_{j\le N}\varepsilon_j]$ theo $N$;
- $\mathrm{TV}(P, P')$ của attention.

### V.4.2 Ba bộ lượng tử K được so

| Bộ lượng tử | Mô tả | ΔNLL K2 | ΔNLL K3 | TV attention K2 / K3 (bin ≥ 1024) |
|---|---|---|---|---|
| per-token | Lượng tử theo token | +8,39 (sụp) | +7,72 (sụp) | 0,561 / 0,486 |
| per-channel (KIVI) | Lượng tử theo kênh, không thiên lệch | +0,459 | +0,052 | 0,190 / 0,088 |
| chanclip | Per-channel co phạm vi 0,9 (thiên lệch) | +0,401 | **+0,075 (xấu hơn)** | 0,183 / 0,109 |
| chanqm | Per-channel + error feedback dọc kênh theo metric $H_q = \mathbb E[qq^\top]$ (ước lượng trên chuỗi calibration riêng) | **+0,292** | **+0,036** | 0,159 / 0,069 |

Bảng trên là kết quả D-KTAIL [PRE]: Qwen3-0.6B-Base, 3 × 2048 token WikiText-2 test, mọi key bị lượng tử, V giữ FP16, 1 seed.

Hai điều rút ra:

1. Per-token K sụp ở cả K2 lẫn K3. Nguyên nhân là kênh outlier của key Qwen3, khớp với [VSF] V10.
2. **Sự đảo chiều của chanclip giữa K2 và K3 là chứng cứ cho bias–variance.**
   - Ở K3, chanclip có sd và p99.9 của score error *thấp hơn* per-channel (0,368 so với 0,394; 1,35 so với 1,42).
   - Nhưng TV attention cao hơn và ΔNLL xấu hơn.
   - Vậy các thước đo moment của score error (kể cả đuôi) **bỏ qua thành phần thiên lệch tương quan**. TV/KL của attention mới là thước đo bền (C-01 đã được chỉnh theo kết quả này).

chanqm rất gần SQuat (2503.24358), nên chỉ dùng làm baseline. Đóng góp của hướng này là **thước đo đúng cho KV (TV/KL attention, đuôi chỉ cho quantizer không thiên lệch) và luật độ dài**, không phải bộ lượng tử.

### V.4.3 Luật độ dài và giao thức kiểm

**[MATH] Mệnh đề V.6.** Giả sử các score nhiễu $\varepsilon_j$ độc lập, cùng phân phối, với đuôi trên $\bar F(x)$. Biên truy xuất là $\Delta_s$. Khi đó xác suất truy xuất đúng xấp xỉ $(1-\bar F(\Delta_s))^N$:

- Đuôi Gauss: $\ln N^*\approx \Delta_s^2/(2\sigma_s^2)$.
- Đuôi Pareto $\bar F(x)\sim (x/x_0)^{-\alpha}$: $N^*\approx(\Delta_s/x_0)^{\alpha}$.

**Dự đoán:**

- Với quantizer gần Gauss, mỗi bit nhân $\ln N^*$ lên khoảng 4.
- Với quantizer đuôi nặng (error feedback ngây thơ), $N^*$ chỉ tăng đa thức.

**Giao thức:** NIAH tổng hợp với $N$ distractor *gần giống* (cùng khuôn câu, khác giá trị), quét $N\in\{2^4,\dots,2^{14}\}$ và K-bit ∈ {2, 3, 4, 8}. Đo $N^*$ tại độ chính xác 50%, rồi hồi quy $\ln N^*$ theo $b$ và theo $4^b$.

### V.4.4 Thất bại và phần cứng

- **Thất bại:**
  - RoPE làm score error phụ thuộc khoảng cách. Phải tách theo khoảng cách.
  - Distractor không độc lập.
  - Sink và attention mass của sink che hiệu ứng.
- **Phần cứng:** lịch bit theo độ dài (C-06) cần kernel attention hỗ trợ nhiều định dạng K theo block (như KIVI có nhóm theo block).

## V.5 Test-time scaling với dither làm tròn

### V.5.1 Mô hình

Với câu hỏi $i$, xác suất đúng mỗi mẫu của mô hình FP là $p_i$. Mô hình lượng tử tất định Q có $p_i + \beta_i$, với $\beta_i$ cố định qua mọi mẫu.

**[MATH] Mệnh đề V.7 (trần đa số).** Khi $N\to\infty$:
$$\mathrm{acc}_{\text{maj}}(Q)\to\frac1n\sum_i\mathbb 1[p_i+\beta_i > \tfrac12]$$
(với đáp án nhị phân; trường hợp nhiều đáp án dùng tổng quát hoá theo plurality).

Trộn K bản dither với $\beta_i^{(k)}$ độc lập, trung bình $\bar\beta_i$, phương sai $\tau_i^2$:
$$\mathrm{acc}_{\text{maj}}\to \frac1n\sum_i\mathbb 1\big[p_i+\tfrac1K\sum_k\beta_i^{(k)} > \tfrac12\big].$$

Nếu làm tròn ngẫu nhiên không thiên lệch theo trọng số và tác động gần tuyến tính, thì $\mathbb E\beta_i^{(k)}\approx$ phần bias bậc hai (nhỏ hơn bias của RTN).

- **Lợi:** khi $|\bar\beta_i|$ nhỏ hơn $|\beta_i^{\text{RTN}}|$.
- **Hại:** phương sai của làm tròn ngẫu nhiên gấp khoảng 2× RTN, nên $p_i$ mỗi mẫu giảm.

**[HYP]** Ở N lớn, lợi thắng hại.

### V.5.2 Giao thức

1. Dùng một mô hình nhỏ (Qwen3-1.7B, W3) và K ∈ {1, 2, 4, 8} bản với seed làm tròn khác nhau.
   - Bộ nhớ: K bản × 1,7B × 3 bit, khoảng 0,7 GB mỗi bản, chạy được trên L4.
   - Lựa chọn khác: đổi bản theo lô.
2. Dùng GSM8K và MATH-500, N ∈ {1, …, 64}, nhiệt độ 0,6.
3. Control:
   - RTN tất định;
   - GPTQ tất định (một bản, lấy mẫu với cùng nhiệt độ);
   - GPTQ với K seed **calibration** khác nhau. Đây là một nguồn đa dạng "miễn phí" khác, và có thể là phương án thực dụng hơn.

### V.5.3 Thất bại và phần cứng

- **Thất bại:** bias của GPTQ không phải là "làm tròn" mà là hệ quả của bù sai số, nên dither ít tác dụng. Khi đó control "K seed calibration" trả lời câu hỏi.
- **Phần cứng:** bộ nhớ ×K. Phương án có giá trị thực tiễn hơn là "requantize on-the-fly" từ một bản 4 bit sang K bản 3 bit dither. Phương án này cần kernel và để ở mức SPEC.

## V.6 Tier định dạng gốc và kernel cho batch

### V.6.1 Phát biểu

Trên SM120, các định dạng có MMA block-scaled gốc là NVFP4 (block 16, scale UE4M3), MXFP4/6/8 (block 32, scale E8M0) (theo agent, [S]).

Tier "định dạng gốc" gán mỗi **K-slice** (nhóm cột liên tiếp có độ dài là bội của 64 sau hoán vị) một định dạng. GEMM được tách thành tổng các GEMM con:
$$Y = \sum_{k} X_{:,\mathcal S_k}\,W_{\mathcal S_k,:}^{\top},$$
mỗi GEMM con chạy một MMA gốc. Hoán vị cột của $X$ được hấp thụ vào lớp trước khi có thể; với residual stream thì không hấp thụ được, nên phải gather.

### V.6.2 Phân bổ

Trục phải là **cột** (kênh input) để mỗi slice đồng nhất định dạng. Đây là chỗ D-KFAC trở nên quan trọng: với o/down, trục cột *là* trục có phương sai; với q, trục cột có phương sai nhỏ.

Đề xuất: tier định dạng theo cột cho o/down/gate/up, và tier hàng INT cho q/k/v.

### V.6.3 Kernel cho M ≥ 8 (F-01)

```text
TierGEMM(X[M,K], packed W tiers {(S_k, fmt_k)}, M ≥ 8)
  for each output tile (BM × BN):
    acc = 0
    for each tier slice k:              # slices sorted by format; each slice contiguous after permutation
      for kk in slice k step BK:
        load X tile (BM × BK) ; load W tile in fmt_k ; dequant-in-register (INT) or native MMA (FP4/6/8)
        acc += mma(X_tile, W_tile)
    store acc (BF16)
```

Hướng đi là chọn cấu hình theo từng lớp (đã có, N10) và mở rộng autotune.

### V.6.4 Thất bại

- Gather cột ở residual phá băng thông.
- MMA FP4 cần activation FP4 (W4A4). Với W-only FP4, lợi chỉ là băng thông, giống INT4.
- Kernel CUTLASS SM120 còn non (PR không merge; issue grouped NVFP4 sai trên SM120 [S]).

**Quyết định:** E16 chỉ làm sau khi E05 xác nhận trục cột quan trọng ở 8B.

## V.7 RL-delta survival (thu hẹp, ưu tiên thấp)

**Đo lường.** Với cặp (base, RL):

- $\delta = W_{rl}-W_{base}$;
- $\mathrm{SNR}_{ij} = |\delta_{ij}|/\Delta_{ij}$, với $\Delta$ là bước lượng tử của $W_{rl}$ ở $b$ bit;
- tỉ lệ sống sót $\rho_{\text{surv}} = \langle Q(W_{rl})-Q(W_{base}),\,\delta\rangle/\|\delta\|^2$;
- thước đo hành vi: KL$(Q(W_{rl})\|W_{base})$ so với KL$(Q(W_{rl})\|W_{rl})$ trên prompt lập luận, và độ chính xác.

**[MATH].** Với RTN và $|\delta|\ll\Delta$: $\mathbb E[Q(w+\delta)-Q(w)] = \delta$ khi $w$ phân bố đều trong ô lượng tử (dither ngầm). Tuy nhiên phương sai là $\Theta(|\delta|\Delta)$, nên SNR chức năng của delta trên một hàng là $\approx\sqrt{n\,|\delta|/\Delta}$.

**Dự đoán:** delta RL nhỏ hơn delta SFT thì có SNR chức năng thấp hơn, và sống sót kém hơn ở 3 bit.

Hướng này chỉ là một mục phụ (E21). Cơ chế đã bị DAQ và 2611.32064 phủ.
