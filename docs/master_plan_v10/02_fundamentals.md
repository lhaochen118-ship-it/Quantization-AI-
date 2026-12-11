# Phần II. Hiểu biết nền tảng (first principles)

Phần này trả lời bốn câu hỏi gốc của §3: lượng tử hoá làm mất gì, vì sao một số thành phần nhạy, sai số lan truyền thế nào, và vì sao cùng một mức sai số lại gây thiệt hại khác nhau. Mỗi kết luận đều có nhãn.

## II.1 Lượng tử hoá làm mất gì

Một ma trận tuyến tính $W\in\mathbb{R}^{m\times n}$, với $y = Wx$, được thay bằng $\hat W = W + \Delta$ thuộc một tập rời rạc có $R$ bit mỗi trọng số.

Ba câu hỏi khác nhau, và nhiều bài trong tài liệu (kể cả kế hoạch cũ) đã trộn chúng:

1. **Méo tín hiệu (signal distortion).** $\|\Delta X\|_F^2 = \operatorname{tr}(\Delta A \Delta^\top)$, với $A = XX^\top$. Đây là mục tiêu của GPTQ và AWQ.
2. **Méo mục tiêu (loss distortion).** $\Delta L = L(W+\Delta) - L(W)$, đo bằng ΔNLL hoặc PPL.
3. **Méo hành vi (behavioural distortion).** Xác suất chuỗi sinh ra khác đi ở các quyết định quan trọng: fork, dừng, chọn đáp án.

**[MATH] Mệnh đề II.1 (ba bậc của méo).** Giả sử nhiễu $\eta$ trên logit $z$ là nhỏ, đẳng hướng, với độ lớn $\sigma$. Khi đó:

- $\mathrm{KL}(p\,\|\,p') = \tfrac12\eta^\top(\operatorname{diag}p - pp^\top)\eta + O(\sigma^3)$, tức là **bậc hai** theo $\sigma$.
- $\mathrm{TV}(p,p') = \tfrac12\sum_i p_i\,|\eta_i - p^\top\eta| + O(\sigma^2)$, tức là **bậc một** theo $\sigma$.
- Với giải mã tham lam (greedy), xác suất lật argmax là $P_{\text{flip}} = \int p_m(m)\,\Phi\!\left(-\tfrac{m}{\sqrt2\sigma}\right)dm$. Ở đây $p_m$ là mật độ của biên top-1 $m = z_{(1)} - z_{(2)}$. Khi $\sigma\to 0$:
$$P_{\text{flip}} \approx p_m(0)\,\frac{\sigma}{\sqrt\pi},$$
  cũng là **bậc một**. Kết quả có từ $\int_0^\infty\Phi(-m/(\sqrt2\sigma))\,dm = \sigma/\sqrt\pi$.

*Hệ quả.* Mọi proxy bậc hai (GPTQ, HAWQ, HIGGS, Fisher, FORQ) chỉ kiểm soát **méo mục tiêu trung bình**. Méo hành vi là bậc một, và bị chi phối bởi **mật độ biên quanh 0** chứ không bởi độ cong.

Từ đây có hai dự đoán:

- **(i) [HYP]** Hai cấu hình có cùng ΔNLL có thể khác nhau rõ về tỉ lệ lật quyết định.
- **(ii) [HYP]** Proxy bậc hai giải thích được thứ hạng ΔNLL. Điều này khớp với T1 (ρ = 0,905). Nhưng nó giải thích kém thứ hạng độ chính xác sinh dài (TQ-X6: PPL ≠ lập luận).

## II.2 Vì sao có thành phần nhạy hơn: độ cong theo Kronecker

**[MATH] Mệnh đề II.2 (khai triển cục bộ, K-FAC).** Với một lớp tuyến tính, gọi $g_t = \partial\ell_t/\partial y_t$. Ma trận Gauss–Newton/Fisher thực nghiệm của $\operatorname{vec}(W)$ là $F = \sum_t (x_tx_t^\top)\otimes(g_tg_t^\top)$.

Nếu $x_t$ và $g_t$ độc lập thống kê theo token (giả định K-FAC), thì $F\approx A\otimes G$, với $A=\sum_t x_tx_t^\top$ và $G = \frac1T\sum_t g_tg_t^\top$. Khi đó
$$\mathbb{E}[\Delta L] \approx \tfrac12\operatorname{vec}(\Delta)^\top F\operatorname{vec}(\Delta) = \tfrac12\operatorname{tr}(G\,\Delta A\Delta^\top).$$

Thêm giả định $G$ chéo, $G = \operatorname{diag}(f_1,\dots,f_m)$:
$$\mathbb{E}[\Delta L]\approx\tfrac12\sum_r f_r\,\delta_r^\top A\,\delta_r = \tfrac12\sum_r f_r\,E_r(b_r).$$

Ở đây $E_r(b)$ chính là sai số đầu ra theo hàng mà GPTQ tối thiểu hoá ở $b$ bit. **Đây đúng là mục tiêu của tier_row_fisher.** Tier vì vậy là một lời giải tối ưu (T2: cách cận đối ngẫu ≤ 1,9e-6) cho xấp xỉ "K-FAC + G chéo". Đó là một khẳng định lý thuyết sạch mà bài viết nên nêu rõ.

**Hai điểm yếu đã đo được của các giả định:**

- **(a) $G$ không chéo.** T1 cross-row = 0,32 > 0,2 [DIS cho phần độ lớn]. Các hàng tương tác qua $G_{rs}$. Hệ quả: ta có thể quay đầu ra về cơ sở riêng của $G$ khi phép quay hấp thụ được (§V.1.6, ý tưởng A-08).
- **(b) $x_t$ và $g_t$ không độc lập theo token.** D-KFAC/D-KTOK [PRE]:
  - Với k_proj và v_proj, khoảng 89–90% năng lượng $\sum_r g_{tr}^2$ nằm ở token đầu tiên (attention sink). Token này lại có năng lượng input thấp hơn trung bình khoảng 3,9×.
  - Hệ quả là "tích các biên" $f_r a_c/T$ ước lượng thiệt hại sai 3,9–7,0×.
  - Ở các module khác, sai lệch ≤ 7%.

**[PRE] Quan sát II.3 (tách được nhưng không phải K-FAC thô).**

- $\log s_{rc} = \alpha_r + \beta_c + \epsilon_{rc}$ với R² trung vị 0,965 (min 0,84). Nghĩa là độ nhạy theo phần tử **có hạng 1 trong log**, nhưng hệ số phải được *ước lượng* chứ không lấy từ tích các biên.
- Phương sai thành phần cho thấy **trục quan trọng thay đổi theo module**:

| Module | Var log theo hàng | Var log theo cột | Trục chi phối |
|---|---|---|---|
| q_proj | 2,13 | 0,74 | hàng |
| k_proj | 0,78 | 0,83 | cân bằng (bị sink chi phối) |
| v_proj | 0,64 | 0,84 | cân bằng (bị sink chi phối) |
| o_proj | **0,05** | 1,07 | **cột** |
| gate_proj | 0,99 | 1,10 | cân bằng |
| up_proj | 0,97 | 1,11 | cân bằng |
| down_proj | **0,05** | 0,95 | **cột** |

*Diễn giải* [HYP]: đầu ra của o_proj và down_proj đổ vào residual stream. Gradient tại residual stream gần như đẳng hướng theo chiều (sau RMSNorm của lớp kế), nên $f_r$ gần như phẳng. Vì vậy phân bổ chỉ theo hàng không có gì để khai thác trên hai module này. Thông tin nằm ở trục cột: kênh input có năng lượng lớn, tức massive activations sau SwiGLU hoặc attention.

Đây là giải thích cơ chế khả dĩ cho việc 2-D (tier × SliM) vượt cả tier đơn lẫn SliM ([VSF] V14 H-2D). **Dự đoán kiểm được:** phần lợi của 2-D so với tier đơn tập trung ở o_proj và down_proj (E05).

## II.3 Vì sao cùng mức sai số lại gây thiệt hại khác nhau

Có năm cơ chế, mỗi cơ chế có một phép đo tương ứng:

| Cơ chế | Hình thức | Nhãn | Phép đo |
|---|---|---|---|
| 1. Bất đẳng hướng của metric | $\operatorname{tr}(G\Delta A\Delta^\top)$: cùng $\|\Delta\|_F$ nhưng hướng khác cho thiệt hại khác (phổ của $A$ và $G$ trải nhiều bậc độ lớn, sd log f = 2,3–4,4) | [MATH] + [VSF] T4 | T1/T3 |
| 2. Hướng của sai số so với tín hiệu | GPTQ là Babai nearest plane (2507.18553 [V]): sai số được "đẩy" về các cột cuối thứ tự. Act-order đổi hướng này, nên ở SmolLM2 cho kết quả ngược | [LIT] + [VSF] (SMOL_DIAGNOSIS) | So sánh act và noact theo từng lớp |
| 3. Lan truyền theo độ sâu | §II.4: gần cộng tính, có tương tác cặp | [PRE] CNRG | R² cộng tính |
| 4. Phi tuyến | softmax (exp), cổng SwiGLU (dấu), router MoE (top-k): biến sai số nhỏ thành thay đổi rời rạc | [LIT] (2604.19884 gate flips, 2605.26266 Jensen bias, VSRAQ/EAQuant route flips) | Tỉ lệ lật nội bộ |
| 5. Biên quyết định | §II.5: bậc một, ngưỡng, tích luỹ theo độ dài | [MATH] + [HYP] | Fork, flip, độ dài |

## II.4 Lan truyền sai số theo độ sâu

Residual stream: $h_{\ell+1} = h_\ell + F_\ell(h_\ell)$. Nhiễu $\epsilon_\ell$ đưa vào tại lớp $\ell$ truyền đến đầu ra qua $J_{\ell\to L} = \prod_{k>\ell}(I + \partial F_k)$. Tuyến tính hoá:
$$\delta z \approx \sum_\ell W_U J_{\ell\to L}\,\epsilon_\ell + \tfrac12\sum_{\ell,k}\mathcal{T}_{\ell k}(\epsilon_\ell,\epsilon_k).$$

**[MATH]** Thành phần bậc một cộng tính theo lớp. Thành phần bậc hai tạo tương tác cặp. Điều này khớp với CNRG [PRE]: R² cộng tính 0,87–0,89, lên 0,99 khi thêm cặp.

**[HYP]** Block cuối có ảnh hưởng gấp 4× vì $J_{L-1\to L}\approx I$ (không có lớp sau để suy giảm nhiễu). Các lớp trước được RMSNorm của các lớp sau "nén" một phần nhiễu vuông góc với $h$.

Hệ quả cho phân bổ: output-Fisher $f_r$ đã gộp sẵn $J$, vì nó lấy gradient của loss cuối theo đầu ra lớp. Đó là lý do tier dùng output-Fisher thắng tier dùng MSE ([VSF] N4: `tier_row_mse` sụp).

## II.5 Lý thuyết biên quyết định (decision-margin): chế độ thứ hai

### II.5.1 Mô hình hai tham số

Để dung hoà phát hiện "margin shrinkage" của 2608.06564 [V] ($m' \approx c\,m + b$, với $c$ giảm từ 0,86 xuống 0,33 rồi 0,00 khi đi từ 4 xuống 3 rồi 2 bit, theo snippet) và mô hình nhiễu cộng, ta viết biên sau lượng tử là
$$m' = c(b)\,m + \beta(b) + \sigma(b)\,\xi,\qquad \xi\sim\mathcal N(0,1).$$

- $c(b)$ là **suy giảm tín hiệu**: tương quan giữa logit gốc và logit lượng tử.
- $\sigma(b)$ là **nhiễu**.
- $c\to 0$ ứng với "computation collapse" của 2604.19884 [V].

Xác suất lật tại một vị trí:
$$P_{\text{flip}}(m) = \Phi\!\left(-\frac{c\,m + \beta}{\sigma}\right).$$

**[MATH] Mệnh đề II.4 (vách đá).** Giả sử $\sigma(b) = \sigma_0 2^{-b}$ (thang đều, sai số lan truyền gần tuyến tính) và $c$ gần 1. Xét một vị trí "cam kết" có biên lớn $m_c$ (token entropy thấp: chữ số, đáp án, token dừng). Khi đó
$$\ln P_{\text{flip}} \approx -\frac{m_c^2\,4^{b}}{2\sigma_0^2}.$$

Mỗi bit bớt đi làm số mũ giảm 4 lần. Xác suất lật ở các vị trí cam kết vì vậy chuyển từ cực nhỏ lên $O(1)$ trong khoảng 1 bit. Đây là một **vách đá**, không phải suy giảm trơn.

Mô hình này giải thích cùng lúc ba hiện tượng:

- (i) 2 bit sụp trong khi 3 bit chỉ suy giảm ([VSF] N2).
- (ii) Lỗi tập trung ở token entropy thấp: ReQAT 2606.15682 [V] cho FP4.
- (iii) Proxy bậc hai đánh giá thấp thiệt hại ở chế độ này: 2611.12634 [V] cho thấy đuôi nặng, và PQI 2503.01901 [V] cho thấy độ nhạy gradient/Hessian ước lượng thấp hàng bậc độ lớn.

### II.5.2 Tích luỹ theo độ dài và luật N*

Một chuỗi lập luận có $N$ vị trí. Vị trí $t$ có xác suất lật $\pi_t(b)$ và xác suất một lần lật là có hại $h_t$. Khi đó xác suất thành công
$$P_{\text{succ}}(N,b) \approx \prod_t (1 - h_t\pi_t) \approx \exp\!\Big(-\sum_t h_t\pi_t\Big) = \exp(-N\bar\rho(b)),$$
và độ dài "an toàn" là $N^*(b) = 1/\bar\rho(b)$.

**[HYP] H-M2.** Ở các bit nằm trong chế độ biên, $\ln N^*(b)$ tăng xấp xỉ tuyến tính theo $4^b$, không theo $b$.

Điều này phân biệt được với một mô hình suy giảm trơn bất kỳ.

### II.5.3 Cùng cơ chế đó bên trong attention: luật độ dài cho K

Một truy vấn $q$ cần lấy key đúng $k^\star$ giữa $N$ key cạnh tranh. Biên của score là $\Delta_s = q^\top k^\star - \max_j q^\top k_j$, chia cho $\sqrt d$.

Lượng tử K thêm vào mỗi score một nhiễu $e_j = q^\top\delta k_j/\sqrt d$ với độ lệch chuẩn $\sigma_s(b)$. Với nhiễu gần Gauss và các key độc lập:
$$\max_j e_j\approx\sigma_s\sqrt{2\ln N}.$$

Việc truy xuất hỏng khi $\Delta_s < \sigma_s(b)\sqrt{2\ln N}$, cho ra
$$N^*_{\text{attn}}(b) = \exp\!\left(\frac{\Delta_s^2}{2\sigma_s(b)^2}\right),\qquad \ln N^* \propto 4^{b}.$$

**[MATH]** dưới giả định Gauss; **[HYP]** về mặt thực nghiệm.

Liên hệ với tài liệu:

- 2609.22101 [V] đã có luật $\sqrt{\log N}$ cho distractor, **nhưng không có lượng tử**.
- Một poster workshop NeurIPS 2026 [S] ghi nhận lượng tử "kéo vách đá độ dài vào trong" mà không có lý thuyết. Poster cũng nói int8 ≈ int4, điều mà luật này dự đoán là *không* đúng nếu nguyên nhân là nhiễu K. Đó là một điểm phân xử thực nghiệm tốt.

**Cùng khung giải thích thất bại của sigma-delta K** ([DIS] → cơ chế đã xác minh).

- Error feedback biến nhiễu score từ gần Gauss thành **đuôi nặng**: đuôi dương tăng 4–13×, trong khi độ lệch chuẩn chỉ tăng 1,5–3×.
- Với đuôi kiểu Pareto chỉ số $\alpha$, $\max_j e_j \sim N^{1/\alpha}$ thay vì $\sqrt{\ln N}$.
- Vì vậy độ dài an toàn sụp từ mũ xuống đa thức: chỉ vài key chiếm toàn bộ khối lượng softmax.

**[MATH]** dưới giả định đuôi. **Với quantizer không thiên lệch, thước đo đúng cho K là đuôi của sai số score, không phải MSE.**

Với quantizer thiên lệch, D-KTAIL [PRE] cho thấy ngay cả đuôi cũng không đủ. Clip 0,9 ở K3 có đuôi thấp hơn nhưng TV attention cao hơn và ΔNLL xấu hơn, vì sai số thiên lệch tương quan giữa các key. Thước đo bền là TV/KL của attention.

### II.5.4 Các biên nội bộ

| Biên | Nơi xuất hiện | Lật nghĩa là | Tài liệu |
|---|---|---|---|
| Logit top-1 | Đầu ra | Fork của chuỗi sinh | 2608.06564, 2407.09141, 2311.01544, 2609.26621 [V] |
| Score attention (argmax-like heads) | Head truy xuất hoặc induction | Truy xuất sai key | Chưa có bài tách riêng cho lượng tử trọng số (theo agent tìm kiếm) |
| Cổng SwiGLU | Dấu của gate | Neuron bật/tắt sai | 2604.19884 [V] (lật dấu > 30% ở 2 bit, theo snippet) |
| Router MoE | Top-k | Expert sai | VSRAQ 2606.05688, EAQuant 2506.13329, 2608.11212 [V] |
| Token dừng / định dạng | Đầu ra | Cắt cụt hoặc không dừng | [VSF] V10 FORQ: 54% câu trả lời bị cắt khi calibration bằng C4 |

**Khoảng trống** (theo hai agent tìm kiếm): chưa có lý thuyết **đếm chung** các sự kiện vượt biên qua cả bốn cơ chế. Chưa có bài nào cô lập việc lật pattern attention dưới lượng tử trọng số. Chưa có lời giải thích định lượng vách đá như "mật độ biên gần 0 × thang nhiễu".

## II.6 Bất đối xứng K/V

Với một truy vấn, đầu ra attention là $o = \sum_j p_j v_j$. Nhiễu trên V và K cho:
$$\delta o \approx \underbrace{\sum_j p_j\,\delta v_j}_{\text{V: tuyến tính, trung bình hoá}} + \underbrace{\sum_j p_j\,(v_j - o)\,e_j}_{\text{K: qua softmax, nhân với độ trải của } v}.$$

**[MATH]**

- Phương sai của thành phần V là $\sigma_v^2\sum_jp_j^2$. Nó được giảm khi attention trải rộng.
- Thành phần K có bậc một tương tự. Nhưng $p$ là $\exp(\cdot)$, nên ở bậc cao các sai số dương lớn được *khuếch đại theo hàm mũ*. Jensen bias (2605.26266 [V]) là hệ quả bậc hai của cùng hiện tượng.
- Thêm luật cực trị (§II.5.3), điều này giải thích ba phát hiện [VSF] của V10:
  - K nhạy hơn V nhiều.
  - Sai số K tăng theo vị trí: 0,34 → 1,22 nats.
  - K per-channel tốt hơn per-token, vì key có kênh outlier (max/median 26–284) nên lượng tử per-token làm méo các kênh nhỏ.

## II.7 Phần cứng: bit không phải là tốc độ

- **Decode (M = 1) bị giới hạn bởi băng thông:** $t\approx \text{bytes}/BW$. Giảm byte có lợi chỉ khi kernel đạt được băng thông.
  - Đo được [VSF]: RTX chỉ đạt 32–35% đỉnh, L4 54–57%.
  - Tier ngang uniform ở M = 1 sau tối ưu, nhưng ở M ≥ 8 chậm hơn 6–18% ([VSF] trước khi khoá).
- **Prefill và batch lớn bị giới hạn bởi tính toán.** Cần MMA gốc.
  - Theo agent [S + kiến thức nền]: SM120 (RTX PRO 6000) có MMA block-scaled gốc cho NVFP4, MXFP4, MXFP6, MXFP8 (`mma.sync … block_scale`, PTX 8.7+).
  - **Không có MMA INT2 gốc.** Đường W2 nào cũng là giải lượng tử sang FP16/BF16.
- **Hệ quả cho claim** [quy tắc]:
  - Chỉ claim tốc độ bằng kernel và end-to-end đo được, ở nhiều M, trên ít nhất 2 GPU.
  - "Tier định dạng gốc" {0, FP4, FP6, FP8} có tiềm năng tăng tốc thật ở prefill. Tier INT {2,3,4} chỉ có lợi ở decode.

## II.8 Chế độ rate thấp: vì sao waterfilling liên tục sai và vì sao 4 bit không lợi

### Phân bổ tối ưu liên tục

Đặt $E_r(b) = c_r4^{-b}$. Phân bổ liên tục tối ưu (reverse waterfilling) cho lợi so với uniform đúng bằng $\tfrac12\log_2(\mathrm{AM}/\mathrm{GM})$ của $w_r = f_rc_r$ ở rate cao. Có hai cách nó gãy ở rate thấp.

**(a) Kẹp (clipping).** Lời giải rời rạc nằm trong {2,3,4}.

- Khi ngân sách trung bình là 4 bit, *không còn chỗ phía trên* để cấp thêm bit cho các hàng nhạy. Bộ phân bổ chỉ có thể *hạ* các hàng xuống 3 hoặc 2 bit.
- Lợi ích vì vậy bị chặn bởi việc hạ bit các hàng ít nhạy nhất. Ở 4 bit, phần này gần bằng 0 sau khi trừ phụ phí sổ byte (20 bit/hàng).

**[MATH]** Đây là lời giải thích *cấu trúc* cho [VSF] N1. Đề xuất cũ (WV H-A5) quy cho "rate cao" là chưa đúng.

**(b) Hình dạng $E(b)$ ở rate thấp không phải $4^{-b}$.** 2 bit với nhóm lớn rơi vào chế độ sụp (N2). Vì vậy log(AM/GM) không xếp hạng được lợi ích ([DIS] T3 ρ = 0,065), trong khi proxy rời rạc có kẹp thì xếp được (ρ = 0,598).

### [HYP] H-BE: luật hoà vốn bit

Gọi $\mathcal B$ là tập mức bit cho phép. Lợi ích của tier tại ngân sách $\bar b$ xấp xỉ
$$\Delta\mathrm{NLL}_{\text{tier}}(\bar b) \approx -\kappa\, 4^{-\bar b}\,\Gamma(\mathcal B,\bar b,\{w_r\}) + \lambda_{\text{ledger}}.$$

- $\Gamma$ là "khoảng trống phân bổ". Nó gần như bất biến theo $\bar b$ khi $\bar b$ nằm *giữa* tập $\mathcal B$, và về 0 khi $\bar b$ chạm biên của $\mathcal B$.

**Dự đoán kiểm được:**

- (i) Với $\mathcal B$ = {3,4,5,6} ở W4, tỉ số proxy tier/uniform xấp xỉ bằng tỉ số ở W3 với {2,3,4}.
- (ii) ΔNLL tuyệt đối ở W4 xấp xỉ 1/4 lần ΔNLL ở W3 (với 8B: dự kiến khoảng −0,03). Nếu W4 có nhiễu đánh giá nhỏ hơn mức này, cần nhiều cửa sổ hơn.
- (iii) Điểm hoà vốn $\bar b^*$, nơi lợi bằng phụ phí sổ byte, có thể tính trước từ các đường D–R đã lưu. Không cần GPU (E03).

## II.9 Tóm tắt các "định luật" làm việc

| ID | Phát biểu | Nhãn | Kiểm ở |
|---|---|---|---|
| L1 | ΔL ≈ ½ tr(GΔAΔᵀ); tier là tối ưu cho phiên bản G chéo | [MATH]; T1 [PRE] | E04 |
| L2 | Độ nhạy theo phần tử có hạng 1 trong log; trục chi phối phụ thuộc module | [PRE] (D-KFAC) | E04, E05 |
| L3 | Fisher của k/v bị token sink chi phối | [PRE] (D-KTOK) | E06 |
| L4 | Méo hành vi là bậc một, méo mục tiêu là bậc hai | [MATH] | E08 |
| L5 | Vách đá: ln P_flip ∝ −4^b ở các vị trí cam kết | [MATH] + [HYP] | E09 |
| L6 | ln N*(b) ∝ 4^b (chuỗi lập luận và truy xuất attention) | [HYP] | E10, E12 |
| L7 | Error feedback ngây thơ tạo đuôi nặng; với quantizer không thiên lệch đuôi score là thước đo đúng; với quantizer thiên lệch cần TV/KL attention | [VSF] cơ chế + [MATH] + [PRE] | E11 |
| L8 | Hoà vốn của tier là do kẹp tập bit, không phải do "rate cao" | [MATH] + [HYP] | E03 |
