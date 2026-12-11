# V17.5 — RESEARCH_FINDINGS (append-only)

## §0 Kế thừa (synthetic, handoff; tái lập 11/12, sai khác ≤ 1.1e-16)
- K2V2 same-distribution: CKVC 0.592× RTN, V-only 0.816×, shuffled 0.861×; shift 1.274×, sharp 2.888× ⇒ cơ chế tồn tại nhưng không chuyển giao khi query dịch/sắc. Chỉ synthetic.

## §1 Toán học mới
- MI-175-1: R = (A_T − B_T)(V_T − 1ȳ_rest(q)) ⇒ vật cản chuyển giao do ȳ_rest phụ thuộc query (H175-5).
- MI-175-2: bài toán mã V tách theo kênh value.

## §2 Prior art (G1/G4, xem NOVELTY_ANALYSIS)
- Lõi CKVC (mã V hợp lệ, cùng bytes, proxy causal) chưa thấy công bố; **objective trùng Attention Matching §3.2** (LS value refit). SQuat là gần nhất về "legal-grid + causal-proxy" nhưng phía Key. ⇒ Claim phải là: hiện thực rời rạc zero-rate + đo trần/chuyển giao + guard + bản đồ thất bại.

## §3 LLM (chờ E00/E01–E03)
