# Hồ sơ chuyển giao V7 — sau Bước 4
05/12/2026. Bối cảnh/tài nguyên gốc giữ nguyên, đọc archive/V6.1/HO_SO_CHUYEN_GIAO.md để biết chi tiết 20 gap và 30 hypotheses. 30 account RTX PRO 96GB ×30h/week = 900h/week lý thuyết, 2700h/3 tuần, reserve 540h. Chưa xác minh quyền/sku/quota. Target NeurIPS-style manuscript, không bảo đảm acceptance.

## Findings literature mới
MixQuant v2 01/12/2026 dùng mean-field, plan-aware calibration buckets, low-bit regularization. CoopQ v2 (formerly IMPQ, arXiv 2509.15455) estimates inter-layer Shapley interactions, so no generic nonlocal graph novelty. N303 global granularity stronger than local in specific RTN setup; BALANCER already uses rank/bit gain curves. OnPTQ short greedy limitation and fixed-state controls; CSR semantic reward and FragCal-DC task-targeted calibration restrict claim. See Step04 audit for precise locations and gaps. No independent empirical findings.

## Portfolio
M04-03 SEA-PTQ (89): signed terminal utility rather than fidelity; legal frozen PTQ candidate ranking with action equivalence and branch cost controls. M04-02 PGRE (88): crossover global vs local at actual integer bytes; always-global if no signal. M04-01 CNRG (82): conditional nonlocal nonlinear residual vs SPQE/CASA at equal queries. Deferred M04-04 occupancy replay, M04-05 stopping value, M04-06 read-conditioned rare writes, M04-07 format sign prediction. All conditional, not claims.

## Next step and caveats
Step5 NOT_STARTED, explicit user authorization required. 360h screening cap, 180h shared baseline, 120 discovery, 60 prototype, 180 reserve week1. Cheap→pilot→scale only with gates. Read pilot_design.md for full data/metric/cost/kill. Code commits/license and compute unverified; P043 HTML failed; full-text audit incomplete. No main/backup. 1–4 CONDITIONAL and completed_steps empty (no PASS). Original files preserved; prior 61 index-only papers unresolved. Never report planned experiments as performed.
