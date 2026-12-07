# Search and evidence audit

Cutoff: 05/12/2026. Search was iterative and relevance-based, not a PRISMA systematic review. Searches combined exact seed titles, topic phrases, recent date windows, official venues and repositories. Date/version per record can be v1, latest visible revision, or proceedings month; do not interpret these as uniform publication dates.

## Search routes
- Seed verification: arXiv abstract pages for STaMP, LR-QAT, DRQ, OnQ, recurrent states, STEPQuant, LoReS, joint KV/state. ICML 2026 PMLR volume https://proceedings.mlr.press/v306/ for FPTQuant, CAT, TWLA, WUSH, Preserve-Then-Quantize, diffusion papers.
- Backward anchor search: GPTQ, AWQ, SmoothQuant, OmniQuant, QuaRot, SpinQuant, QuIP, KIVI, KVQuant, AdaRound, BRECQ, QDrop, LSQ. Citation-neighbor discovery by title/method search, not an exhaustive citation graph.
- Forward / competitive search: function-space sensitivity mixed precision LLM, cross-layer error interaction, directional error, quantization error propagation, robust reconstruction, attention-aware quantization; reasoning token weighting, self-generated trajectories, calibration decision reliability; recurrent state error correlation, writeback, KV state joint; FP4 code-scale optimization and Blackwell mixed precision. Sources include arXiv, PMLR, ICLR and ACL Anthology.
- Qualcomm / VinAI / residency: official research and program pages, research repo owner pages, ECCV 2024 source and candidate public profiles. Attribution evidence requirements documented in qualcomm_research.md.
- Long-tail screening: https://github.com/Kai-Liu001/Awesome-Model-Quantization and official PMLR index. These serve as discovery only, not citation evidence. Individual primary URLs/metadata unresolved on 61 records. Resolve closest leads P069/P071/P076/P078/P081/P083/P089/P093/P100/P117–P127 before relying on them.
- Repository pages: official owner namespaces and project README/page metadata; no local git clone, no pin, no source audit or execution. License field only populated where explicitly checked in this pass, otherwise unknown.

## Evidence levels
ABSTRACT_OR_EXCERPT: primary abstract/abstract excerpt inspected; some additional paper text snippets inspected but not a complete method/appendix review. METADATA: primary listing/title/metadata checked, claim column may be relevance inference not a verified empirical claim. INDEX_ONLY: title-level discovery only. No full-text-complete status assigned. Source URL and claim-source columns preserve the original retrieval anchor. Missing author/DOI/version/license are deliberately marked unknown. Index records are counted as screened titles, not verified papers. No entire copyrighted source text or model weights bundled.

## Limits and exclusions
No exhaustive citation graph or full database API export: runtime DNS/network requests failed for GitHub/arXiv/OpenAlex API. Web-indexed pages remained accessible. Guessed or mismatched IDs were excluded rather than cited. Search retrieval may miss recent papers or contain stale metadata; verify primary page before manuscript use. No third-party code downloaded or redistributed. No GPU job. No new algorithm, proof, reproducible benchmark or acceptance prediction.
