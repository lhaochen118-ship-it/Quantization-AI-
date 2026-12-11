# V17.6 — CellGuard handoff

1. Verify SHA-256 manifest. Read Research_Master_Plan_V17.6.pdf and PROMPT_AGENT.md.
2. Fetch repository https://github.com/lhaochen118-ship-it/Quantization-AI- and pin authorized base revision. Separate branch; no changes to V17/V17.5.
3. Run `OPENBLAS_NUM_THREADS=1 python diagnostic.py` to reproduce tiny synthetic experiment. It is NOT LLM or GPU evidence.
4. Read closest prior art, especially PiSO and rank-one quantization. Run E00 only, then G0/G1.
5. job_registry.csv is a proposed matrix, not executable Kaggle queue. Implement runner and verify exact model identifiers/revisions, dataset licenses, packing, and quota before submission. 54 jobs wave1, 78 conditional wave2; 255 + 624 cap GPU hours.
6. Record all outcomes, including negatives. Do not run wave2 without gates.
