# V17.5 — CKVC independent branch

Read the PDF first. Base: Quantization-AI commit `81a9ff2838ba9c6b7966a0cd7aaabce56f800cf7`. Keep V17 separate. Reproduce CPU: `OPENBLAS_NUM_THREADS=1 python diagnostic.py`. Compare CSV (exact hash on same runtime, numeric tolerance across BLAS versions).

E00 first. Generate concrete job manifest from job_packages.csv only after smoke and baseline admission. E01/E02/E03 can run after G0. E04/E05 only after E02 evidence. 48 jobs and 189 GPU-h are ceilings. Wave 2: 72 jobs and 476 GPU-h conditional, E06–08 after G0–G2; E09–12 after G3/G4 and supporting results. Do not tune on final. Use closest fixed-grid Attention Matching/KV-Surgeon adaptation with matched probes and cost; confirm novelty before claims. Record all failures and deviations. Never use real future queries for encoding. No GPU runs have been performed in this package.
