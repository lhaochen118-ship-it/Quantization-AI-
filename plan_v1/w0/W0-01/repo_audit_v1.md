# W0-01 — Repository provenance & evidence audit (2026-12-12)

**Verdict: GO with one correction.** The source of truth reconciles, but the plan's statement "0 official LLM/GPU pilots, 0 GPU-hours" is true **only for branch `main`**.

## Checks
| Check | Result |
|---|---|
| Handoff V9.0 manifest | **304/304 files sha256 OK**, 0 mismatch, 0 missing |
| `RESEARCH_STATUS.json` (V8.6) | step 5 BLOCKED, steps 6–12 NOT_STARTED, `gpu_hours_used = 0`, `gpu_quota_verified = false`, no main/backup — consistent with README |
| `main` tree | 448 tracked files (239 md, 79 csv, 49 py, 39 json, 14 pdf, 6 zip). Plan V1 counted 447 + its own zip upload → consistent |
| Executable code (`qlab/`) on `main` | **absent** (confirmed). It exists on other branches (`experiments/qlab/`, ~36 files) |
| Other branches | `claude/adoring-knuth-kq9at3` (latest, 2026-12-12 14:02 UTC), `17`, `tier-row-fisher-mixed-precision`, `gpu-tier-quant`: **413 + 126 result directories of real LLM runs on Kaggle RTX/T4/CPU** (V10–V17.6) |

## Correction to the plan's premise
- Real GPU evidence exists in other lines (tier_row_fisher, tier_slim, CKVC, CellGuard). It is **dev evidence of other directions**; nothing in it validates SDV-KV or FRHTQ. Per gate, none of it is promoted to a plan-V1 finding.
- **Directly relevant prior internal result** (`experiments/qlab_docs/KV_SD_MECHANISM.md`): error feedback along tokens on **keys** blows up PPL (attention hijack by the heavy positive tail of score errors). On **values** it was benign but **not better than per-token RTN** at 2 bits (Qwen3-1.7B: 9.57 sd / 9.56 clipped-sd / 9.52 per-token / 9.39 FP). This is a strong prior against SDV-KV's ≥20% gate and is consistent with the W0-03 theory (gain needs high lag-1 autocorrelation of attention weights).
- Operating rules (`quy_tac_van_hanh/`, `experience_faults/`) live only on those branches; plan V1 follows them (see `plan_v1/ops/kag.py`).

## Missing components (to build in Wave 1)
Exact packer + byte ledger, SDV state machine (carry reset, fork COW), model/data manifests, preregistration. Built under `plan_v1/code/` instead of reviving the old `qlab` (different research lines; `qlab/jobs.py` is 92 KB of unrelated methods).
