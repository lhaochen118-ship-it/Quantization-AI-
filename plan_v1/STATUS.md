# Plan V1 — status (2026-12-12 15:45 UTC)

| Job | State | Gate | Output |
|---|---|---|---|
| W0-01 repo audit | DONE | GO (304/304 manifest OK). Correction: other branches hold real GPU dev evidence of other lines | `w0/W0-01/` |
| W0-02 prior-art audit | DONE | **FAIL for SDV-KV (~70–75%) and FRHTQ (~80%)** → removed from GPU schedule | `w0/W0-02/` |
| W0-03 math | DONE | identity/bound verified (17/17 checks). SDV gain conditional (smooth attention or correlated V). R_crit not predictive → dropped | `w0/W0-03/` |
| W0-04 runtime admission | RUNNING | RTX probe queued > 35 min, kept queued (D-V1-07); assets staged (Qwen3.5-4B, Qwen3-1.7B, Llama-3.2-3B mirror, data, wheels) | pending |
| W1-01 split lock | DONE | dev/test disjoint, hashed | `w1/W1-01/split_hashes.json` |
| W1-02 packer / ledger / SDV state | DONE | 25 tests green (+6 qlab_v1 smoke tests) | `code/qv1/`, `tests/` |
| W1-03 preregistration | PARTIAL | only the SDV falsifier is preregistered (other directions pruned) | `w1/W1-03/` |
| W2-01 … W4-04 | **PRUNED** (D-V1-03) | — | — |
| SDV falsifier (plan §9 diagnostic) | Qwen3-1.7B, Qwen3.5-4B DONE (both fail); Llama-3.2-3B running | **revival rule FAILS on Qwen3-1.7B → SDV-KV stays killed** (D-V1-06) | `w2/W2-SDVF/` |
| F1 bytes audit (post-plan) | DONE | gate PASS → F2 in plan V2 (D-V1-08) | `../plan_v2/f1/` |

GPU-hours used by plan V1: 0 (probe only, minutes).
