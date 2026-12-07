# Practical problems — triển khai

## PRA-01 — Calibration budget
Gap: G03-03/04/17.

Count teacher forwards, processed tokens, wall-clock, peak memory; stop when added search exceeds deployment benefit.

## PRA-02 — Actual storage
Gap: G03-04/13/15/16/18.

Include scale, zero point, padding, residuals, rank factors and unquantized tensors; report serialized bytes and runtime peak separately.

## PRA-03 — Agent reliability
Gap: G03-09.

Public/mock tools, validate schema and execution outcome independently; distinguish harmful and helpful flips.

## PRA-04 — Serving cost
Gap: G03-10/19.

Match success and workload; report failure/truncation, TTFT, TPOT, token count and p95 latency. Fake quant does not support speed claims.

## PRA-05 — Native formats
Gap: G03-17/18/20.

Verify actual SKU, driver, backend support, packed export/reload parity; avoid comparing incompatible quantization targets.

## PRA-06 — Offline cost
Gap: G03-07/12.

Count rollout tokens including branches and teacher generation; same cap for OnPTQ-style comparator.

## PRA-07 — Data shift
Gap: G03-05/11.

Calibration/development/test disjoint; select rules only on dev; no target labels from final test.

## PRA-08 — Single GPU
Gap: G03-13/16.

No assumption of distributed TP4 across accounts; confirm access and license; benchmark small model and state storage first.
