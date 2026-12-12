# Plan V1 execution (Research Execution Plan V1.0, 20 jobs / 120 GPU-h)

Read in order: `STATUS.md` → `DECISION_LOG.md` → `w0/W0-02/kill_keep_defer.md` → `w0/W0-03/theory_note_v1.md`.

| Dir | Content |
|---|---|
| `source/` | the plan as uploaded (PDF, job ledger CSV, README) |
| `w0/`, `w1/` | job outputs (W0-01…W1-03) |
| `code/qv1/` | exact packer (`pack.py`: INT2/3/4/8, MXFP4, NVFP4), byte ledger, SDV-KV state machine |
| `code/qlab_ref/` | `qlab.py` pinned from branch `claude/adoring-knuth-kq9at3` + generated `qlab_v1.py` (Qwen3.5 hybrid patches) |
| `ops/` | Kaggle wrapper `kag.py` (rules: 1.5 s API gate, anonymised accounts, token via env only) and kernel scripts |
| `tests/` | `python3 -m pytest -q tests tests/sdv_state_tests.py` (31 tests, CPU) |

Kaggle ops need `QV1_SECRETS` (account file in the session scratchpad, chmod 600, never committed) and `QV1_WORK`.
