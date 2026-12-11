# V17.5 — NEXT_ACTIONS
1. Khi E00 xong: kiểm G0 (parity, NaN, roundtrip, thời gian/tài liệu) → w1 tự đẩy (deps). Ghi GPU/CPU-h vào ledger.
2. Viết `analyze_v175.py`: bootstrap theo document, ratio vs RTN/V-only/shuffled/kq, near/far/sharp, guard coverage-risk vs random gate, H175-5 tương quan.
3. E04 streaming NLL (`ckvc/e4.py`, agent phụ đang viết) → review, test, đưa vào plan khi E02 có tín hiệu (G1).
4. I03 lattice gap: exact per-column sphere decoding trên tile nhỏ.
5. Probe RTX: nếu chạy được → dời Qwen3-4B/Llama-3.1-8B sang RTX (offline assets).
- [ ] V17.5: chạy onepass_vs_chunked bằng fp64 trên GPU (1 doc, Qwen3-4B) để tách non-determinism kernel khỏi lỗi code; ghi mean |ΔNLL| thay vì chỉ max.
