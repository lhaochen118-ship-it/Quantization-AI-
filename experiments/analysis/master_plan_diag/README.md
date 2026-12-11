# Chẩn đoán CPU cho Master Plan V10 (Qwen3-0.6B-Base, WikiText-2, 3 × 2048 token)

Script và số liệu thô của các chẩn đoán [PRE] mà `docs/master_plan_v10/` trích dẫn (Phụ lục E). Chạy CPU, 4 luồng.

| Script | Chẩn đoán | Kết quả thô |
|---|---|---|
| `kfac_sep.py` | D-KFAC: độ nhạy theo phần tử có tách được thành hàng × cột (Kronecker) không | `kfac_sep_Qwen3-0.6B-Base.json`, `kfac_q06b.log`: R²_add khoảng 0,89–0,91, R²_kfac 0,84–0,87 ở attention lớp 0; damage ratio (tách/chính xác) khoảng 1,03 (q/k). v_proj lệch lớn (V15-N2) |
| `kfac_tok.py` | D-KTOK: tỉ trọng gradient ở token 0 (sink) | in log; nhân rộng ở E04 (V15) |
| `ktail.py` | D-KTAIL: ΔNLL theo vị trí và đuôi attention khi lượng tử K | `ktail_Qwen3-0.6B-Base.json`, `ktail_q06b.log` |
| `vns.py` | D-VNS: TV-NS (noise shaping cho V cache, feedback α) trên LLM thật | `vns_B32.json`, `vns_B32.log`: **âm**, xem MP-N1 |
| `test_gsm_local.py` | kiểm thử cục bộ đường GSM8K của qlab với tokenizer Qwen3-0.6B | — |
