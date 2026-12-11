# Research Master Plan — V17.5 + V17.6

Hai nhánh nghiên cứu độc lập; giữ nguyên nội dung từ hai ZIP nguồn.

- `V17.5/README_AGENT.md`: CKVC, KV Cache Quantization; 48 jobs đợt 1, tối đa 72 jobs đợt 2.
- `V17.6/README_AGENT.md`: CellGuard, Weight–Activation Quantization; 54 jobs đợt 1, tối đa 78 jobs đợt 2.

Đọc cả hai README và PDF, rồi thực hiện Master Prompt gộp do chủ dự án cung cấp. Đợt 2 của từng nhánh chỉ mở khi đạt research gates tương ứng.

Kiểm tra trùng lặp bằng SHA-256 và đối chiếu byte: không có file nguồn trùng nội dung. Các file trùng tên như `diagnostic.py`, `synthetic_results.csv` và `idea_registry.csv` khác nội dung, nên giữ trong thư mục riêng. Manifest của từng nhánh được bảo toàn. Manifest ở thư mục gốc kiểm tra toàn bộ file trong gói, ngoại trừ chính nó.
