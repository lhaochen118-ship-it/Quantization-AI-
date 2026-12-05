# Hướng C (dự phòng) — Generator one-step lượng tử hoá tĩnh cho NPU

**Kích hoạt khi:** hướng A hoặc B bị Kill/scoop, **hoặc** có hợp tác với Qualcomm AI Research Vietnam (nhóm SwiftBrush/SwiftEdit).

## 1. Bài toán
Generator one-step (SwiftBrush, SD-Turbo, DMD2, SwiftEdit) loại bỏ trục timestep, nên phân phối activation **không đổi theo bước**.
Đây là điều kiện lý tưởng cho **scale per-tensor tĩnh** mà Hexagon yêu cầu (AIMET: activation per-tensor; Hub: w4a8, w8a16).
Hiện tại các model này chỉ được lượng tử hoá lúc triển khai (TinyEdit chạy W8A16), chưa được nghiên cứu.

## 2. Liên quan và giới hạn
| Công trình | Làm gì | Còn thiếu |
|---|---|---|
| MixDQ (ECCV'24) | PTQ W4A8 cho SDXL-turbo 1-step (FID +0.5) | PTQ, không distillation; GPU |
| QuantFace, QArtSR, LSGQuant, PassionSR | PTQ/QAT cho SR/face restoration one-step | Không phải text-to-image; không có ràng buộc NPU |
| HQ-DM, QVGen | QAT cho diffusion đa bước | Không tận dụng one-step |
| SVDQuant, HadaNorm, STaMP | W4A4 cho DiT | Scale động / per-token; nhánh low-rank làm chậm ở batch nhỏ |

## 3. Ý tưởng và giả thuyết
- **Quantization-aware score distillation:** khi distill one-step bằng VSD/DMD, student được huấn luyện **ở dạng lượng tử hoá** (W4A8 per-tensor tĩnh, hoặc tầng INT2/INT4/INT8 của hướng A).
  Teacher (đa bước, FP) và critic không bị lượng tử hoá. Giả thuyết **H-C1**: chất lượng ở W4A8 tĩnh trong khoảng ±1 FID so với student FP, tốt hơn PTQ của student FP (MixDQ) ≥ 3 FID.
- **H-C2:** loss distribution matching (không phải MSE theo từng pixel/feature) chịu được nhiễu lượng tử hoá tốt hơn, vì nó chỉ yêu cầu khớp phân phối, không yêu cầu khớp từng mẫu.
- **H-C3:** INT2 cho phần lớn trọng số UNet/DiT là khả thi khi kết hợp tiering (liên kết với hướng A).

## 4. Thí nghiệm
| Thí nghiệm | Thiết lập | Chi phí |
|---|---|---|
| E-C0 Pilot: SD-Turbo / SwiftBrush-v2 1-step, PTQ W4A8 tĩnh (AIMET) so với MixDQ | COCO-5k FID, CLIP score, GenEval | 30 GPU-h |
| E-C1 QA-VSD/DMD: student lượng tử hoá ngay trong vòng distillation | SD1.5/SD2.1 backbone (như SwiftBrush), sau đó SANA/PixArt | 400–800 GPU-h |
| E-C2 Đo trên Hexagon (AI Hub): latency, năng lượng mỗi ảnh | 8 Elite (Gen 5 nếu có) | thiết bị |
| E-C3 Mở rộng: SwiftEdit (chỉnh sửa ảnh), video one-step | | 300 GPU-h |

## 5. Tiêu chí Go/Kill
Go nếu E-C0 cho thấy PTQ tĩnh mất ≥ 3 FID (còn chỗ để cải thiện) **và** E-C1 phiên bản thô thu hẹp ≥ 50% khoảng cách đó.
Kill nếu PTQ tĩnh đã gần như không mất mát (bài toán dễ, không đủ cho NeurIPS); khi đó chuyển sang biến thể khó hơn (W4A4 hoặc tầng INT2).
