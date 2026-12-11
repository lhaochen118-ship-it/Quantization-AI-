import sys, os, re
sys.path.insert(0, os.path.dirname(__file__))
import exps_a, exps_b
from exps_a import EXPS
D = os.path.dirname(__file__)
F = [("id", "1. ID"), ("q", "2. Câu hỏi nghiên cứu"), ("hyp", "3. Giả thuyết"), ("motiv", "4. Động lực"), ("pred", "5. Kết quả dự đoán (trước khi chạy)"),
     ("model", "6. Mô hình / phiên bản"), ("data", "7. Dataset / split"), ("qcfg", "8. Cấu hình lượng tử"), ("base", "9. Baseline / control"),
     ("vars", "10. Biến độc lập"), ("hparams", "11. Siêu tham số"), ("metrics", "12. Metric"), ("seeds", "13. Seed"), ("proc", "14. Quy trình từng bước"),
     ("res", "15. CPU / GPU / VRAM / thời gian"), ("crit", "16. Tiêu chí thành công / thất bại (kill)"), ("anal", "17. Phân tích thống kê"),
     ("follow", "18. Bước tiếp theo theo kết quả"), ("art", "19. Artifact"), ("dep", "20. Phụ thuộc")]
def deps(e): return [d.strip() for d in re.findall(r"E\d\d", e["dep"])]
ids = [e["id"] for e in EXPS]; byid = {e["id"]: e for e in EXPS}
# longest-path layering
lay = {}
def L(i):
    if i in lay: return lay[i]
    ds = [d for d in deps(byid[i]) if d in byid]
    lay[i] = 0 if not ds else 1 + max(L(d) for d in ds); return lay[i]
for i in ids: L(i)
cols = {}
for i in ids: cols.setdefault(lay[i], []).append(i)
# SVG
bw, bh, gx, gy = 150, 46, 70, 14
nl = max(cols) + 1; nr = max(len(v) for v in cols.values())
W = nl * (bw + gx) + 40; H = nr * (bh + gy) + 70
pc = {"P0": "#c0392b", "P1": "#d68910", "P2": "#2874a6", "P3": "#7f8c8d"}
pos = {}
s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" font-family="Helvetica, Arial, sans-serif">',
     '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>']
for c in range(nl):
    for k, i in enumerate(sorted(cols[c], key=lambda x: (byid[x]["prio"], x))):
        x = 20 + c * (bw + gx); y = 40 + k * (bh + gy); pos[i] = (x, y)
for c in range(nl):
    s.append(f'<text x="{20 + c*(bw+gx) + bw/2}" y="24" text-anchor="middle" font-size="12" fill="#333">Tầng {c}</text>')
for i in ids:
    for d in deps(byid[i]):
        if d in pos:
            x1, y1 = pos[d]; x2, y2 = pos[i]
            s.append(f'<path d="M{x1+bw},{y1+bh/2} C{x1+bw+35},{y1+bh/2} {x2-35},{y2+bh/2} {x2},{y2+bh/2}" stroke="#888" fill="none" stroke-width="1.1" marker-end="url(#ar)"/>')
for i in ids:
    x, y = pos[i]; e = byid[i]; col = pc[e["prio"]]
    s.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="6" fill="white" stroke="{col}" stroke-width="2"/>')
    s.append(f'<text x="{x+8}" y="{y+18}" font-size="13" font-weight="bold" fill="{col}">{i} · {e["prio"]}</text>')
    s.append(f'<text x="{x+8}" y="{y+35}" font-size="11" fill="#333">{e["phase"]} · ~{e["gpuh"]} GPU-h</text>')
s.append("</svg>")
open(os.path.join(D, "..", "dep_graph.svg"), "w").write("\n".join(s))
o = ["# Phần VI. Kế hoạch thực nghiệm tổng thể\n"]
o.append("""## VI.1 Nguyên tắc chung (áp dụng cho mọi thí nghiệm)

1. **Khoá protocol trước khi chạy.** Mỗi họ giả thuyết có một file `protocols/PROTOCOL_V15_Px.md` ghi giả thuyết, ngưỡng, ô, seed và phân tích. File này được commit **trước** job đầu tiên, theo đúng cách làm V11–V14. Sửa sau khi chạy phải ghi là deviation.
2. **Sổ byte thật.** Mọi so sánh "cùng byte" dùng bpw tính từ checkpoint đóng gói, gồm scale, zero, chỉ số tier, hoán vị và sink FP16. Sai khác cho phép là ±0,002 bpw. Không khớp thì báo cáo dạng Pareto.
3. **Thống kê.**
   - PPL: ΔNLL theo cửa sổ, paired bootstrap 10k, Holm trong họ giả thuyết, sign test giữa ô, gộp seed bằng DerSimonian–Laird (có cảnh báo tương quan cửa sổ, xem N trong V11_AUDIT).
   - Accuracy: McNemar ghép cặp, bootstrap theo câu.
   - Seed calibration tối thiểu: 3.
   - **Lực thống kê** (lấy từ V10-PROPOSAL §18): với hiệu ứng 2 điểm và tỉ lệ bất đồng khoảng 0,20, cần khoảng 3 900 cặp câu độc lập để đạt power 0,8 ở α = 0,05. Vì vậy mọi claim accuracy ±2 điểm trên GSM8K (1 319 câu) chỉ đủ lực khi gộp nhiều tác vụ hoặc nhiều seed. Phải báo cáo MDE (minimum detectable effect).
4. **Kiểm tra "quá tốt"** (hmm_experience). Mọi cải thiện > 50% so với baseline mạnh phải được tái lập bằng một seed và một mô hình khác trước khi ghi nhận.
5. **Không đổi checkpoint, dữ liệu hay baseline âm thầm.** Thiếu baseline trung thực thì ghi BLOCKED.
6. **Hợp đồng đầu ra cho mỗi run** (gộp quy ước qlab với V10-PROPOSAL §20):
   - `results/<job>/`: `config.json`, `env.json` (GPU, driver, CUDA, torch, transformers), `split_hashes.json`, `metrics.jsonl`, `stdout.log`, `ledger.csv`, `decision.md`, `sha256.txt`;
   - một dòng registry gồm status, git SHA, model SHA, config hash, seed, GPU-h thực, parent, claim_ids.

## VI.2 Bảng tổng hợp và ưu tiên

Ưu tiên được xếp theo **thông tin thu được / chi phí**:

- **P0:** bắt buộc, chạy trong 3 tuần đầu. Quyết định số phận của luận điểm chính.
- **P1:** lõi của bài.
- **P2:** mở rộng hoặc dự phòng.
- **P3:** rủi ro cao, hoặc chỉ chạy khi điều kiện trước đạt.
""")
o.append("| ID | Pha | Ưu tiên | Câu hỏi (rút gọn) | Thông tin thu được | GPU-h | Phụ thuộc |\n|---|---|---|---|---|---|---|")
tot = 0
for e in sorted(EXPS, key=lambda e: (e["prio"], e["id"])):
    tot += e["gpuh"]
    q = e["q"] if len(e["q"]) < 120 else e["q"][:117] + "…"
    o.append(f"| {e['id']} | {e['phase']} | {e['prio']} | {q} | {e['ig']} | {e['gpuh']} | {e['dep']} |")
bp = {}
for e in EXPS: bp[e["prio"]] = bp.get(e["prio"], 0) + e["gpuh"]
o.append(f"\n**Tổng ngân sách:** khoảng {tot} GPU-h (P0: {bp['P0']}, P1: {bp['P1']}, P2: {bp['P2']}, P3: {bp['P3']}). Thêm 15% dự phòng cho lỗi, OOM và chạy bù, ra khoảng {int(tot*1.15)} GPU-h. "
         "P3 chỉ chạy khi điều kiện đạt, nên chi tiêu kỳ vọng thực tế vào khoảng " + f"{int((bp['P0']+bp['P1']+bp['P2'])*1.15 + bp['P3']*0.4)} GPU-h.\n")
o.append("## VI.3 Đồ thị phụ thuộc\n")
o.append("![Đồ thị phụ thuộc của các thí nghiệm. Màu viền: đỏ P0, cam P1, xanh P2, xám P3. Mũi tên A → B nghĩa là B cần kết quả của A.](dep_graph.svg)\n")
o.append("Đọc theo tầng. Tầng 0 chỉ có E00. Tầng 1 là các thí nghiệm chỉ cần E00, chạy **song song** trên nhiều tài khoản. Các tầng sau mở ra khi cổng của tầng trước đạt.\n")
o.append("""## VI.4 Cổng quyết định toàn cục (kill criteria)

| Cổng | Thời điểm | Điều kiện | Nếu đạt | Nếu không đạt |
|---|---|---|---|---|
| **K1: Fisher có thật** | Sau E01 | Shuffled-Fisher giữ < 70% lợi ở ≥ 4/6 ô và random-tier < 50% | Giữ claim "output-Fisher" | Đổi claim thành "phân tán + ledger"; A-01 thành phân tích |
| **K2: Novelty phân bổ** | Sau E20(a) | Tier thắng mọi quy tắc phân bổ khác ở ≥ 2/3 ô mỗi đối thủ | Bài chính đi tiếp | Bài chính chuyển sang khung lý thuyết + phân tích, hoặc chuyển trọng tâm sang bài khám phá (§VII.5) |
| **K3: Backend mạnh** | Sau E20(b) | Lợi W3 còn có ý nghĩa trên OmniQuant/TesseraQ-lite | Claim "trực giao với backend" | Giới hạn claim vào backend kiểu GPTQ; nêu rõ trong limitations |
| **K4: Lập luận** | Sau E07 | H-RS đạt | Bài chính có bảng lập luận | Bài chính chỉ claim PPL/zero-shot; hạ kỳ vọng xuống "accept" thay vì "spotlight" |
| **K5: Lý thuyết biên** | Sau E08 + E09 | H-M1 và H-M2a đạt | Mở E10, E14; bài khám phá thành ứng viên chính thứ hai | Gộp phần biên vào bài chính như mục phân tích; dừng E14 |
| **K6: KV** | Sau E11 + E12 | H-C1 (chỉnh) và H-C2 đạt | Bài KV (dự phòng 1) | Dừng hướng KV; ghi negative |
| **K7: Tốc độ** | Sau E15 | H-SP | Claim tốc độ ở batch | Chỉ claim M = 1 |
""")
o.append("## VI.5 Chi tiết từng thí nghiệm (20 trường)\n")
for e in EXPS:
    o.append(f"### {e['id']} · {e['prio']} · {e['phase']} · khoảng {e['gpuh']} GPU-h\n")
    o.append('<div class="exp">\n')
    o.append("| Trường | Nội dung |\n|---|---|")
    for k, lab in F:
        o.append(f"| {lab} | {str(e[k]).replace('|', '/')} |")
    o.append("\n</div>\n")
open(os.path.join(D, "..", "06_experiments.md"), "w").write("\n".join(o))
print(len(EXPS), tot, bp, {k: v for k, v in sorted(cols.items())})
