import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import ideas_a, ideas_b, ideas_c, ideas_d
from ideas_a import IDEAS
W = (0.25, 0.30, 0.15, 0.15, 0.15)
def comp(s): return sum(w * x for w, x in zip(W, s))
F = [("name", "1. Tên"), ("problem", "2. Vấn đề"), ("importance", "3. Tầm quan trọng"), ("root", "4. Nguyên nhân gốc"),
     ("insight", "5. Insight"), ("hyp", "6. Giả thuyết (kiểm chứng được)"), ("mech", "7. Cơ chế / cách làm"), ("math", "8. Toán"),
     ("prior", "9. Khác biệt với prior art"), ("why", "10. Vì sao có thể thành công"), ("fail", "11. Điều kiện thất bại"),
     ("exp", "12. Thí nghiệm"), ("feas", "13. Khả thi"), ("cost", "14. Chi phí"), ("yes", "15. Giá trị nếu đúng"),
     ("no", "16. Giá trị nếu sai"), ("neurips", "17. Tiềm năng NeurIPS")]
CL = {"A": "A. Phân bổ bit và độ cong (dòng tier)", "B": "B. Lý thuyết biên quyết định", "C": "C. KV cache và attention",
      "D": "D. Lập luận, test-time scaling, agent", "E": "E. Hậu huấn luyện (delta)", "F": "F. Phần cứng và định dạng",
      "G": "G. Liên ngành (điều khiển, RMT, mã hoá, thông tin)", "H": "H. Kiến trúc khác (MoE, VLM, diffusion)"}
o = []
o.append("# Phần IV. Ngân hàng ý tưởng\n")
o.append(f"Ngân hàng có **{len(IDEAS)} ý tưởng** thuộc 8 cụm. Mỗi ý tưởng có đủ 17 trường theo §6 của prompt. Nhãn bằng chứng ở dòng tiêu đề của từng ý tưởng.\n")
o.append("Điểm (1–5) gồm: N là novelty (sau kiểm tra prior art ở Phần III), I là tác động nếu đúng, F là khả thi với tài nguyên hiện có, E là bằng chứng hiện có, C là hiệu quả chi phí. "
         "Điểm tổng = 0,25N + 0,30I + 0,15F + 0,15E + 0,15C. **Điểm là đánh giá chủ quan, có lý do, dùng để xếp hạng chứ không phải số đo.**\n")
o.append("## IV.1 Bảng tổng hợp (xếp theo điểm tổng)\n")
o.append("| ID | Ý tưởng | Nhãn | N | I | F | E | C | Tổng | Thí nghiệm |\n|---|---|---|---|---|---|---|---|---|---|")
for d in sorted(IDEAS, key=lambda d: -comp(d["score"])):
    s = d["score"]
    o.append(f"| {d['id']} | {d['name']} | {d['label']} | {s[0]} | {s[1]} | {s[2]} | {s[3]} | {s[4]} | **{comp(s):.2f}** | {d['exp']} |")
o.append("")
o.append("## IV.2 Chi tiết từng ý tưởng\n")
cur = None
for d in IDEAS:
    c = d["id"][0]
    if c != cur:
        cur = c; o.append(f"### {CL[c]}\n")
    o.append(f"#### {d['id']} · {d['name']}  <span class='lab'>{d['label']}</span>\n")
    o.append('<div class="idea">\n')
    o.append("| Trường | Nội dung |\n|---|---|")
    for k, lab in F:
        v = d[k].replace("|", "\\|").replace("\n", " ")
        o.append(f"| {lab} | {v} |")
    o.append(f"| Liên kết | {d['links']} |")
    o.append("\n</div>\n")
o.append("## IV.3 Quan hệ giữa các ý tưởng\n")
o.append("""Các ý tưởng tạo thành bốn chuỗi phụ thuộc. Mũi tên "X → Y" nghĩa là kết quả của X quyết định Y có đáng làm hay không.

1. **Chuỗi Kronecker (bài chính).**
   - A-04 → A-01 → (A-06, A-03); A-07 ↔ C-05.
   - A-02 và G-04 là phần lý thuyết.
   - A-05, A-08, A-09 là phần vệ sinh bắt buộc.
2. **Chuỗi biên (bài khám phá).**
   - B-01 → B-02 → B-03 → B-04; phụ trợ là B-05, B-07, D-04.
   - B-06 là cầu nối sang chuỗi 3.
3. **Chuỗi attention.**
   - C-01 → C-02 → C-06; C-03 và C-04 là các quantizer đem so; B-06 là cầu.
4. **Chuỗi lập luận.**
   - A-10 cắt ngang chuỗi 1 và 2.
   - D-02 → D-01; B-03 → D-03.

Hai nút có độ trung tâm cao nhất là **A-01** (nối Kronecker, định dạng và sink) và **B-01** (nối biên, KV và lập luận).

**Ý tưởng loại hoặc hoãn**, kèm lý do:

| Ý tưởng | Quyết định | Lý do |
|---|---|---|
| A-11 | Hoãn | Hầu như không có checkpoint kèm optimizer state |
| H-02, H-03, D-03 | Hoãn | Ngoài ngân sách |
| G-03 | Chỉ dùng làm khung viết | — |
| C-04 | Chỉ làm baseline | SQuat đã phủ |
| E-02 | Phụ thuộc E-01 | — |
""")
open(os.path.join(os.path.dirname(__file__), "..", "04_ideas.md"), "w").write("\n".join(o))
print(len(IDEAS))
