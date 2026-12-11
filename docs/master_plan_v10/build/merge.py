import sys
from pypdf import PdfReader, PdfWriter
main, upl, out = sys.argv[1:4]
w = PdfWriter()
rm, ru = PdfReader(main), PdfReader(upl)
for pg in rm.pages: w.add_page(pg)
start = len(rm.pages)
for pg in ru.pages: w.add_page(pg)
w.add_outline_item("Kế hoạch V10.0 (Phần 0–X, Phụ lục A–F)", 0)
w.add_outline_item("Phụ lục G — Nguyên văn V10-PROPOSAL (24 trang)", start)
w.add_metadata({"/Title": "Quantization AI — NeurIPS Breakthrough Research Master Plan (V10.0-plan, merged with V10-PROPOSAL)"})
with open(out, "wb") as f: w.write(f)
print("merged", len(rm.pages), "+", len(ru.pages), "->", out)
