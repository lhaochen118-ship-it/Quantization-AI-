#!/usr/bin/env bash
# Build: Markdown parts -> HTML (pandoc, MathML) -> PDF (Chromium via Playwright) -> merge with V10-PROPOSAL (pypdf)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$HERE/.."; OUT="${OUT:-$ROOT/../../Quantization_AI_NeurIPS_Breakthrough_Research_Master_Plan.pdf}"
UPLOADED="${UPLOADED:-$ROOT/source_V10-PROPOSAL.pdf}"
cd "$HERE"
python3 gen_ideas.py >/dev/null; python3 gen_exps.py >/dev/null
# front matter cover from 00_front.md metadata handled by template-free approach
cat "$ROOT/00_front.md" "$ROOT/01_context.md" "$ROOT/02_fundamentals.md" "$ROOT/03_literature.md" "$ROOT/04_ideas.md" \
    "$ROOT/05_methods.md" "$ROOT/06_experiments.md" "$ROOT/07_strategy.md" "$ROOT/08_paper.md" "$ROOT/09_agent_manual.md" \
    "$ROOT/10_merge.md" "$ROOT/11_appendix.md" > "$HERE/all.md"
pandoc "$HERE/all.md" -f markdown+tex_math_dollars+pipe_tables+raw_html -t html5 --standalone --mathml --toc --toc-depth=2 \
  --css style.css --resource-path="$ROOT" -M lang=en -M title-prefix="" \
  --template="$HERE/template.html" -o "$HERE/main.html"
cp "$ROOT/dep_graph.svg" "$HERE/dep_graph.svg"
node "$HERE/render.js" "$HERE/main.html" "$HERE/main.pdf"
python3 "$HERE/merge.py" "$HERE/main.pdf" "$UPLOADED" "$OUT"
