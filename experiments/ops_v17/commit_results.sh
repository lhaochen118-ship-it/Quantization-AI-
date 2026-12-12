#!/bin/bash
# guarded commit of finished results (QL-A55/A64/A68/A69). usage: commit_results.sh "message"
: "${REPO:?}" "${QLAB_SECRETS:?}"; PY=${PY:-python3}; BRANCHES=${BRANCHES:-$(git -C "$REPO" branch --show-current)}
cd "$REPO" || exit 1
bash "$(dirname "$0")/anon.sh"
(cd experiments/qlab; $PY analyze_v17.py >/dev/null 2>&1; $PY analyze_v17_w2.py >/dev/null 2>&1)
for d in experiments/results/v17-*/; do [ -f "$d/orchestrator_meta.json" ] && ! ls "$d" | grep -q partial && git add "$d"; done
git add experiments/qlab_docs experiments/results_v17*.json positive_findings negative_findings experience_faults experience_good 2>/dev/null
F=$(git diff --cached --name-only | while read f; do [ -f "$f" ] && [ $(stat -c%s "$f") -gt 40000000 ] && echo $f; done)
L=""; for u in $(cut -f1 "$QLAB_SECRETS/acc_u.tsv"); do git diff --cached | grep -qi "^+.*\b$u\b" && L="$L <name>"; done
T=$(git diff --cached | grep -cE "^\+.*(KGAT_[A-Za-z0-9]{6}|hf_[A-Za-z0-9]{20})")
if [ -n "$F$L" ] || [ "$T" != 0 ]; then echo "BLOCK big=[$F] names=[$L] tokens=$T"; git reset -q; exit 2; fi
git diff --cached --quiet && { echo "nothing"; exit 0; }
git commit -qm "$1${COMMIT_FOOTER:+

$COMMIT_FOOTER}"
for b in $BRANCHES; do git push -q origin HEAD:$b 2>&1 | tail -1; done
echo committed
