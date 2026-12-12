#!/usr/bin/env bash
# fetch_v17_dumps.sh — restore V17 dumps that git does not hold (experiments/.gitignore) from the two PUBLIC
# Kaggle datasets made on 12/12/2026 (QL-A74):
#   qlab-v17-fisher-seqz        72 files  fisher_seqZ__*.pt       ~25 GB  (u_s, T_s per sequence; 24 W3 cells)
#   qlab-v17-curves-fisher-alt  230 files dr_curves.pt, fisher_alt.pt ~20 GB (E_r(b) curves, alt Fisher; all V17 jobs)
# Each dataset has MANIFEST.csv: file,original_path,bytes. Files are moved back to original_path (repo-relative).
# Any Kaggle account works (public datasets). Token only via env (KAGGLE_API_TOKEN or KAGGLE_USERNAME/KAGGLE_KEY),
# never in a file. The owner is not written in the repo (QL-A55): it is resolved by searching the slug.
# Usage: REPO=/path/to/Quantization-AI- [WHICH="seqz curves"] [ONLY=<grep pattern on file name>] bash fetch_v17_dumps.sh
set -euo pipefail
REPO=${REPO:?set REPO}
WHICH=${WHICH:-"seqz curves"}
ONLY=${ONLY:-.}
TMP=${TMP:-$(mktemp -d)}
declare -A SLUG=([seqz]=qlab-v17-fisher-seqz [curves]=qlab-v17-curves-fisher-alt)

for w in $WHICH; do
  slug=${SLUG[$w]}
  ref=$(kaggle datasets list -s "$slug" --csv | awk -F, -v s="$slug" 'NR>1 && $1 ~ "/"s"$" {print $1; exit}')
  [ -n "$ref" ] || { echo "dataset $slug not found"; exit 1; }
  echo "== $ref"
  d="$TMP/$w"; mkdir -p "$d"
  kaggle datasets download "$ref" -f MANIFEST.csv -p "$d" --force >/dev/null
  [ -f "$d/MANIFEST.csv" ] || unzip -oq "$d"/MANIFEST.csv.zip -d "$d"
  tail -n +2 "$d/MANIFEST.csv" | while IFS=, read -r f orig bytes; do
    echo "$f" | grep -q -- "$ONLY" || continue
    dst="$REPO/$orig"
    if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$bytes" ]; then continue; fi
    kaggle datasets download "$ref" -f "$f" -p "$d" --force >/dev/null
    [ -f "$d/$f" ] || unzip -oq "$d/$f.zip" -d "$d"
    mkdir -p "$(dirname "$dst")"; mv "$d/$f" "$dst"; rm -f "$d/$f.zip"
    [ "$(stat -c %s "$dst")" = "$bytes" ] || { echo "SIZE MISMATCH $dst"; exit 1; }
    echo "ok $orig"
  done
done
