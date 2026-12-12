#!/bin/bash
# anonymise real Kaggle usernames in experiments/results/v17-* (QL-A55); mapping stays outside the repo
: "${REPO:?}" "${QLAB_SECRETS:?}"
cd "$REPO/experiments/results" || exit 1
M="$QLAB_SECRETS/acc_map.tsv"
F=$(grep -rlI -F -f <(cut -f1 "$M") ${RESULT_GLOB:-v17-*} 2>/dev/null)
[ -z "$F" ] && exit 0
args=(); while IFS=$'\t' read u a; do args+=(-e "s/\b$u\b/$a/g"); done < "$M"
echo "$F" | xargs sed -i "${args[@]}"
