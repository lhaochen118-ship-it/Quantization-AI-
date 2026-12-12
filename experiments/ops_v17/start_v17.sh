#!/bin/bash
# start the orchestrator detached; tokens only via env of this process (never in the repo)
: "${REPO:?}" "${QLAB_SECRETS:?}" "${QLAB_WORK:?}"
cd "$REPO/experiments/qlab" || exit 1
pgrep -f "orchestrate.py" >/dev/null && { echo "already running"; exit 0; }
[ -f release/RELEASE_OK ] && grep -q sha256 release/RELEASE_OK || { echo "no green release"; exit 1; }
ACC=$(awk -F'\t' 'NR==FNR{q[$1]=$2; next} {print $1, $2, (q[$1]==""?0:q[$1])}' "$QLAB_SECRETS/quota_by_user.tsv" \
      <(awk -F"\t" 'NR==FNR{k[$1]=1;next} ($1 in k)' "$QLAB_SECRETS/keep_users.txt" "$QLAB_SECRETS/acc_u.tsv"))
[ -n "$ACC" ] || { echo "no accounts"; exit 1; }
export QLAB_ACC_ENV="$ACC" QLAB_PLAN=${QLAB_PLAN:-$PWD/plan_v17.json} QLAB_WORK \
       QLAB_RESULTS=$REPO/experiments/results QLAB_USE_L4=0 QLAB_QUEUE_TIMEOUT_RTX=2100
setsid nohup python3 orchestrate.py >> "$QLAB_WORK/orch.out" 2>&1 < /dev/null &
echo "started pid $!"
