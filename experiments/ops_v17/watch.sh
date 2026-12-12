#!/bin/bash
# usage: KS="user/slug ..." watch.sh [stuck_epoch]   (run in background; exits on the first event)
# exits on: staging kernel COMPLETE/ERROR/CANCEL, all staging still not RUNNING after stuck_epoch,
# a batch of new orchestrator events (waits until 10 min without new ones), orchestrator death.
: "${QLAB_SECRETS:?}" "${QLAB_WORK:?}"; W=$QLAB_WORK; KS=${KS:-}; STUCK=$1
P='COMPLETE v17|NEEDS_FIX|FAILED|ERROR'
n=$(grep -cE "$P" "$W/orch.out")
while :; do
  s=""; for k in $KS; do u=${k%%/*}; T=$(awk -v u="$u" '$1==u{print $2}' "$QLAB_SECRETS/acc_u.tsv")
    s="$s $k:$(KAGGLE_API_TOKEN=$T timeout 60 kaggle kernels status "$k" 2>&1 | grep -oE 'COMPLETE|ERROR|CANCEL|RUNNING|QUEUED' | head -1)"; done
  echo "$s" > "$W/stage_status"
  echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && { echo "STAGE:$s"; break; }
  [ -n "$STUCK" ] && [ "$(date +%s)" -gt "$STUCK" ] && ! echo "$s" | grep -q RUNNING && { echo "STUCK:$s"; break; }
  m=$(grep -cE "$P" "$W/orch.out")
  if [ "$m" -gt "$n" ]; then
    while :; do sleep 600; m2=$(grep -cE "$P" "$W/orch.out"); [ "$m2" -eq "$m" ] && break; m=$m2; done
    echo "EVENT:$s"; grep -E "$P" "$W/orch.out" | tail -n $((m-n)); break
  fi
  pgrep -f orchestrate.py >/dev/null || { echo "ORCH DEAD"; break; }
  sleep 300
done
