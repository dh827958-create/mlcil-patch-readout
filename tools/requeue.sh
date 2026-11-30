#!/bin/bash
# usage: requeue.sh <owner/slug> <token> <push dir> [max tries] [queue seconds] [poll seconds]
# While the kernel stays QUEUED for more than 150 s, delete it and push it again; stop once it runs (or ends).
K=$1; export KAGGLE_API_TOKEN=$2; D=$3; MAX=${4:-12}; WAIT=${5:-30}; POLL=${6:-10}; try=0; t0=$SECONDS
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -o 'Status\.[A-Z]*')
  case "$s" in
    Status.QUEUED)
      if [ $((SECONDS - t0)) -ge $WAIT ]; then
        try=$((try + 1)); [ $try -gt $MAX ] && { echo "$(date -u +%T) ${K##*/}: vẫn kẹt sau $MAX lần, dừng"; exit 1; }
        kaggle kernels delete -y $K >/dev/null 2>&1; sleep 5
        (cd $D && kaggle kernels push -p . >/dev/null 2>&1)
        echo "$(date -u +%T) ${K##*/}: kẹt hàng đợi -> xoá và gửi lại (lần $try)"; t0=$SECONDS
      fi;;
    Status.RUNNING) echo "$(date -u +%T) ${K##*/}: ĐANG CHẠY"; exit 0;;
    "") ;;                                  # just deleted / not visible yet
    *) echo "$(date -u +%T) ${K##*/}: $s"; exit 0;;
  esac
  sleep $POLL
done
