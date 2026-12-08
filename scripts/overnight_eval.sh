#!/usr/bin/env bash
# Run the framework eval suite until the clock says stop.
#
#   scripts/overnight_eval.sh            # 8 hours, default suite, scripted provider
#   scripts/overnight_eval.sh 2          # 2 hours
#   scripts/overnight_eval.sh 0.5        # 30 minutes
#   PROVIDER=ollama:qwen2.5:3b scripts/overnight_eval.sh 6
#
# Reports land in evals/reports/, one summary line per suite pass lands in
# evals/history.jsonl, and the console log is tee'd to evals/overnight.log.
set -euo pipefail

HOURS="${1:-8}"

# Validate before using the value. It used to be interpolated straight into an
# awk program, so "1; system(...)" was executable and "abc" quietly became a
# zero-minute run that exited looking successful.
if ! [[ "$HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "hours must be a non-negative number (got '$HOURS')" >&2
  exit 2
fi

MINUTES="$(awk -v h="$HOURS" 'BEGIN { printf "%.0f", h * 60 }')"
if [ "$MINUTES" -lt 1 ]; then
  echo "that is ${MINUTES} minute(s) — use at least 0.02" >&2
  exit 2
fi

PROVIDER="${PROVIDER:-scripted}"
OUT="${OUT:-evals/reports}"
HISTORY="${HISTORY:-evals/history.jsonl}"
LOG="${LOG:-evals/overnight.log}"
PY="${PYTHON:-python}"

mkdir -p "$OUT" "$(dirname "$HISTORY")" "$(dirname "$LOG")"

echo "eval harness: ${HOURS}h (${MINUTES}m) cap, provider=${PROVIDER}"
echo "  reports -> ${OUT}"
echo "  history -> ${HISTORY}"

"$PY" -m morainet.cli.main eval run \
  --repeat 100000 \
  --minutes "$MINUTES" \
  --checkpoint-every 10 \
  --provider "$PROVIDER" \
  --out "$OUT" \
  --history "$HISTORY" \
  2>&1 | tee -a "$LOG"
