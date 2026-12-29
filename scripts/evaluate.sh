#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# < 3 )); then echo "Usage: $0 BENCHMARK MODEL_DIR DATA_ROOT [flags...]" >&2; exit 2; fi
bench=$1; model=$2; data=$3; shift 3
case "$bench" in
  vstar) scorer=vstar ;;
  hr-bench_4k|hr-bench_8k) scorer=hr-bench ;;
  *) echo "Unsupported benchmark: $bench" >&2; exit 2 ;;
esac
for f in "$model/config.json" "$data/$bench/annotation_$bench.json"; do
  [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
for flag in "$@"; do
  if [[ "$flag" == --check-only ]]; then
    exec python -m CoCoA.eval.perform_cocoa --benchmark "$bench" --model-path "$model" --annotation_path "$data" "$@"
  fi
done
mkdir -p outputs
out=$(mktemp "outputs/$bench.XXXXXXXX.jsonl")
echo "Predictions: $out"
python -m CoCoA.eval.perform_cocoa --benchmark "$bench" --model-path "$model" --annotation_path "$data" "$@" --answers-file "$out"
python "CoCoA/eval/eval_results_$scorer.py" --answers-file "$out"
