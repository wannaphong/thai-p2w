#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ORDER="${ORDER:-3}"
SMOOTHING="${SMOOTHING:-kneser_ney}"
MIN_COUNT="${MIN_COUNT:-2}"
TOKENIZER="${TOKENIZER:-newmm}"
OUTPUT="${OUTPUT:-models/thai_p2w_${ORDER}gram.pkl.gz}"
ARPA_OUT="${ARPA_OUT:-models/thai_${ORDER}gram.arpa}"

EXTRA_ARGS=()
if [[ -n "${MAX_LINES:-}" ]]; then
  EXTRA_ARGS+=(--max-lines "$MAX_LINES")
fi

mkdir -p "$(dirname "$OUTPUT")"

PYTHONPATH="$ROOT_DIR" python3 -m thai_p2w_ngram.cli train \
  --corpus "$ROOT_DIR/data/text/train.jsonl" \
  --dict "$ROOT_DIR/data/dict/data.csv" \
  --custom-dict "$ROOT_DIR/data/dict/custom_dict.tsv" \
  --json-dict "$ROOT_DIR/data/dict/oov_w2p_cache.json" \
  --order "$ORDER" \
  --smoothing "$SMOOTHING" \
  --min-count "$MIN_COUNT" \
  --tokenizer "$TOKENIZER" \
  --output "$OUTPUT" \
  --export-arpa "$ARPA_OUT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
