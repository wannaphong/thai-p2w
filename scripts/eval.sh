#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SPLIT="${1:-test}" # validation or test
shift || true

MODEL="${MODEL:-models/thai_p2w_3gram.pkl.gz}"
if [[ ! -f "$MODEL" && -f "models/thai_p2w_trigram_100k.pkl.gz" ]]; then
  MODEL="models/thai_p2w_trigram_100k.pkl.gz"
fi

PHONEME_JSONL="$ROOT_DIR/data/phoneme/${SPLIT}.jsonl"
TEXT_JSONL="$ROOT_DIR/data/text/${SPLIT}.jsonl"

if [[ ! -f "$PHONEME_JSONL" || ! -f "$TEXT_JSONL" ]]; then
  echo "Split files not found for '$SPLIT':" >&2
  echo "  $PHONEME_JSONL" >&2
  echo "  $TEXT_JSONL" >&2
  exit 1
fi

echo "Evaluating model: $MODEL on split: $SPLIT"
PYTHONPATH="$ROOT_DIR" python3 -m thai_p2w_ngram.cli eval \
  --model "$MODEL" \
  --phoneme-jsonl "$PHONEME_JSONL" \
  --text-jsonl "$TEXT_JSONL" \
  "$@"
