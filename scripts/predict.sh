#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL="${MODEL:-models/thai_p2w_3gram.pkl.gz}"
if [[ ! -f "$MODEL" && -f "models/thai_p2w_trigram_100k.pkl.gz" ]]; then
  MODEL="models/thai_p2w_trigram_100k.pkl.gz"
fi

PYTHONPATH="$ROOT_DIR" python3 -m thai_p2w_ngram.cli predict \
  --model "$MODEL" \
  --show-alignment \
  "$@"
