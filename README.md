# thai-p2w

Open-source **Thai Pronunciation-to-Word (P2W / คำอ่าน → คำไทย)** converter powered by a word-level **N-gram Language Model** and **Lattice Beam-Search Decoder**.

```text
Input  (คำอ่าน): ทำ มะ ชาติ อา กาด ดี มาก
Output (คำไทย): ธรรมชาติอากาศดีมาก
```

## Directory Layout

```text
thai-p2w/
├── thai_p2w_ngram/          # Python package (LM, Lexicon, Lattice Decoder, CLI)
├── scripts/
│   ├── train.sh             # Train N-gram P2W model + export ARPA
│   ├── eval.sh              # Evaluate CER & Exact Match on validation/test
│   └── predict.sh           # Run inference with syllable-to-word alignment
├── data/
│   ├── dict/                # data.csv, custom_dict.tsv, oov_w2p_cache.json
│   ├── text/                # train.jsonl, validation.jsonl, test.jsonl (Thai text)
│   └── phoneme/             # train.jsonl, validation.jsonl, test.jsonl (คำอ่าน)
├── models/                  # Trained .pkl.gz and .arpa models
├── tests/                   # Unit tests
├── pyproject.toml
└── LICENSE                  # Apache-2.0
```

## Quick Start

### 1. Train
```bash
cd thai-p2w

# Train on full train.jsonl (default: 3-gram Kneser-Ney)
./scripts/train.sh

# Or quick train on a subset (e.g. 100k lines)
MAX_LINES=100000 ./scripts/train.sh

# Customize order / smoothing
ORDER=4 SMOOTHING=stupid_backoff MIN_COUNT=2 ./scripts/train.sh
```

### 2. Evaluate (Validation / Test)
```bash
# Evaluate on test split
./scripts/eval.sh test

# Evaluate on validation split
./scripts/eval.sh validation

# Quick eval on first 1,000 samples
./scripts/eval.sh test --max-samples 1000
```

### 3. Predict
```bash
./scripts/predict.sh "ทำ มะ ชาติ อา กาด ดี มาก"
```

### 4. Python API
```python
from thai_p2w_ngram import ThaiP2WModel

model = ThaiP2WModel.load("models/thai_p2w_trigram_100k.pkl.gz")
print(model.convert("ทำ มะ ชาติ อา กาด ดี มาก"))
# -> ธรรมชาติอากาศดีมาก
```

### 5. Run Unit Tests
```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## Dataset & Dictionary Sources

### Text Corpus (`data/text/`)

#### `train.jsonl` (594,231 sentences)

| Prefix | Source Dataset | Rows |
|---|---|---:|
| `dialect_audio/` | [`n-order/Thai-dialect-corpus`](https://huggingface.co/datasets/n-order/Thai-dialect-corpus) (`*_train`, `sentence`) | 437,563 |
| `clips/` | Mozilla Common Voice 27.0 Thai (`cv-corpus-27.0-2026-09-11/th`, with `thai_commonvoice_dataset` text fixes) | 126,690 |
| `elderly_audio/` | [`huangjianbyte2024/thai_Elderly_Speech_dataset`](https://huggingface.co/datasets/huangjianbyte2024/thai_Elderly_Speech_dataset) (`transcription`) | 19,198 |
| `isan_audio/` | [`typhoon-ai/thai-dialect-isan-dataset`](https://huggingface.co/datasets/typhoon-ai/thai-dialect-isan-dataset) (`isan_spelling`) | 8,606 |
| `fleurs_audio/` | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`th_th` train split) | 2,174 |

#### `validation.jsonl` & `test.jsonl`

- `validation.jsonl` — 11,063 sentences from Mozilla Common Voice 27.0 Thai (`dev` split).
- `test.jsonl` — 11,064 sentences from Mozilla Common Voice 27.0 Thai (`test` split).

### Phoneme Splits (`data/phoneme/`)

- Space-separated Thai pronunciation (คำอ่าน) transcripts generated from the text splits above (plus GigaSpeech2 Thai in `train.jsonl` and dev/test splits) using `wannaphong/thai_w2p` + PyThaiNLP `w2p`.
- `scripts/eval.sh` pairs `data/phoneme/{validation,test}.jsonl` with `data/text/{validation,test}.jsonl` via the `"audio"` key.

### Pronunciation Dictionaries (`data/dict/`)

- `data.csv` — [`wannaphong/thai_w2p`](https://github.com/wannaphong/thai_w2p) pronunciation dictionary (~145k entries, CC0).
- `custom_dict.tsv` — Custom high-priority word-to-pronunciation overrides.
- `oov_w2p_cache.json` — Cached OOV pronunciations generated via PyThaiNLP `w2p` (~20.4k entries).

## Evaluation Results

Evaluated with `models/thai_p2w_trigram_100k.pkl.gz` (3-gram Interpolated Kneser-Ney, `min_count=2`, trained on the first 100,000 sentences of `data/text/train.jsonl` + `data/dict/*`, model size `6.1 MB` compressed / `15 MB` ARPA):

| Split | Utterances | CER | Exact Match | Eval Time | Speed |
|---|---:|---:|---:|---:|---:|
| `validation` (Common Voice 27.0 `dev`) | 11,063 | **0.24%** | **96.51%** | 13.8s | ~802 utt/s |
| `test` (Common Voice 27.0 `test`) | 11,064 | **0.09%** | **98.79%** | 12.5s | ~885 utt/s |

### Sample Test Predictions

| Input (คำอ่าน) | Reference | Prediction |
|---|---|---|
| `ทำ มะ ชาติ อา กาด ดี มาก` | `ธรรมชาติอากาศดีมาก` | `ธรรมชาติอากาศดีมาก` |
| `สัน ยา โท ระ สับ` | `สัญญา โทรศัพท์` | `สัญญาโทรศัพท์` |
| `ฉัน ถือ ลูก บอน จ้า` | `ฉัน ถือ ลูกบอล จ้า` | `ฉันถือลูกบอลจ้า` |
| `พู่ คน คิด ว่า อะ ไร จะ โผฺล่ ออก มา จาก ถ้ำ` | `ผู้คน คิด ว่า อะไร จะ โผล่ ออก มาจาก ถ้ำ` | `ผู้คนคิดว่าอะไรจะโผล่ออกมาจากถ้ำ` |
| `บิน ถูก ส่ง มา ตฺรง เว ลา ทุก วัน ที่ สิบ ของ เดือน` | `บิล ถูก ส่ง มา ตรงเวลา ทุก วันที่ สิบ ของ เดือน` | `บิลถูกส่งมาตรงเวลาทุกวันที่สิบของเดือน` |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
