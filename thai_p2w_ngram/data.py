"""Dataset loaders and Thai word tokenization helpers for training & evaluation."""

import json
import re
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

from .normalize import clean_thai_text

THAI_ONLY_RE = re.compile(r"[\u0E00-\u0E7F]")


def get_thai_tokenizer(engine: str = "newmm") -> Callable[[str], List[str]]:
    """Return a Thai word tokenizer function.

    Supported engines:
    - ``"newmm"`` / ``"longest"`` / ``"attacut"``: PyThaiNLP word_tokenize.
    - ``"whitespace"``: Split pre-tokenized text on whitespace.
    """
    if engine == "whitespace":
        return lambda text: [w for w in clean_thai_text(text).split(" ") if w]

    from pythainlp.tokenize import word_tokenize

    def _tok(text: str) -> List[str]:
        cleaned = clean_thai_text(text)
        if not cleaned:
            return []
        return [w.strip() for w in word_tokenize(cleaned, engine=engine) if w.strip()]

    return _tok


def iter_text_corpus(
    path: Union[str, Path],
    fmt: str = "auto",
    text_key: str = "text",
    delimiter: str = "\t",
    text_col: int = 0,
    tokenizer_engine: str = "newmm",
    max_lines: Optional[int] = None,
) -> Iterator[List[str]]:
    """Stream tokenized Thai word sentences from `.txt`, `.jsonl`, `.tsv`, or `.csv`.

    Parameters
    ----------
    path : str or Path
        Input dataset file.
    fmt : str
        One of ``"auto"``, ``"txt"``, ``"jsonl"``, ``"tsv"``, ``"csv"``.
    text_key : str
        JSON field name when reading `.jsonl` files (default ``"text"``).
    delimiter : str
        Column delimiter for `.tsv`/`.csv` files.
    text_col : int
        Column index containing Thai text for `.tsv`/`.csv` files.
    tokenizer_engine : str
        Thai word tokenizer engine (``"newmm"``, ``"whitespace"``, etc.).
    max_lines : int, optional
        Optional limit on number of sentences to read.
    """
    p = Path(path)
    if fmt == "auto":
        ext = p.suffix.lower()
        if ext == ".jsonl":
            fmt = "jsonl"
        elif ext == ".tsv":
            fmt = "tsv"
            delimiter = "\t"
        elif ext == ".csv":
            fmt = "csv"
            delimiter = ","
        else:
            fmt = "txt"

    tokenize = get_thai_tokenizer(tokenizer_engine)
    count = 0

    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if fmt == "jsonl":
                obj = json.loads(line)
                text = obj.get(text_key, "")
            elif fmt in ("tsv", "csv"):
                parts = line.split(delimiter)
                if len(parts) <= text_col:
                    continue
                text = parts[text_col]
            else:
                text = line

            if not text or not THAI_ONLY_RE.search(text):
                continue

            words = tokenize(text)
            if not words:
                continue

            yield words
            count += 1
            if max_lines is not None and count >= max_lines:
                break


def iter_parallel_pairs(
    path: Union[str, Path],
    fmt: str = "auto",
    pron_key: str = "phoneme",
    text_key: str = "text",
    delimiter: str = "\t",
    pron_col: int = 0,
    text_col: int = 1,
    max_lines: Optional[int] = None,
) -> Iterator[Tuple[str, str]]:
    """Stream `(pronunciation, thai_text)` pairs for evaluation or training.

    Supports:
    - `.jsonl` with `{"phoneme": "...", "text": "..."}`
    - `.tsv` / `.csv` with `pronunciation<TAB>thai_text`
    """
    p = Path(path)
    if fmt == "auto":
        ext = p.suffix.lower()
        if ext == ".jsonl":
            fmt = "jsonl"
        elif ext == ".csv":
            fmt = "csv"
            delimiter = ","
        else:
            fmt = "tsv"
            delimiter = "\t"

    count = 0
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if fmt == "jsonl":
                obj = json.loads(line)
                pron = str(obj.get(pron_key, "")).strip()
                text = str(obj.get(text_key, "")).strip()
            else:
                parts = line.split(delimiter)
                if len(parts) <= max(pron_col, text_col):
                    continue
                pron = parts[pron_col].strip()
                text = parts[text_col].strip()

            if not pron or not text:
                continue
            yield pron, text
            count += 1
            if max_lines is not None and count >= max_lines:
                break


def iter_paired_jsonl(
    phoneme_jsonl: Union[str, Path],
    text_jsonl: Union[str, Path],
    join_key: str = "audio",
    text_key: str = "text",
    max_lines: Optional[int] = None,
) -> Iterator[Tuple[str, str]]:
    """Join two JSONL files (e.g. phoneme ASR manifest + word ASR manifest) by `join_key`."""
    ref_map = {}
    with open(text_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            k = obj.get(join_key)
            t = obj.get(text_key, "").strip()
            if k and t:
                ref_map[k] = t

    count = 0
    with open(phoneme_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            k = obj.get(join_key)
            pron = obj.get(text_key, "").strip()
            if k in ref_map and pron:
                yield pron, ref_map[k]
                count += 1
                if max_lines is not None and count >= max_lines:
                    break
