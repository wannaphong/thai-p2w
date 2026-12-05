"""Pronunciation lexicon mapping Thai syllable sequences (คำอ่าน) to Thai words."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

from .normalize import (
    canonicalize_syllable,
    normalize_pronunciation_key,
    split_syllables,
)

VALID_PRON_RE = re.compile(r"^[\u0E00-\u0E7F\-\s]+$")


class PronunciationLexicon:
    """Maps Thai pronunciation syllable tuples to candidate Thai words.

    Supports:
    - Tab-separated pronunciation dictionaries (e.g. wannaphong/thai_w2p `data.csv`
      and `custom_dict.tsv`).
    - JSON word->pronunciation caches (e.g. `oov_w2p_cache.json`).
    - Direct addition of (word, pronunciation) pairs from custom datasets.
    - Syllable canonicalization (e.g. mapping 'ชาติ' -> 'ชาด' so inputs like
      'ทำ มะ ชาติ' still match 'ธรรมชาติ' whose dictionary entry is 'ทำ-มะ-ชาด').
    """

    def __init__(self, max_syllables: int = 12) -> None:
        self.max_syllables = max_syllables
        # word -> {normalized_pron_tuple: count}
        self._word_prons: Dict[str, Dict[Tuple[str, ...], float]] = defaultdict(
            lambda: defaultdict(float)
        )
        # normalized_pron_tuple -> [(word, log_p_pron_given_word), ...]
        self._pron_to_words: Dict[Tuple[str, ...], List[Tuple[str, float]]] = {}
        # single-syllable word -> canonical single-syllable pronunciation
        self._single_syllable_map: Dict[str, Tuple[str, ...]] = {}
        self._built = False

    def add_entry(
        self,
        word: str,
        pronunciation: Union[str, Tuple[str, ...], List[str]],
        weight: float = 1.0,
    ) -> bool:
        """Add a (word, pronunciation) pair to the lexicon."""
        word = word.strip()
        if not word:
            return False

        if isinstance(pronunciation, str):
            syllables = split_syllables(pronunciation, remove_phinthu=True)
        else:
            syllables = [s for s in normalize_pronunciation_key(tuple(pronunciation), True) if s]

        if not syllables or len(syllables) > self.max_syllables:
            return False

        key = tuple(syllables)
        self._word_prons[word][key] += weight
        if len(key) == 1 and word not in self._single_syllable_map:
            self._single_syllable_map[word] = key
        self._built = False
        return True

    def load_tsv(
        self,
        path: Union[str, Path],
        weight: float = 1.0,
        delimiter: str = "\t",
        override: bool = False,
    ) -> int:
        """Load a TSV/CSV dictionary of `word<TAB>pronunciation` lines.

        Compatible with `wannaphong/thai_w2p` `data.csv` and `custom_dict.tsv`.
        Lines starting with `#` or blank lines are skipped.
        """
        added = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(delimiter)
                if len(parts) < 2:
                    continue
                word, pron = parts[0].strip(), parts[1].strip()
                if not word or not pron:
                    continue
                pron = pron.replace("–", "-").replace("—", "-")
                if not VALID_PRON_RE.match(pron):
                    continue
                if override and word in self._word_prons:
                    self._word_prons[word].clear()
                if self.add_entry(word, pron, weight=weight):
                    added += 1
        self._built = False
        return added

    def load_json(self, path: Union[str, Path], weight: float = 1.0) -> int:
        """Load a JSON dict `{word: pronunciation}` (e.g. `oov_w2p_cache.json`)."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        added = 0
        for word, pron in data.items():
            if not pron or not isinstance(pron, str):
                continue
            if self.add_entry(word, pron, weight=weight):
                added += 1
        self._built = False
        return added

    def add_pairs(self, pairs: Iterable[Tuple[str, str]], weight: float = 1.0) -> int:
        """Bulk-add `(word, pronunciation)` pairs."""
        added = 0
        for word, pron in pairs:
            if self.add_entry(word, pron, weight=weight):
                added += 1
        self._built = False
        return added

    def build(self) -> None:
        """Compile lookup index and compute log P(pron | word) emission probabilities."""
        pron_to_words: Dict[Tuple[str, ...], List[Tuple[str, float]]] = defaultdict(list)
        single_map: Dict[str, Tuple[str, ...]] = {}

        for word, prons in self._word_prons.items():
            total = sum(prons.values())
            if total <= 0:
                continue
            best_pron = None
            best_count = -1.0
            for pron_key, count in prons.items():
                log_p = math.log(count / total)
                pron_to_words[pron_key].append((word, log_p))
                if count > best_count:
                    best_count = count
                    best_pron = pron_key
            if best_pron is not None and len(best_pron) == 1:
                single_map[word] = best_pron

        self._pron_to_words = dict(pron_to_words)
        self._single_syllable_map = single_map
        self._built = True

    def ensure_built(self) -> None:
        if not self._built:
            self.build()

    def lookup(
        self,
        syllables: Tuple[str, ...],
        allow_canonicalize: bool = True,
        canonicalize_penalty: float = -0.35,
    ) -> List[Tuple[str, float]]:
        """Look up candidate `(word, log_p_emission)` pairs for a syllable tuple.

        First checks exact normalized match (phinthu-stripped). If `allow_canonicalize`
        is True, also tries canonicalizing any orthographic syllables (e.g. 'ชาติ' -> 'ชาด')
        with a small penalty so exact readings stay preferred when both exist.
        """
        self.ensure_built()
        norm_key = normalize_pronunciation_key(syllables, remove_phinthu=True)
        exact = self._pron_to_words.get(norm_key)

        if not allow_canonicalize:
            return exact if exact is not None else []

        # Try canonicalizing each syllable via single-syllable word->pron mapping
        canon_list: List[str] = []
        changed = False
        for s in norm_key:
            c = canonicalize_syllable(s, self._single_syllable_map)
            if c != (s,):
                changed = True
            canon_list.extend(c)

        if not changed:
            return exact if exact is not None else []

        canon_key = tuple(canon_list)
        canon_hits = self._pron_to_words.get(canon_key)
        if not canon_hits:
            return exact if exact is not None else []

        if not exact:
            return [(w, lp + canonicalize_penalty) for w, lp in canon_hits]

        # Merge exact + canonicalized without duplicate words (keep higher score)
        merged: Dict[str, float] = {w: lp for w, lp in exact}
        for w, lp in canon_hits:
            adj = lp + canonicalize_penalty
            if w not in merged or adj > merged[w]:
                merged[w] = adj
        return list(merged.items())

    def get_word_pronunciations(self, word: str) -> List[Tuple[str, ...]]:
        """Return known normalized pronunciations for a Thai word."""
        return list(self._word_prons.get(word, {}).keys())

    @property
    def num_words(self) -> int:
        return len(self._word_prons)

    @property
    def num_pronunciations(self) -> int:
        self.ensure_built()
        return len(self._pron_to_words)

    def to_state(self) -> dict:
        """Serialize lexicon to a compact Python dict for saving."""
        self.ensure_built()
        return {
            "max_syllables": self.max_syllables,
            "word_prons": {
                w: {" ".join(p): c for p, c in prons.items()}
                for w, prons in self._word_prons.items()
            },
        }

    @classmethod
    def from_state(cls, state: dict) -> "PronunciationLexicon":
        """Restore lexicon from serialized state."""
        lex = cls(max_syllables=state.get("max_syllables", 12))
        for w, prons in state.get("word_prons", {}).items():
            for p_str, c in prons.items():
                lex._word_prons[w][tuple(p_str.split(" "))] = float(c)
        lex.build()
        return lex
