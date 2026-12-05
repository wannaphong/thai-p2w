"""High-level ThaiP2WModel combining NgramLM, PronunciationLexicon, and LatticeDecoder."""

import gzip
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .decoder import DecodeResult, LatticeDecoder
from .lexicon import PronunciationLexicon
from .lm import NgramLM


def _levenshtein(a: Sequence, b: Sequence) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


class ThaiP2WModel:
    """End-to-end Thai Pronunciation-to-Word (คำอ่าน → คำไทย) N-gram Model.

    Example
    -------
    >>> model = ThaiP2WModel(order=3, smoothing="kneser_ney")
    >>> model.lexicon.load_tsv("data.csv")
    >>> model.train(tokenized_sentences)
    >>> model.convert("ทำ มะ ชาติ อา กาด ดี มาก")
    'ธรรมชาติอากาศดีมาก'
    """

    def __init__(
        self,
        order: int = 3,
        smoothing: str = "kneser_ney",
        min_count: int = 1,
        min_unigram_count: int = 1,
        max_syllables: int = 12,
        beam_size: int = 32,
        lm_weight: float = 1.0,
        lex_weight: float = 1.0,
        word_penalty: float = 0.0,
        oov_penalty: float = -6.0,
    ) -> None:
        self.lm = NgramLM(
            order=order,
            smoothing=smoothing,
            min_count=min_count,
            min_unigram_count=min_unigram_count,
        )
        self.lexicon = PronunciationLexicon(max_syllables=max_syllables)
        self.decoder = LatticeDecoder(
            lm=self.lm,
            lexicon=self.lexicon,
            beam_size=beam_size,
            lm_weight=lm_weight,
            lex_weight=lex_weight,
            word_penalty=word_penalty,
            oov_penalty=oov_penalty,
        )

    def train(self, sentences: Iterable[Sequence[str]]) -> "ThaiP2WModel":
        """Train the word-level N-gram LM on tokenized Thai sentences and build the lexicon."""
        self.lm.fit(sentences)
        self.lexicon.build()
        return self

    def convert(
        self,
        pronunciation: str,
        join_char: str = "",
    ) -> str:
        """Convert a Thai pronunciation string (คำอ่าน) into Thai text."""
        results = self.decoder.decode(pronunciation, top_k=1, join_char=join_char)
        return results[0].text if results else ""

    def convert_nbest(
        self,
        pronunciation: str,
        top_k: int = 5,
        join_char: str = "",
    ) -> List[DecodeResult]:
        """Return the top-K decoded hypotheses with scores and syllable alignments."""
        return self.decoder.decode(pronunciation, top_k=top_k, join_char=join_char)

    def evaluate(
        self,
        pairs: Iterable[Tuple[str, str]],
        ignore_spaces: bool = True,
    ) -> Dict[str, float]:
        """Evaluate Character Error Rate (CER) and Exact Match Accuracy on `(pron, ref_text)` pairs."""
        total_chars = 0
        total_edits = 0
        exact_matches = 0
        num_samples = 0

        for pron, ref in pairs:
            hyp = self.convert(pron, join_char="")
            ref_cmp = ref.replace(" ", "") if ignore_spaces else ref
            hyp_cmp = hyp.replace(" ", "") if ignore_spaces else hyp
            if not ref_cmp:
                continue
            edits = _levenshtein(ref_cmp, hyp_cmp)
            total_edits += edits
            total_chars += len(ref_cmp)
            if ref_cmp == hyp_cmp:
                exact_matches += 1
            num_samples += 1

        cer = (total_edits / total_chars) if total_chars > 0 else 0.0
        exact = (exact_matches / num_samples) if num_samples > 0 else 0.0
        return {
            "num_samples": num_samples,
            "cer": cer,
            "exact_match": exact,
            "total_edits": total_edits,
            "total_chars": total_chars,
        }

    def export_arpa(self, path: Union[str, Path]) -> None:
        """Export the N-gram language model to standard ARPA format."""
        self.lm.export_arpa(path)

    def save(self, path: Union[str, Path]) -> None:
        """Save the full model (N-gram LM + Lexicon + decoder config) to a compressed file."""
        payload = {
            "version": "0.1.0",
            "lm": self.lm.to_state(),
            "lexicon": self.lexicon.to_state(),
            "decoder": {
                "beam_size": self.decoder.beam_size,
                "max_candidates": self.decoder.max_candidates,
                "lm_weight": self.decoder.lm_weight,
                "lex_weight": self.decoder.lex_weight,
                "word_penalty": self.decoder.word_penalty,
                "oov_penalty": self.decoder.oov_penalty,
                "allow_canonicalize": self.decoder.allow_canonicalize,
            },
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ThaiP2WModel":
        """Load a saved ThaiP2WModel from disk."""
        with gzip.open(path, "rb") as f:
            payload = pickle.load(f)

        lm = NgramLM.from_state(payload["lm"])
        lexicon = PronunciationLexicon.from_state(payload["lexicon"])
        dec_cfg = payload.get("decoder", {})

        model = cls.__new__(cls)
        model.lm = lm
        model.lexicon = lexicon
        model.decoder = LatticeDecoder(
            lm=lm,
            lexicon=lexicon,
            beam_size=dec_cfg.get("beam_size", 32),
            max_candidates=dec_cfg.get("max_candidates", 24),
            lm_weight=dec_cfg.get("lm_weight", 1.0),
            lex_weight=dec_cfg.get("lex_weight", 1.0),
            word_penalty=dec_cfg.get("word_penalty", 0.0),
            oov_penalty=dec_cfg.get("oov_penalty", -6.0),
            allow_canonicalize=dec_cfg.get("allow_canonicalize", True),
        )
        return model
