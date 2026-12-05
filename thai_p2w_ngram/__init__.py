"""Thai Pronunciation-to-Word (P2W / คำอ่าน → คำไทย) N-gram Language Model."""

from .decoder import DecodeResult, LatticeDecoder
from .lexicon import PronunciationLexicon
from .lm import NgramLM
from .model import ThaiP2WModel
from .normalize import (
    normalize_pronunciation_key,
    split_syllables,
    strip_phinthu,
)

__all__ = [
    "ThaiP2WModel",
    "NgramLM",
    "PronunciationLexicon",
    "LatticeDecoder",
    "DecodeResult",
    "split_syllables",
    "strip_phinthu",
    "normalize_pronunciation_key",
]

__version__ = "0.1.0"
