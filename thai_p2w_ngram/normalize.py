"""Text and Thai pronunciation (คำอ่าน) normalization utilities."""

import re
from typing import Dict, List, Optional, Tuple

PHINTHU = "\u0e3a"  # ฺ
MULTI_SPACE_RE = re.compile(r"\s+")
HYPHEN_RE = re.compile(r"[-–—]+")
THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")


def strip_phinthu(text: str) -> str:
    """Remove Thai phinthu (ฺ U+0E3A) marks from pronunciation strings."""
    return text.replace(PHINTHU, "")


def clean_thai_text(text: str) -> str:
    """Normalize Thai text spacing and SARA AM composition."""
    if not text:
        return ""
    text = text.replace("ํา", "ำ")
    return MULTI_SPACE_RE.sub(" ", text).strip()


def split_syllables(pronunciation: str, remove_phinthu: bool = False) -> List[str]:
    """Split a pronunciation string (space- or hyphen-separated) into syllables.

    Examples:
        "ทำ มะ ชาติ อา กาด ดี มาก" -> ["ทำ", "มะ", "ชาติ", "อา", "กาด", "ดี", "มาก"]
        "ทำ-มะ-ชาด อา-กาด"        -> ["ทำ", "มะ", "ชาด", "อา", "กาด"]
    """
    if not pronunciation:
        return []
    text = pronunciation.replace("ํา", "ำ")
    if remove_phinthu:
        text = strip_phinthu(text)
    text = HYPHEN_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if not text:
        return []
    return text.split(" ")


def normalize_pronunciation_key(
    syllables: Tuple[str, ...],
    remove_phinthu: bool = True,
) -> Tuple[str, ...]:
    """Create a canonical lookup key for a tuple of syllables."""
    if remove_phinthu:
        return tuple(strip_phinthu(s) for s in syllables)
    return tuple(syllables)


def canonicalize_syllable(
    syllable: str,
    word_to_pron: Optional[Dict[str, Tuple[str, ...]]] = None,
) -> Tuple[str, ...]:
    """Map an orthographic syllable (e.g. 'ชาติ') to its canonical reading ('ชาด',).

    If the syllable is already a standard reading or not in word_to_pron,
    returns (syllable,) unchanged.
    """
    if not word_to_pron:
        return (syllable,)
    clean = strip_phinthu(syllable)
    pron = word_to_pron.get(clean)
    if pron is not None and len(pron) == 1:
        return pron
    return (clean,)
