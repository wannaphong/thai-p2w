"""Lattice Beam-Search / Viterbi Decoder for Thai Pronunciation-to-Word (P2W)."""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .lexicon import PronunciationLexicon
from .lm import BOS, EOS, NgramLM
from .normalize import split_syllables, strip_phinthu


@dataclass
class DecodeResult:
    """Single decoded hypothesis from the lattice decoder."""

    text: str
    words: List[str]
    score: float
    alignment: List[Tuple[str, Tuple[str, ...]]]


class LatticeDecoder:
    """Decodes Thai pronunciation syllables (คำอ่าน) into Thai words via beam search.

    Builds a syllable-span lattice (DAG) over the input syllables up to
    `lexicon.max_syllables`, scoring each path with:

        score = sum_k [ lm_weight * ln P_LM(w_k | h_k)
                      + lex_weight * ln P_lex(s_k | w_k)
                      + word_penalty ]
                + lm_weight * ln P_LM(</s> | h_final)
    """

    def __init__(
        self,
        lm: NgramLM,
        lexicon: PronunciationLexicon,
        beam_size: int = 32,
        max_candidates: int = 24,
        lm_weight: float = 1.0,
        lex_weight: float = 1.0,
        word_penalty: float = 0.0,
        oov_penalty: float = -6.0,
        allow_canonicalize: bool = True,
    ) -> None:
        self.lm = lm
        self.lexicon = lexicon
        self.beam_size = beam_size
        self.max_candidates = max_candidates
        self.lm_weight = lm_weight
        self.lex_weight = lex_weight
        self.word_penalty = word_penalty
        self.oov_penalty = oov_penalty
        self.allow_canonicalize = allow_canonicalize

    def _select_candidates(
        self,
        span: Tuple[str, ...],
        is_single: bool,
    ) -> List[Tuple[str, float]]:
        """Retrieve and prune candidate words for a syllable span."""
        cands = self.lexicon.lookup(span, allow_canonicalize=self.allow_canonicalize)
        if not cands:
            if is_single:
                # Graceful OOV fallback: keep the syllable (without phinthu)
                return [(strip_phinthu(span[0]), self.oov_penalty)]
            return []

        if len(cands) > self.max_candidates:
            # Rank by unigram LM prior + emission score
            lm_u = self.lm.probs[1]
            unk_lp = self.lm.unk_log_prob
            cands = sorted(
                cands,
                key=lambda item: self.lm_weight * lm_u.get((item[0],), unk_lp)
                + self.lex_weight * item[1],
                reverse=True,
            )[: self.max_candidates]
        return cands

    def decode_syllables(
        self,
        syllables: Sequence[str],
        top_k: int = 1,
        join_char: str = "",
    ) -> List[DecodeResult]:
        """Decode a sequence of syllables into top-K Thai word hypotheses."""
        syls = [s for s in syllables if s]
        n = len(syls)
        if n == 0:
            return [DecodeResult(text="", words=[], score=0.0, alignment=[])]

        self.lexicon.ensure_built()
        hist_len = max(self.lm.order - 1, 0)
        init_hist: Tuple[str, ...] = (BOS,) * hist_len
        max_span = min(self.lexicon.max_syllables, n)

        # Each beam entry: (score, history, words, alignment)
        BeamItem = Tuple[float, Tuple[str, ...], List[str], List[Tuple[str, Tuple[str, ...]]]]
        beams: List[List[BeamItem]] = [[] for _ in range(n + 1)]
        beams[0].append((0.0, init_hist, [], []))

        # Precompute span candidates for each (i, length)
        for i in range(n):
            active = beams[i]
            if not active:
                continue

            # Prune & recombine beam at position i
            if top_k == 1:
                best_by_hist: Dict[Tuple[str, ...], BeamItem] = {}
                for item in active:
                    h = item[1]
                    if h not in best_by_hist or item[0] > best_by_hist[h][0]:
                        best_by_hist[h] = item
                active = sorted(best_by_hist.values(), key=lambda x: x[0], reverse=True)[
                    : self.beam_size
                ]
            else:
                active = sorted(active, key=lambda x: x[0], reverse=True)[: self.beam_size]
            beams[i] = active

            upper = min(max_span, n - i)
            for span_len in range(1, upper + 1):
                span = tuple(syls[i : i + span_len])
                cands = self._select_candidates(span, is_single=(span_len == 1))
                if not cands:
                    continue

                next_pos = i + span_len
                next_beam = beams[next_pos]

                for score, hist, words, align in active:
                    for word, lex_lp in cands:
                        lm_lp = self.lm.log_prob(word, hist)
                        new_score = (
                            score
                            + self.lm_weight * lm_lp
                            + self.lex_weight * lex_lp
                            + self.word_penalty
                        )
                        new_hist = (hist + (word,))[-hist_len:] if hist_len > 0 else ()
                        next_beam.append(
                            (
                                new_score,
                                new_hist,
                                words + [word],
                                align + [(word, span)],
                            )
                        )

        # Finalize with EOS probability
        final_hyps: List[DecodeResult] = []
        for score, hist, words, align in beams[n]:
            eos_lp = self.lm.log_prob(EOS, hist)
            total_score = score + self.lm_weight * eos_lp
            final_hyps.append(
                DecodeResult(
                    text=join_char.join(words),
                    words=words,
                    score=total_score,
                    alignment=align,
                )
            )

        final_hyps.sort(key=lambda r: r.score, reverse=True)

        # Deduplicate identical word sequences in N-best output
        seen = set()
        unique: List[DecodeResult] = []
        for h in final_hyps:
            key = tuple(h.words)
            if key not in seen:
                seen.add(key)
                unique.append(h)
                if len(unique) >= top_k:
                    break

        return unique

    def decode(
        self,
        pronunciation: str,
        top_k: int = 1,
        join_char: str = "",
    ) -> List[DecodeResult]:
        """Decode a space- or hyphen-separated pronunciation string (คำอ่าน)."""
        syls = split_syllables(pronunciation, remove_phinthu=False)
        return self.decode_syllables(syls, top_k=top_k, join_char=join_char)
