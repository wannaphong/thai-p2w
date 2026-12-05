"""Word-level N-gram Language Model with Kneser-Ney and Stupid Backoff smoothing.

Supports standard ARPA export/import so trained models can be used directly
in pure Python or loaded into KenLM / SRILM / Kaldi.
"""

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"
LOG10_E = math.log10(math.e)
LN_10 = math.log(10.0)


class NgramLM:
    """Word-level N-gram Language Model.

    Parameters
    ----------
    order : int
        Maximum n-gram order (e.g. 3 for trigram, 4 for 4-gram).
    smoothing : str
        Either ``"kneser_ney"`` (interpolated Kneser-Ney, default) or
        ``"stupid_backoff"`` (fast, scalable for very large corpora).
    min_count : int
        Minimum count threshold for n-grams of order >= 2.
    min_unigram_count : int
        Minimum count threshold for unigrams (words below this map to `<unk>`).
    backoff_alpha : float
        Backoff multiplier for Stupid Backoff (default 0.4).
    """

    def __init__(
        self,
        order: int = 3,
        smoothing: str = "kneser_ney",
        min_count: int = 1,
        min_unigram_count: int = 1,
        backoff_alpha: float = 0.4,
    ) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        if smoothing not in ("kneser_ney", "stupid_backoff"):
            raise ValueError(f"Unsupported smoothing: {smoothing}")

        self.order = order
        self.smoothing = smoothing
        self.min_count = min_count
        self.min_unigram_count = min_unigram_count
        self.backoff_alpha = backoff_alpha

        # Natural-log probabilities: probs[k][ngram_tuple] = ln P(w_k | w_1..w_{k-1})
        self.probs: Dict[int, Dict[Tuple[str, ...], float]] = {
            k: {} for k in range(1, order + 1)
        }
        # Natural-log backoff weights: bow[k][context_tuple] = ln bow(context)
        self.bow: Dict[int, Dict[Tuple[str, ...], float]] = {
            k: {} for k in range(1, order)
        }
        self.vocab: set = set()
        self.unk_log_prob: float = -15.0
        self.total_tokens: int = 0
        self.num_sentences: int = 0

    def fit(self, sentences: Iterable[Sequence[str]]) -> "NgramLM":
        """Train the N-gram language model from an iterable of tokenized sentences."""
        raw_counts: Dict[int, Counter] = {k: Counter() for k in range(1, self.order + 1)}
        num_sentences = 0
        total_tokens = 0

        for sent in sentences:
            words = [w for w in sent if w]
            if not words:
                continue
            num_sentences += 1
            total_tokens += len(words)
            padded = [BOS] * (self.order - 1) + words + [EOS]
            n_pad = len(padded)

            # Unigrams: count actual words + EOS (and BOS once per sentence for context)
            for w in words:
                raw_counts[1][(w,)] += 1
            raw_counts[1][(EOS,)] += 1
            raw_counts[1][(BOS,)] += 1

            # Higher-order n-grams
            for k in range(2, self.order + 1):
                start_idx = self.order - k
                for i in range(start_idx, n_pad - k + 1):
                    raw_counts[k][tuple(padded[i : i + k])] += 1

        self.num_sentences = num_sentences
        self.total_tokens = total_tokens

        if num_sentences == 0:
            raise ValueError("Cannot train NgramLM on an empty corpus.")

        # Apply unigram pruning -> map rare words to <unk>
        if self.min_unigram_count > 1:
            kept_vocab = {
                ng[0]
                for ng, c in raw_counts[1].items()
                if c >= self.min_unigram_count or ng[0] in (BOS, EOS)
            }
            kept_vocab.add(UNK)
            new_counts: Dict[int, Counter] = {k: Counter() for k in range(1, self.order + 1)}
            for k in range(1, self.order + 1):
                for ng, c in raw_counts[k].items():
                    mapped = tuple(w if w in kept_vocab else UNK for w in ng)
                    new_counts[k][mapped] += c
            raw_counts = new_counts

        # Apply higher-order min_count pruning
        if self.min_count > 1:
            for k in range(2, self.order + 1):
                raw_counts[k] = Counter(
                    {ng: c for ng, c in raw_counts[k].items() if c >= self.min_count}
                )

        self.vocab = {ng[0] for ng in raw_counts[1].keys()}
        self.vocab.add(UNK)

        if self.smoothing == "kneser_ney":
            self._fit_kneser_ney(raw_counts)
        else:
            self._fit_stupid_backoff(raw_counts)

        return self

    def _compute_discount(self, counts: Counter) -> float:
        """Ney et al. (1994) closed-form absolute discount D = n1 / (n1 + 2 * n2)."""
        n1 = sum(1 for c in counts.values() if c == 1)
        n2 = sum(1 for c in counts.values() if c == 2)
        if n1 == 0 or (n1 + 2 * n2) == 0:
            return 0.75
        d = n1 / (n1 + 2.0 * n2)
        return min(max(d, 0.1), 0.95)

    def _fit_kneser_ney(self, raw_counts: Dict[int, Counter]) -> None:
        """Fit Interpolated Kneser-Ney probabilities and backoff weights."""
        # For orders < max_order, Kneser-Ney uses continuation counts N_{1+}(*, ng)
        # For max_order, it uses raw counts.
        self.probs = {k: {} for k in range(1, self.order + 1)}
        self.bow = {k: {} for k in range(1, self.order)}

        # Compute effective counts per order
        eff_counts: Dict[int, Dict[Tuple[str, ...], float]] = {}
        eff_counts[self.order] = {ng: float(c) for ng, c in raw_counts[self.order].items()}

        # Build continuation counts bottom-up from order k+1 -> order k
        for k in range(self.order - 1, 0, -1):
            cont: Counter = Counter()
            for ng in raw_counts[k + 1].keys():
                cont[ng[1:]] += 1
            # Ensure every observed k-gram has at least count 1
            eff: Dict[Tuple[str, ...], float] = {}
            for ng, c in raw_counts[k].items():
                eff[ng] = float(cont.get(ng, 0) or 1)
            eff_counts[k] = eff

        # Order 1 (unigram) probabilities with smoothing mass for <unk>
        u_counts = eff_counts[1]
        total_u = sum(c for ng, c in u_counts.items() if ng[0] != BOS)
        vocab_size = max(len(self.vocab), 1)
        # Reserve a small probability mass for <unk>
        unk_mass = 1.0 / (total_u + vocab_size)
        scale = 1.0 - unk_mass
        for ng, c in u_counts.items():
            if ng[0] == BOS:
                self.probs[1][ng] = -99.0  # BOS never predicted
            else:
                p = scale * (c / total_u)
                self.probs[1][ng] = math.log(max(p, 1e-12))

        self.unk_log_prob = math.log(max(unk_mass, 1e-12))
        self.probs[1][(UNK,)] = self.unk_log_prob

        # Higher orders k = 2..order
        for k in range(2, self.order + 1):
            d = self._compute_discount(raw_counts[k])
            # Group by context h = ng[:-1]
            ctx_total: Dict[Tuple[str, ...], float] = defaultdict(float)
            ctx_unique: Dict[Tuple[str, ...], int] = defaultdict(int)
            for ng, c in eff_counts[k].items():
                h = ng[:-1]
                ctx_total[h] += c
                ctx_unique[h] += 1

            # Backoff weight lambda(h) = (D * N_{1+}(h, *)) / sum_w c(h, w)
            for h, tot in ctx_total.items():
                lam = (d * ctx_unique[h]) / tot
                lam = min(max(lam, 1e-12), 1.0 - 1e-9)
                self.bow[k - 1][h] = math.log(lam)

            # Interpolated probability: P_KN(w|h) = max(c(h,w) - D, 0)/c(h) + lambda(h) * P_KN(w|h')
            for ng, c in eff_counts[k].items():
                h = ng[:-1]
                tot = ctx_total[h]
                lam = math.exp(self.bow[k - 1][h])
                lower_p = math.exp(self._raw_log_prob(ng[-1], h[1:], k - 1))
                p = max(c - d, 0.0) / tot + lam * lower_p
                self.probs[k][ng] = math.log(max(p, 1e-12))

    def _fit_stupid_backoff(self, raw_counts: Dict[int, Counter]) -> None:
        """Fit Stupid Backoff scores (fast, scalable for multi-million corpora)."""
        self.probs = {k: {} for k in range(1, self.order + 1)}
        self.bow = {k: {} for k in range(1, self.order)}
        log_alpha = math.log(self.backoff_alpha)

        u_counts = raw_counts[1]
        total_u = sum(c for ng, c in u_counts.items() if ng[0] != BOS)
        vocab_size = max(len(self.vocab), 1)
        unk_p = 1.0 / (total_u + vocab_size)

        for ng, c in u_counts.items():
            if ng[0] == BOS:
                self.probs[1][ng] = -99.0
            else:
                self.probs[1][ng] = math.log(c / (total_u + vocab_size))

        self.unk_log_prob = math.log(max(unk_p, 1e-12))
        self.probs[1][(UNK,)] = self.unk_log_prob

        for k in range(2, self.order + 1):
            ctx_total: Dict[Tuple[str, ...], int] = defaultdict(int)
            for ng, c in raw_counts[k].items():
                ctx_total[ng[:-1]] += c

            for h in ctx_total:
                self.bow[k - 1][h] = log_alpha

            for ng, c in raw_counts[k].items():
                h = ng[:-1]
                self.probs[k][ng] = math.log(c / ctx_total[h])

    def _raw_log_prob(self, word: str, history: Tuple[str, ...], max_k: int) -> float:
        """Recursive backoff log-probability lookup up to order `max_k`."""
        k = min(len(history) + 1, max_k)
        h = history[-(k - 1) :] if k > 1 else ()

        while k >= 1:
            ng = h + (word,)
            p = self.probs[k].get(ng)
            if p is not None:
                return p
            if k == 1:
                return self.unk_log_prob
            # Back off from order k to k-1
            bw = self.bow[k - 1].get(h, 0.0)
            k -= 1
            h = h[1:]
            return bw + self._raw_log_prob(word, h, k)
        return self.unk_log_prob

    def log_prob(self, word: str, history: Tuple[str, ...] = ()) -> float:
        """Return natural log-probability ln P(word | history)."""
        w = word if word in self.vocab else UNK
        if self.order == 1 or not history:
            return self.probs[1].get((w,), self.unk_log_prob)
        h = history[-(self.order - 1) :]
        return self._raw_log_prob(w, h, self.order)

    def score_sentence(self, words: Sequence[str], bos: bool = True, eos: bool = True) -> float:
        """Return total natural log-probability of a word sequence."""
        history: Tuple[str, ...] = (BOS,) * (self.order - 1) if bos else ()
        total = 0.0
        for w in words:
            total += self.log_prob(w, history)
            if self.order > 1:
                history = (history + (w,))[-(self.order - 1) :]
        if eos:
            total += self.log_prob(EOS, history)
        return total

    def perplexity(self, sentences: Iterable[Sequence[str]]) -> float:
        """Compute corpus perplexity over an iterable of tokenized sentences."""
        total_log_prob = 0.0
        total_events = 0
        for sent in sentences:
            words = [w for w in sent if w]
            if not words:
                continue
            total_log_prob += self.score_sentence(words, bos=True, eos=True)
            total_events += len(words) + 1  # words + EOS
        if total_events == 0:
            return float("inf")
        return math.exp(-total_log_prob / total_events)

    def export_arpa(self, path: Union[str, Path]) -> None:
        """Export the language model in standard ARPA format (base-10 log probs)."""
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\\data\\\n")
            for k in range(1, self.order + 1):
                f.write(f"ngram {k}={len(self.probs[k])}\n")
            f.write("\n")

            for k in range(1, self.order + 1):
                f.write(f"\\{k}-grams:\n")
                bow_table = self.bow.get(k, {})
                for ng, ln_p in self.probs[k].items():
                    log10_p = ln_p * LOG10_E
                    ng_str = " ".join(ng)
                    if k < self.order and ng in bow_table:
                        log10_bw = bow_table[ng] * LOG10_E
                        f.write(f"{log10_p:.6f}\t{ng_str}\t{log10_bw:.6f}\n")
                    else:
                        f.write(f"{log10_p:.6f}\t{ng_str}\n")
                f.write("\n")
            f.write("\\end\\\n")

    @classmethod
    def from_arpa(cls, path: Union[str, Path]) -> "NgramLM":
        """Load an N-gram language model from a standard ARPA file."""
        probs: Dict[int, Dict[Tuple[str, ...], float]] = {}
        bow: Dict[int, Dict[Tuple[str, ...], float]] = {}
        current_k = 0
        max_k = 0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("\\") and line.endswith("-grams:"):
                    current_k = int(line[1:].split("-")[0])
                    max_k = max(max_k, current_k)
                    probs.setdefault(current_k, {})
                    bow.setdefault(current_k, {})
                    continue
                if line.startswith("\\end\\"):
                    break
                if current_k == 0 or line.startswith("\\") or line.startswith("ngram "):
                    continue

                parts = line.split("\t")
                if len(parts) < 2:
                    tokens = line.split()
                    if len(tokens) < current_k + 1:
                        continue
                    log10_p = float(tokens[0])
                    ng = tuple(tokens[1 : 1 + current_k])
                    probs[current_k][ng] = log10_p * LN_10
                    if len(tokens) > 1 + current_k:
                        bow[current_k][ng] = float(tokens[1 + current_k]) * LN_10
                else:
                    log10_p = float(parts[0])
                    ng = tuple(parts[1].split(" "))
                    probs[current_k][ng] = log10_p * LN_10
                    if len(parts) >= 3:
                        bow[current_k][ng] = float(parts[2]) * LN_10

        lm = cls(order=max(max_k, 1))
        lm.probs = {k: probs.get(k, {}) for k in range(1, lm.order + 1)}
        lm.bow = {k: bow.get(k, {}) for k in range(1, lm.order)}
        lm.vocab = {ng[0] for ng in lm.probs[1].keys()}
        lm.vocab.add(UNK)
        lm.unk_log_prob = lm.probs[1].get((UNK,), -15.0)
        return lm

    def to_state(self) -> dict:
        """Serialize model state to a Python dict."""
        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "min_count": self.min_count,
            "min_unigram_count": self.min_unigram_count,
            "backoff_alpha": self.backoff_alpha,
            "probs": self.probs,
            "bow": self.bow,
            "unk_log_prob": self.unk_log_prob,
            "total_tokens": self.total_tokens,
            "num_sentences": self.num_sentences,
        }

    @classmethod
    def from_state(cls, state: dict) -> "NgramLM":
        """Restore model from serialized state."""
        lm = cls(
            order=state["order"],
            smoothing=state.get("smoothing", "kneser_ney"),
            min_count=state.get("min_count", 1),
            min_unigram_count=state.get("min_unigram_count", 1),
            backoff_alpha=state.get("backoff_alpha", 0.4),
        )
        lm.probs = state["probs"]
        lm.bow = state["bow"]
        lm.vocab = {ng[0] for ng in lm.probs[1].keys()}
        lm.vocab.add(UNK)
        lm.unk_log_prob = state.get("unk_log_prob", -15.0)
        lm.total_tokens = state.get("total_tokens", 0)
        lm.num_sentences = state.get("num_sentences", 0)
        return lm
