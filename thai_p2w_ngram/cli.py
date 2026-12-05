"""Command-line interface for thai-p2w-ngram."""

import argparse
import sys
import time
from typing import List

from .data import iter_paired_jsonl, iter_parallel_pairs, iter_text_corpus
from .model import ThaiP2WModel


def cmd_train(args: argparse.Namespace) -> None:
    t0 = time.time()
    model = ThaiP2WModel(
        order=args.order,
        smoothing=args.smoothing,
        min_count=args.min_count,
        min_unigram_count=args.min_unigram_count,
        max_syllables=args.max_syllables,
        beam_size=args.beam_size,
        lm_weight=args.lm_weight,
        lex_weight=args.lex_weight,
        word_penalty=args.word_penalty,
    )

    # Load pronunciation dictionaries
    for dict_path in args.dict:
        n = model.lexicon.load_tsv(dict_path, weight=1.0)
        print(f"Loaded {n:,} entries from dictionary: {dict_path}")

    for custom_path in args.custom_dict:
        n = model.lexicon.load_tsv(custom_path, weight=5.0, override=True)
        print(f"Loaded {n:,} overrides from custom dict: {custom_path}")

    for json_path in args.json_dict:
        n = model.lexicon.load_json(json_path, weight=1.0)
        print(f"Loaded {n:,} entries from JSON dict: {json_path}")

    # Stream training corpus
    def _all_sentences():
        for corpus_path in args.corpus:
            yield from iter_text_corpus(
                corpus_path,
                fmt=args.format,
                text_key=args.text_key,
                text_col=args.text_col,
                tokenizer_engine=args.tokenizer,
                max_lines=args.max_lines,
            )

    print(
        f"Training {args.order}-gram LM (smoothing={args.smoothing}, "
        f"min_count={args.min_count}, tokenizer={args.tokenizer})..."
    )
    model.train(_all_sentences())

    print(
        f"Trained on {model.lm.num_sentences:,} sentences ({model.lm.total_tokens:,} tokens) | "
        f"Vocab: {len(model.lm.vocab):,} | Lexicon: {model.lexicon.num_words:,} words / "
        f"{model.lexicon.num_pronunciations:,} pronunciations"
    )
    for k in range(1, model.lm.order + 1):
        print(f"  {k}-grams: {len(model.lm.probs[k]):,}")

    model.save(args.output)
    print(f"Saved model to {args.output} in {time.time() - t0:.1f}s")

    if args.export_arpa:
        model.export_arpa(args.export_arpa)
        print(f"Exported ARPA LM to {args.export_arpa}")


def cmd_predict(args: argparse.Namespace) -> None:
    model = ThaiP2WModel.load(args.model)
    if args.beam_size is not None:
        model.decoder.beam_size = args.beam_size
    if args.word_penalty is not None:
        model.decoder.word_penalty = args.word_penalty

    inputs: List[str] = list(args.text)
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            inputs.extend(line.strip() for line in f if line.strip())

    if not inputs:
        # Interactive stdin mode
        print("Interactive mode (enter คำอ่าน, Ctrl+D to quit):", file=sys.stderr)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            _print_prediction(model, line, args.top_k, args.join_char, args.show_alignment)
        return

    for pron in inputs:
        _print_prediction(model, pron, args.top_k, args.join_char, args.show_alignment)


def _print_prediction(
    model: ThaiP2WModel,
    pron: str,
    top_k: int,
    join_char: str,
    show_alignment: bool,
) -> None:
    hyps = model.convert_nbest(pron, top_k=top_k, join_char=join_char)
    if top_k == 1 and not show_alignment:
        print(hyps[0].text if hyps else "")
        return
    print(f"Input: {pron}")
    for idx, h in enumerate(hyps, 1):
        print(f"  [{idx}] {h.text}  (score={h.score:.3f})")
        if show_alignment:
            align_str = " | ".join(f"{w}<-{'-'.join(s)}" for w, s in h.alignment)
            print(f"      align: {align_str}")


def cmd_eval(args: argparse.Namespace) -> None:
    model = ThaiP2WModel.load(args.model)
    if args.beam_size is not None:
        model.decoder.beam_size = args.beam_size

    if args.phoneme_jsonl and args.text_jsonl:
        pairs = list(
            iter_paired_jsonl(
                args.phoneme_jsonl,
                args.text_jsonl,
                join_key=args.join_key,
                text_key=args.text_key,
                max_lines=args.max_samples,
            )
        )
    elif args.eval_file:
        pairs = list(
            iter_parallel_pairs(
                args.eval_file,
                max_lines=args.max_samples,
            )
        )
    else:
        raise SystemExit("Provide either --eval-file OR both --phoneme-jsonl and --text-jsonl.")

    t0 = time.time()
    metrics = model.evaluate(pairs)
    elapsed = time.time() - t0
    print(f"Evaluated {metrics['num_samples']:,} utterances in {elapsed:.1f}s")
    print(f"  CER:         {metrics['cer'] * 100:.2f}%")
    print(f"  Exact Match: {metrics['exact_match'] * 100:.2f}%")

    if args.show_samples > 0:
        print("\nSample predictions:")
        for pron, ref in pairs[: args.show_samples]:
            hyp = model.convert(pron)
            print(f"  PRON: {pron}")
            print(f"  REF:  {ref}")
            print(f"  HYP:  {hyp}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thai-p2w",
        description="Thai Pronunciation-to-Word (คำอ่าน -> คำไทย) N-gram Model CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train a Thai P2W N-gram model")
    p_train.add_argument("--corpus", nargs="+", required=True, help="Training text files (.txt/.jsonl/.tsv/.csv)")
    p_train.add_argument("--dict", nargs="+", required=True, help="TSV pronunciation dictionary files (word<TAB>pron)")
    p_train.add_argument("--custom-dict", nargs="*", default=[], help="High-priority custom TSV override files")
    p_train.add_argument("--json-dict", nargs="*", default=[], help="Optional JSON {word: pron} cache files")
    p_train.add_argument("--output", "-o", required=True, help="Output model path (e.g. model.pkl.gz)")
    p_train.add_argument("--export-arpa", default=None, help="Optional path to export ARPA language model")
    p_train.add_argument("--order", type=int, default=3, help="N-gram order (default: 3)")
    p_train.add_argument(
        "--smoothing",
        choices=["kneser_ney", "stupid_backoff"],
        default="kneser_ney",
        help="Smoothing algorithm (default: kneser_ney)",
    )
    p_train.add_argument("--min-count", type=int, default=2, help="Min count for n-grams of order >= 2 (default: 2)")
    p_train.add_argument("--min-unigram-count", type=int, default=1, help="Min count for unigrams (default: 1)")
    p_train.add_argument("--max-syllables", type=int, default=12, help="Max syllables per word (default: 12)")
    p_train.add_argument("--beam-size", type=int, default=32, help="Default beam width (default: 32)")
    p_train.add_argument("--lm-weight", type=float, default=1.0, help="LM score weight (default: 1.0)")
    p_train.add_argument("--lex-weight", type=float, default=1.0, help="Lexicon emission weight (default: 1.0)")
    p_train.add_argument("--word-penalty", type=float, default=0.0, help="Per-word penalty (default: 0.0)")
    p_train.add_argument("--format", default="auto", choices=["auto", "txt", "jsonl", "tsv", "csv"])
    p_train.add_argument("--text-key", default="text", help="JSON key for text (default: text)")
    p_train.add_argument("--text-col", type=int, default=0, help="Column index for TSV/CSV text (default: 0)")
    p_train.add_argument("--tokenizer", default="newmm", help="Word tokenizer engine (default: newmm, or whitespace)")
    p_train.add_argument("--max-lines", type=int, default=None, help="Limit sentences read per corpus file")
    p_train.set_defaults(func=cmd_train)

    # predict
    p_pred = sub.add_parser("predict", help="Convert คำอ่าน to Thai text")
    p_pred.add_argument("--model", "-m", required=True, help="Trained model path (.pkl.gz)")
    p_pred.add_argument("text", nargs="*", help="Pronunciation strings to convert")
    p_pred.add_argument("--input-file", "-i", default=None, help="File with one pronunciation string per line")
    p_pred.add_argument("--top-k", type=int, default=1, help="Number of N-best hypotheses (default: 1)")
    p_pred.add_argument("--join-char", default="", help="String used to join decoded words (default: '')")
    p_pred.add_argument("--beam-size", type=int, default=None, help="Override beam size")
    p_pred.add_argument("--word-penalty", type=float, default=None, help="Override word penalty")
    p_pred.add_argument("--show-alignment", action="store_true", help="Print word-to-syllable alignment")
    p_pred.set_defaults(func=cmd_predict)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate model CER and Exact Match on test pairs")
    p_eval.add_argument("--model", "-m", required=True, help="Trained model path (.pkl.gz)")
    p_eval.add_argument("--eval-file", default=None, help="Parallel .tsv/.csv/.jsonl file (phoneme, text)")
    p_eval.add_argument("--phoneme-jsonl", default=None, help="Phoneme JSONL file to join with --text-jsonl")
    p_eval.add_argument("--text-jsonl", default=None, help="Reference Thai text JSONL file")
    p_eval.add_argument("--join-key", default="audio", help="Key used to pair --phoneme-jsonl and --text-jsonl")
    p_eval.add_argument("--text-key", default="text", help="Text field key in JSONL")
    p_eval.add_argument("--max-samples", type=int, default=None, help="Limit evaluation samples")
    p_eval.add_argument("--beam-size", type=int, default=None, help="Override beam size")
    p_eval.add_argument("--show-samples", type=int, default=5, help="Number of sample predictions to display")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv: List[str] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
