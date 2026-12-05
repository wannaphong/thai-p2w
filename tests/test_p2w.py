"""Unit tests for thai_p2w_ngram."""

import tempfile
import unittest
from pathlib import Path

from thai_p2w_ngram import NgramLM, PronunciationLexicon, ThaiP2WModel


class TestThaiP2WNgram(unittest.TestCase):
    def _build_toy_model(self, smoothing: str = "kneser_ney") -> ThaiP2WModel:
        model = ThaiP2WModel(order=3, smoothing=smoothing, min_count=1)
        entries = [
            ("ธรรมชาติ", "ทำ-มะ-ชาด"),
            ("อากาศ", "อา-กาด"),
            ("ดี", "ดี"),
            ("มาก", "มาก"),
            ("ชาติ", "ชาด"),
            ("ชาด", "ชาด"),
            ("ทำ", "ทำ"),
            ("มะ", "มะ"),
            ("อา", "อา"),
            ("กาด", "กาด"),
            ("การ", "กาน"),
            ("กาน", "กาน"),
            ("กาล", "กาน"),
            ("ทำงาน", "ทำ-งาน"),
            ("ผู้ชาย", "พู่-ชาย"),
            ("ผู้หญิง", "พู่-หฺยิง"),
            ("พู่", "พู่"),
            ("ชาย", "ชาย"),
            ("คือ", "คือ"),
            ("ตระหนัก", "ตฺระ-หฺนัก"),
            ("วัน", "วัน"),
            ("นี้", "นี้"),
            ("สวย", "สวย"),
        ]
        model.lexicon.add_pairs(entries)

        corpus = [
            ["ธรรมชาติ", "อากาศ", "ดี", "มาก"],
            ["ธรรมชาติ", "สวย", "มาก"],
            ["วัน", "นี้", "อากาศ", "ดี", "มาก"],
            ["การ", "ทำงาน", "ดี", "มาก"],
            ["ผู้ชาย", "ตระหนัก", "ดี"],
            ["ผู้หญิง", "ตระหนัก", "ดี"],
        ] * 5
        model.train(corpus)
        return model

    def test_exact_user_example_kneser_ney(self):
        model = self._build_toy_model("kneser_ney")
        # Both canonical (ชาด) and orthographic variant (ชาติ) should decode cleanly
        self.assertEqual(
            model.convert("ทำ มะ ชาด อา กาด ดี มาก"),
            "ธรรมชาติอากาศดีมาก",
        )
        self.assertEqual(
            model.convert("ทำ มะ ชาติ อา กาด ดี มาก"),
            "ธรรมชาติอากาศดีมาก",
        )
        self.assertEqual(
            model.convert("ทำ-มะ-ชาด อา-กาด ดี มาก"),
            "ธรรมชาติอากาศดีมาก",
        )

    def test_exact_user_example_stupid_backoff(self):
        model = self._build_toy_model("stupid_backoff")
        self.assertEqual(
            model.convert("ทำ มะ ชาติ อา กาด ดี มาก"),
            "ธรรมชาติอากาศดีมาก",
        )

    def test_phinthu_and_homophones(self):
        model = self._build_toy_model("kneser_ney")
        self.assertEqual(
            model.convert("พู่ หฺยิง ตฺระ หฺนัก ดี"),
            "ผู้หญิงตระหนักดี",
        )
        self.assertEqual(
            model.convert("กาน ทำ งาน ดี มาก"),
            "การทำงานดีมาก",
        )

    def test_oov_passthrough(self):
        model = self._build_toy_model("kneser_ney")
        out = model.convert("ทำ มะ ชาด โบ๊ะบ๊ะ ดี มาก")
        self.assertIn("ธรรมชาติ", out)
        self.assertIn("โบ๊ะบ๊ะ", out)
        self.assertIn("ดีมาก", out)

    def test_nbest_and_alignment(self):
        model = self._build_toy_model("kneser_ney")
        hyps = model.convert_nbest("ทำ มะ ชาติ อา กาด ดี มาก", top_k=3)
        self.assertGreaterEqual(len(hyps), 1)
        self.assertEqual(hyps[0].text, "ธรรมชาติอากาศดีมาก")
        self.assertEqual(hyps[0].words, ["ธรรมชาติ", "อากาศ", "ดี", "มาก"])
        self.assertEqual(hyps[0].alignment[0][0], "ธรรมชาติ")

    def test_save_load_and_arpa_roundtrip(self):
        model = self._build_toy_model("kneser_ney")
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "p2w.pkl.gz"
            arpa_path = Path(tmp) / "lm.arpa"

            model.save(model_path)
            loaded = ThaiP2WModel.load(model_path)
            self.assertEqual(
                loaded.convert("ทำ มะ ชาติ อา กาด ดี มาก"),
                "ธรรมชาติอากาศดีมาก",
            )

            model.export_arpa(arpa_path)
            lm_from_arpa = NgramLM.from_arpa(arpa_path)
            orig_score = model.lm.score_sentence(["ธรรมชาติ", "อากาศ", "ดี", "มาก"])
            arpa_score = lm_from_arpa.score_sentence(["ธรรมชาติ", "อากาศ", "ดี", "มาก"])
            self.assertAlmostEqual(orig_score, arpa_score, places=3)

    def test_evaluate(self):
        model = self._build_toy_model("kneser_ney")
        metrics = model.evaluate(
            [
                ("ทำ มะ ชาติ อา กาด ดี มาก", "ธรรมชาติอากาศดีมาก"),
                ("พู่ หฺยิง ตฺระ หฺนัก ดี", "ผู้หญิงตระหนักดี"),
            ]
        )
        self.assertEqual(metrics["cer"], 0.0)
        self.assertEqual(metrics["exact_match"], 1.0)


if __name__ == "__main__":
    unittest.main()
