"""Exercise the scorer's one-based citation references without an API call."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_cite


class CitationBoundsTest(unittest.TestCase):
    def score(self, prediction, documents=("first", "last"), task="2wikimultihopqa"):
        context = [{"type": "text", "text": text} for text in documents]
        # HR predictions index the original sources, not the stitched context.
        item = {"context": [] if "hr" in task else context,
                "meta": {"original_context": context},
                "question": [], "model_predictions": prediction}
        state = SimpleNamespace(initialized=True, data_path="predictions.json",
                                at_most_citations=3, tokenizer=None)
        with patch.object(eval_cite, "_thread_local", state), \
             patch.object(eval_cite, "sent_tokenize", return_value=[prediction]), \
             patch.object(eval_cite, "_run_nli_autoais", return_value=1) as judge:
            result = eval_cite.compute_autoais_single_item((0, item), task)
        return tuple(result[key] for key in ("citation_prec", "citation_rec", "citation_f1")), judge

    def test_first_and_last_references_select_the_named_document(self):
        for citation, expected in ((1, "first"), (2, "last")):
            with self.subTest(citation=citation):
                scores, judge = self.score(f"Answer [{citation}].")
                self.assertEqual(scores, (1, 1, 1))
                self.assertEqual(judge.call_args.args[0], [{"type": "text", "text": f"Passage: {expected}\n"}])

    def test_reference_beyond_last_is_not_sent_to_judge(self):
        scores, judge = self.score("Answer [3].")
        self.assertEqual(scores, (0, 0, 0))
        judge.assert_not_called()

    def test_zero_is_not_a_reference_to_the_last_source(self):
        for prediction, task in (("Answer [0].", "2wikimultihopqa"),
                                 ("Answer [0][1].", "2wikimultihopqa"),
                                 ("Answer [0].", "2wikimultihopqa-hr-easy")):
            with self.subTest(prediction=prediction, task=task):
                scores, judge = self.score(prediction, task=task)
                self.assertEqual(scores, (0, 0, 0))
                judge.assert_not_called()

    def test_zero_in_an_empty_context_is_out_of_range(self):
        scores, judge = self.score("Answer [0].", documents=())
        self.assertEqual(scores, (0, 0, 0))
        judge.assert_not_called()
