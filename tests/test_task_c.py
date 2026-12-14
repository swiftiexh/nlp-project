import unittest
from unittest.mock import Mock, patch

from src.generation import build_context, generate_answer
from src.qa_eval import score_answer, score_prediction


class TaskC(unittest.TestCase):
    def test_scores(self):
        for answer, pred, kind, expected in [
            ("3", "3.0", "Integer", 1), ("62%", "0.62", "Float", 1),
            ("$10", "10", "Float", 1), ("10 miles", "10", "String", 0),
            ("hello","hella","String",.8), ("['a','b']", '["b","a"]', "List",1),
            (["a"], "[invalid]", "List", 0)]:
            with self.subTest(answer=answer):
                self.assertEqual(score_answer(answer, pred, kind), expected)

    def test_fenced_answer(self):
        client = Mock(return_value=' ```json\n["a"]\n``` ')
        result = generate_answer("?", {"context_text": "example"}, {}, client=client)
        self.assertEqual(result["prediction"], '["a"]')

    def test_budget(self):
        cfg = {"retrieval": {"context_budget_bge": 22}}
        hits = [dict(chunk=dict(chunk_id=i, pages=[4], retrieval_text=t, text="hidden"))
                for i,t in enumerate(["a"*30,"ok","x"])]
        ctx = build_context(hits, cfg, token_counter=len)
        self.assertEqual(ctx["used_chunk_ids"], [1])
        self.assertEqual(ctx["context_text"], "[C1 | PDF pages: 4]\nok")

    @patch("src.generation.time.sleep")
    def test_retry(self, sleep):
        create = Mock()
        cfg = {"llm": {"model": "test", "retries": 2}}
        create.side_effect = TimeoutError("secret")
        row = generate_answer("?", {"context_text": "ok"}, cfg, client=create)
        self.assertEqual(row["retry_count"], 2)
        self.assertEqual(create.call_count, 3)
        self.assertNotIn("secret", str(row))
        create.side_effect = ValueError()
        failed = generate_answer("?", {"context_text": "ok"}, cfg, client=create)
        empty = generate_answer("?", {"context_text": ""}, cfg, client=create)
        self.assertEqual(failed["retry_count"], 0)
        self.assertEqual(empty["status"], "no_evidence")
        self.assertEqual(create.call_count, 4)

    def test_failed_question(self):
        sample = {"evidence_pages": [1, 2], "page_eval_valid": True}
        row = {"status": "generation_error", "retrieved_pages": [1], "used_pages": []}
        metrics = score_prediction(sample, row)
        self.assertEqual(metrics["page_recall"], 0.5)
        self.assertEqual(metrics["qa_score"], 0)
