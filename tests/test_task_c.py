import unittest
from unittest.mock import Mock, patch

from src.generation import build_context, generate_answer
from src.qa_eval import clean, score_answer
from src.summary import metrics


class TaskC(unittest.TestCase):
    def test_scores(self):
        for answer, pred, kind, expected in [
            ("3", "3.0", "Integer", 1), ("62%", "0.62", "Float", 1),
            ("$10", "10", "Float", 1), ("10 miles", "10", "String", 0),
            ("hello","hella","String",.8), ("['a','b']", '["b","a"]', "List",1),
            (["a"], "[invalid]", "List", 0)]:
            with self.subTest(answer=answer):
                self.assertEqual(score_answer(answer,pred,kind),expected)
        self.assertEqual(clean(' ```json\n["a"]\n``` '),'["a"]')

    def test_budget(self):
        tok = Mock()
        tok.encode.side_effect = lambda s, **kw: list(s)
        cfg = dict(_tokenizer=tok, embedding={}, retrieval=dict(top_k=2,context_budget_bge=22))
        hits = [dict(chunk=dict(chunk_id=i,pages=[4],retrieval_text=t,text="hidden"))
                for i,t in enumerate(["a"*30,"ok","x"])]
        ctx = build_context(hits,cfg)
        self.assertEqual(ctx["used_chunk_ids"],[1])
        self.assertEqual(ctx["text"],"[C1 | PDF pages: 4]\nok")

    @patch("src.generation.time.sleep")
    def test_retry(self, sleep):
        api = Mock()
        create = api.chat.completions.create
        cfg = dict(_client=api,llm=dict(model="test",temperature=0,max_tokens=256,
                                      enable_thinking=False,retries=2))
        create.side_effect = TimeoutError("secret")
        row = generate_answer("?",dict(text="ok"),cfg)
        self.assertEqual(row["retry_count"],2)
        self.assertEqual(create.call_count,3)
        self.assertNotIn("secret",str(row))
        create.side_effect = ValueError()
        self.assertEqual(generate_answer("?",dict(text="ok"),cfg)["retry_count"],0)
        self.assertEqual(generate_answer("?",dict(text=""),cfg)["status"],"no_evidence")
        self.assertEqual(create.call_count,4)

    def test_failed_question(self):
        row = dict(qid="q", status="generation_error", retry_count=2, qa_score=0,
                   retrieved_pages=[1], used_pages=[], used_chunk_ids=[])
        m = metrics([row],{"q":dict(evidence_pages=[1,2],page_eval_valid=True)})
        self.assertEqual(m["page_recall_pct"],50)
        self.assertEqual(m["qa_score_pct"],0)
        self.assertIsNone(m["p95_s"])
