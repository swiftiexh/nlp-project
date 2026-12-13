"""离线验证中期生成、官方评分适配及统一 CLI。"""

import csv
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError

import yaml

from src import dataset, generation, indexing, pipeline, qa_eval
from src.artifacts import EXPERIMENTS, document_key, read_jsonl
from src.dataset import ROOT


def count_tokens(text):
    return len(text.split()) + 2


def reply(text="42", **extra):
    return {"choices": [{"message": {"content": text}}], **extra}


def http_error(status):
    return HTTPError("https://example.org", status, "private content", {}, None)


class GenerationTests(unittest.TestCase):
    def test_skip_whole_block_and_only_use_retrieval_text(self):
        hits = [
            {"chunk_id": "a", "retrieval_text": "one two", "text": "HIDDEN", "pages": [5, 4, 5],
             "answer": "SECRET", "answer_format": "FORBIDDEN", "evidence_pages": [998]},
            {"chunk_id": "b", "retrieval_text": "huge " * 2048, "pages": [997]},
            {"chunk": {"chunk_id": "c", "retrieval_text": "last", "pages": []}},
        ]
        context = generation.build_context(hits, {}, token_counter=count_tokens)
        evidence = "[C1 | PDF pages: 4, 5]\none two\n\n[C2 | PDF pages: unknown]\nlast"
        self.assertEqual(context["context_text"], evidence)
        self.assertEqual(context["context_tokens_bge"], count_tokens(evidence))
        self.assertEqual(context["used_chunk_ids"], ["a", "c"])
        self.assertEqual(context["used_pages"], [4, 5])
        self.assertEqual(len(context["used_chunks"]), 2)
        self.assertGreaterEqual(context["context_ms"], 0)
        config = {"retrieval": {"context_budget_bge": count_tokens(evidence)}}
        self.assertEqual(generation.build_context(hits, config, token_counter=count_tokens)
                         ["context_text"], evidence)
        config["retrieval"]["context_budget_bge"] -= 1
        self.assertEqual(generation.build_context(hits, config, token_counter=count_tokens)
                         ["used_chunk_ids"], ["a"])
        raw = ' \n```json\n["one", "last"]\n```  '
        client = Mock(return_value=reply(raw, model="resolved"))
        result = generation.generate_answer("Which?", context, {}, client=client)
        payload = client.call_args.kwargs
        self.assertEqual(payload["messages"][1]["content"],
                         f"Document evidence:\n{evidence}\n\nQuestion: Which?\nAnswer:")
        self.assertEqual(payload["messages"], result["messages"])
        for value in ("HIDDEN", "huge", "SECRET", "FORBIDDEN", "998", "997"):
            self.assertNotIn(value, json.dumps(payload["messages"]))
        self.assertIn("Not answerable", payload["messages"][0]["content"])
        self.assertIn("JSON array", payload["messages"][0]["content"])
        self.assertEqual(payload["extra_body"], {"enable_thinking": False})
        self.assertEqual((payload["temperature"], payload["max_tokens"]), (0, 256))
        self.assertEqual((result["raw_answer"], result["prediction"]), (raw, '["one", "last"]'))
        self.assertEqual(result["model"], "resolved")
        self.assertIsNone(result["prompt_tokens"])
        self.assertIsNone(result["completion_tokens"])

    def test_exact_default_budget_and_no_evidence(self):
        hit = {"chunk_id": "a", "retrieval_text": "a " * 2041, "pages": [7]}
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text, **kwargs: range(count_tokens(text))
        with patch.object(generation, "_tokenizer", return_value=tokenizer):
            context = generation.build_context([hit], {})
            self.assertEqual(context["context_tokens_bge"], 2048)
            tokenizer.encode.assert_called_once_with(context["context_text"], add_special_tokens=True,
                                                     truncation=False)
            hit["retrieval_text"] += "a"
            over = generation.build_context([hit], {})
        client = Mock()
        for context in (over, generation.build_context([], {})):
            self.assertEqual(context["context_tokens_bge"], 0)
            result = generation.generate_answer("?", context, {}, client=client)
            self.assertEqual((result["status"], result["prediction"]), ("no_evidence", "Not answerable"))
            self.assertEqual(result["messages"], [])
            self.assertIsNone(result["generation_ms"])
        client.assert_not_called()

    def test_retry_success_sdk_response_and_latency(self):
        message = SimpleNamespace(content=" 42 ")
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)], model="snapshot",
                                   usage=SimpleNamespace(prompt_tokens=22, completion_tokens=1))
        client = Mock(side_effect=[http_error(429), http_error(503), response])
        with patch("src.generation.time.sleep") as sleep, \
                patch("src.generation.time.perf_counter", side_effect=[1, 1.1, 2, 5.5]):
            result = generation.generate_answer("?", {"context_text": "x"}, {}, client=client)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])
        self.assertEqual((result["retry_count"], result["generation_ms"]), (2, 3500))
        self.assertEqual((result["status"], result["error"]), ("ok", None))
        self.assertEqual((result["prompt_tokens"], result["completion_tokens"]), (22, 1))
        self.assertEqual(result["model"], "snapshot")
        self.assertEqual(client.call_count, 3)

    def test_retry_limit_auth_failure_and_malformed_response(self):
        for error, trials in ((http_error(500), 3), (http_error(429), 3), (TimeoutError(), 3),
                              (http_error(401), 1), (ValueError("private content"), 1)):
            with self.subTest(error=error), patch("src.generation.time.sleep"):
                client = Mock(side_effect=error)
                result = generation.generate_answer("?", {"context_text": "x"}, {}, client=client)
                self.assertEqual(client.call_count, trials)
                self.assertEqual(result["retry_count"], trials - 1)
                self.assertEqual(result["status"], "generation_error")
                self.assertTrue(result["error"])
                self.assertNotIn("private content", result["error"])
                self.assertIsNone(result["prediction"])
                self.assertIsNone(result["completion_tokens"])
        result = generation.generate_answer("?", {"context_text": "x"}, {}, client=Mock(return_value={}))
        self.assertEqual(result["status"], "generation_error")

    def test_env_priority_client_setup_and_thinking_switch(self):
        env = {"DASHSCOPE_API_KEY": "secret", "LLM_MODEL": "qwen", "LLM_BASE_URL": "https://llm/v1/",
               "OPENAI_API_KEY": "secondary", "OPENAI_MODEL": "other", "OPENAI_BASE_URL": "https://old"}
        cfg = {"llm": {"model": "cfg", "timeout_seconds": 7, "enable_thinking": True,
                       "temperature": 0.3, "max_tokens": 88}}
        sdk = Mock()
        create = sdk.OpenAI.return_value.chat.completions.create
        create.return_value = reply()
        self.addCleanup(generation._completion.cache_clear)
        with patch.dict("sys.modules", {"openai": sdk}), patch.dict(os.environ, env, clear=True):
            result = generation.generate_answer("?", {"context_text": "context"}, cfg)
            sdk.OpenAI.assert_called_once_with(api_key="secret", base_url="https://llm/v1",
                                              timeout=7, max_retries=0)
            params = create.call_args.kwargs
            self.assertEqual((params["model"], params["temperature"], params["max_tokens"]),
                             ("qwen", 0.3, 88))
            self.assertEqual(params["extra_body"], {"enable_thinking": True})
            self.assertNotIn("secret", json.dumps(result))
            for key in ("DASHSCOPE_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
                del os.environ[key]
            cfg["llm"]["enable_thinking"] = None
            generation.generate_answer("?", {"context_text": "x"}, cfg)
            sdk.OpenAI.assert_called_with(api_key="secondary", base_url="https://old",
                                          timeout=7, max_retries=0)
            self.assertNotIn("extra_body", create.call_args.kwargs)
            self.assertEqual(create.call_args.kwargs["model"], "other")
            os.environ.clear()
            self.assertEqual(generation.llm_settings(cfg)["model"], "cfg")
            result = generation.generate_answer("?", {"context_text": "x"}, cfg)
            self.assertEqual(result["status"], "generation_error")

    def test_compatible_http_without_sdk(self):
        self.addCleanup(generation._completion.cache_clear)
        response = io.BytesIO(json.dumps(reply()).encode("utf-8"))
        env = {"DASHSCOPE_API_KEY": "dummy", "LLM_BASE_URL": "https://test/v1"}
        with patch.dict(os.environ, env, clear=True), patch.dict("sys.modules", {"openai": None}), \
                patch("src.generation.request.urlopen", return_value=response) as send:
            result = generation.generate_answer("?", {"context_text": "x"}, {})
        self.assertEqual(result["prediction"], "42")
        req = send.call_args.args[0]
        self.assertEqual(req.full_url, "https://test/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer dummy")
        self.assertIs(json.loads(req.data)["enable_thinking"], False)

        cfg = dataset.load_config(ROOT / "configs/midterm.yaml")
        ds_response = io.BytesIO(json.dumps(reply()).encode("utf-8"))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "ds-key"}, clear=True), \
                patch.dict("sys.modules", {"openai": None}), \
                patch("src.generation.request.urlopen", return_value=ds_response) as send:
            result = generation.generate_answer("?", {"context_text": "x"}, cfg)
        self.assertEqual(result["prediction"], "42")
        ds_req = send.call_args.args[0]
        self.assertEqual(ds_req.full_url, "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(ds_req.get_header("Authorization"), "Bearer ds-key")
        ds_body = json.loads(ds_req.data)
        self.assertEqual(ds_body["model"], "deepseek-chat")
        self.assertNotIn("enable_thinking", ds_body)

    def test_initialization_failure_is_recorded_without_secrets(self):
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "hidden-key"}), \
                patch("src.generation._completion", side_effect=ValueError("bad hidden-key")):
            result = generation.generate_answer("?", {"context_text": "x"}, {})
        self.assertEqual(result["status"], "generation_error")
        self.assertNotIn("hidden-key", json.dumps(result))
        self.assertIsNone(result["generation_ms"])
        self.assertEqual(result["messages"], [])


class ScoringTests(unittest.TestCase):
    def test_numeric_rules(self):
        for gold, guess, kind, expected in [
            (12, "12.9", "Integer", 1), ("12", "13", "Int", 0), ("12", "12 kg", "Int", 0),
            ("18.29%", "0.1829", "Float", 1), ("0.62", "62%", "Float", 1),
            ("$120 (million)", "121", "Float", 1), ("120", "122", "Float", 0),
            ("0.1", "0.104", "Float", 1), ("0.1", "0.106", "Float", 0),
            ("0.123", "0.1244", "Float", 0), ("7 miles", "7", "Float", 0),
        ]:
            with self.subTest(gold=gold, guess=guess):
                self.assertEqual(qa_eval.score_answer(gold, guess, kind), expected)

    def test_string_anls_exact_and_unanswerable(self):
        for gold, guess, kind, expected in [
            ("'Alpha' (unit)", " ALPHA ", "String", 1), ("alpha", "alphi", "Str", 0.8),
            ("abcd", "abxy", "Str", 0), ("page 21", "page 22", "String", 0),
            ("2023-08-01", "2023-08-02", "Str", 0), ("12345", "12346", "Str", 0),
            ("Not answerable", "not answerable", "None", 1),
            ("Not answerable", "42", None, 0), ("42", "Not answerable", "Integer", 0),
        ]:
            with self.subTest(gold=gold, guess=guess):
                self.assertAlmostEqual(qa_eval.score_answer(gold, guess, kind), expected)

    def test_list_safe_parsing_and_partial_credit(self):
        cases = [
            ("['A', 'B']", '["b", "a"]', 1), (["cat", "dog"], '["dog","bat"]', 2 / 3),
            ([1, 2], "[2, 1]", 1), ([1, 2], "[1, 2.0]", 0), (["A", "A"], '["A"]', 0),
            (["A"], "A", 1), (["X"], "[bad", 0), (["ok"], "[str('ok')]", 0), ([], [], 0),
        ]
        for gold, guess, expected in cases:
            with self.subTest(gold=gold, guess=guess):
                self.assertAlmostEqual(qa_eval.score_answer(gold, guess, "List"), expected)

    def test_pages_and_summary_denominators(self):
        self.assertEqual(qa_eval.score_pages([1, 2, 2], [2, 2, 3]),
                         {"page_recall": 0.5, "page_hit": 1, "full_coverage": 0})
        self.assertEqual(qa_eval.score_pages([1, 2], [1, 2, 3])["full_coverage"], 1)
        self.assertIsNone(qa_eval.score_pages([], [])["page_recall"])
        rows = []
        for i, status in enumerate(["ok", "ok", "generation_error"]):
            sample = {"answer": "alpha", "answer_format": "String", "page_eval_valid": i != 1,
                      "evidence_pages": [1, 2], "evidence_sources": ["Table" if i else "Text"]}
            row = {"qid": str(i), "experiment": "E1", "config_hash": "same", "top_k": 5,
                   "status": status, "prediction": "alphi" if i == 0 else "alpha",
                   "retrieved_pages": [1, 2] if i == 0 else [], "used_pages": [1],
                   "used_chunk_ids": ["A"], "context_tokens_bge": 8, "retry_count": i,
                   "prompt_tokens": None if i else 15, "completion_tokens": 10 + i,
                   "retrieval_ms": 10 * i, "generation_ms": 100 * i, "total_ms": 110 * i}
            row.update(qa_eval.score_prediction(sample, row))
            rows.append(row)
        self.assertIsNone(rows[1]["page_recall"])
        self.assertIsNone(rows[1]["page_group"])
        self.assertEqual(rows[1]["qa_score"], 1)
        self.assertEqual(rows[2]["qa_score"], 0)
        by_group = {r["group"]: r for r in qa_eval.summarize_predictions([*rows, rows[-1]])}
        overall = by_group["overall"]
        self.assertEqual((overall["count"], overall["page_eval_count"]), (3, 2))
        self.assertEqual((overall["success_count"], overall["failure_count"]), (2, 1))
        self.assertEqual((overall["page_recall_pct"], overall["context_page_recall_pct"]), (50, 50))
        self.assertAlmostEqual(overall["qa_score_pct"], 60)
        self.assertAlmostEqual(overall["strict_accuracy_pct"], 100 / 3)
        self.assertAlmostEqual(overall["retry_rate_pct"], 200 / 3)
        self.assertEqual(overall["avg_prompt_tokens"], 15)
        self.assertEqual(overall["avg_completion_tokens"], 10.5)
        self.assertEqual(overall["total_p50_ms"], 55)
        self.assertEqual(overall["total_p95_ms"], 104.5)
        self.assertEqual(overall["retrieval_p95_ms"], 9.5)
        self.assertEqual(overall["generation_p50_ms"], 50)
        self.assertEqual(by_group["with_table"]["count"], 2)
        self.assertEqual(by_group["multi_page"]["count"], 2)
        self.assertEqual(by_group["single_page"]["count"], 0)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class MockEmbedder:
    def encode(self, texts):
        return [[0, 1] if "extra" in text else [1, 0] for text in texts]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.processed = self.root / "data/processed"
        self.artifacts = self.root / "artifacts"
        self.results = self.root / "results"
        self.config = {
            "paths": {"raw_dir": str(self.root / "raw"), "processed_dir": str(self.processed),
                      "artifacts_dir": str(self.artifacts), "results_dir": str(self.results)},
            "retrieval": {"top_k": 2, "context_budget_bge": 12},
            "llm": {"model": "mock", "retries": 0},
        }
        self.config_path = self.root / "test.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        self.doc = "test.pdf"
        self.samples = [{
            "qid": f"q{i}", "doc_id": self.doc, "question": f"Q{i}?", "split": "dev",
            "answer": "42" if i != 2 else "UNSEEN-GOLD", "answer_format": "String",
            "evidence_pages": pages, "page_eval_valid": bool(pages),
            "evidence_sources": ["Table" if i == 1 else "Pure-text (Plain-text)"],
        } for i, pages in enumerate(([4, 5], [4], []), 1)]
        write_jsonl(self.processed / "dev.jsonl", self.samples)
        write_jsonl(self.processed / "documents.jsonl",
                    [{"doc_id": doc, "doc_key": document_key(doc), "pdf_path": "raw/" + doc}
                     for doc in (self.doc, "excluded.pdf")])
        for exp in EXPERIMENTS:
            for doc in (self.doc, "excluded.pdf"):
                key = document_key(doc)
                chunks = [{"doc_id": doc, "experiment": exp, "chunk_id": f"{exp}:{key}:{i}",
                           "pages": [i], "text": "DO-NOT-SEND", "retrieval_text": text,
                           "token_count": count_tokens(text)}
                          for i, text in enumerate((exp + " evidence", "extra evidence"), 4)]
                write_jsonl(self.artifacts / "chunks" / exp / f"{key}.jsonl", chunks)
        self.embedder = MockEmbedder()
        self.client = Mock(return_value=reply(usage={"prompt_tokens": 19, "completion_tokens": 1}))

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            pipeline.main([*args, "--config", str(self.config_path)], embedder=self.embedder,
                          token_counter=count_tokens, client=self.client)
        return json.loads(output.getvalue())

    def test_prepare_cached_parse_and_chunk_filter_documents(self):
        with patch("src.dataset.prepare_dataset", return_value={"seed": 42}) as prepare:
            self.assertEqual(self.cli("prepare"), {"seed": 42})
            prepare.assert_called_once_with(self.config)
        parsing = Mock()
        parsed = {"doc_id": self.doc}
        parsing.parse_pdf.return_value = parsing.load_parsed.return_value = parsed

        def save(doc, directory):
            directory.mkdir(parents=True, exist_ok=True)
            for suffix in ("docling.json", "blocks.jsonl"):
                (directory / f"{document_key(doc['doc_id'])}.{suffix}").touch()

        parsing.save_parsed.side_effect = save
        with patch("src.parsing", parsing, create=True), \
                patch("src.chunking.build_chunks", return_value=[{"ok": True}]) as build:
            self.cli("parse", "--split", "dev")
            self.cli("parse", "--split", "dev")
            parsing.parse_pdf.assert_called_once()
            self.assertEqual(parsing.parse_pdf.call_args.args[1], self.doc)
            self.cli("chunk", "--split", "dev", "--experiment", "all")
            parsing.load_parsed.assert_called_once_with(self.doc, self.artifacts / "parsed")
            self.assertEqual(build.call_args_list, [call(parsed, exp, self.config) for exp in EXPERIMENTS])
            parsing.parse_pdf.side_effect = RuntimeError("PDF error")
            self.assertEqual(self.cli("parse", "--force")["failed"], [self.doc])
            result = self.cli("ask", "--experiment", "E1", "--qid", "q1")
            self.assertEqual((result["status"], result["qa_score"]), ("parse_error", 0))
            self.client.assert_not_called()

    def test_cli_ask_run_rotation_persistence_and_resummarize(self):
        report = self.cli("index", "--split", "dev", "--experiment", "all")
        self.assertEqual([report[e] for e in EXPERIMENTS], [2, 2, 2])
        ask = self.cli("ask", "--split", "dev", "--qid", "q1", "--experiment", "E1")
        self.assertEqual((ask["status"], ask["prediction"], ask["qa_score"]), ("ok", "42", 1))
        self.assertEqual(ask["retrieved_pages"], [4, 5])
        self.assertEqual(ask["used_pages"], [4])
        self.assertEqual(ask["used_chunks"][0]["retrieval_text"], "E1 evidence")
        self.assertEqual((ask["page_recall"], ask["context_page_recall"]), (1, 0.5))
        self.client.reset_mock()
        run = self.cli("run", "--split", "dev", "--experiment", "all", "--run-id", "trial")
        directory = self.results / run["run_id"]
        messages = [c.kwargs["messages"] for c in self.client.call_args_list]
        expected = ["E1", "E2", "E3", "E2", "E3", "E1", "E3", "E1", "E2"]
        self.assertEqual(len(messages), len(expected))
        for i, (exp, sent) in enumerate(zip(expected, messages)):
            qid = f"q{i // 3 + 1}"
            self.assertIn(f"{exp} evidence", sent[1]["content"])
            self.assertIn(f"Question: {qid.upper()}?", sent[1]["content"])
            for hidden in ("UNSEEN-GOLD", "DO-NOT-SEND", "extra evidence", "evidence_pages",
                           "evidence_sources", "answer_format", "Plain-text", "Table"):
                self.assertNotIn(hidden, json.dumps(sent))
            trace = directory / exp / "traces" / f"{qid}.json"
            self.assertEqual(json.loads(trace.read_text("utf-8"))["messages"], sent)
        for exp in EXPERIMENTS:
            predictions = list(read_jsonl(directory / exp / "predictions.jsonl"))
            retrievals = list(read_jsonl(directory / exp / "retrieval.jsonl"))
            self.assertEqual([p["qid"] for p in predictions], ["q1", "q2", "q3"])
            self.assertEqual(len(retrievals), 3)
            self.assertEqual(retrievals[0]["hits"][0]["chunk"]["pages"], [4])
            self.assertEqual(retrievals[0]["hits"][1]["rank"], 2)
            self.assertEqual(predictions[0]["config_hash"], ask["config_hash"])
            self.assertNotIn("messages", predictions[0])
            self.assertNotIn("answer", predictions[0])
            self.assertNotIn("evidence_pages", predictions[0])
            self.assertIsNone(predictions[2]["page_recall"])
            self.assertEqual(predictions[2]["qa_score"], 1)
        with (directory / "summary.csv").open(encoding="utf-8") as file:
            summary = list(csv.DictReader(file))
        self.assertEqual(len(summary), 15)
        overall = summary[0]
        self.assertEqual((overall["group"], overall["count"], overall["page_eval_count"]),
                         ("overall", "3", "2"))
        self.assertEqual(float(overall["page_recall_pct"]), 100)
        self.assertEqual(float(overall["context_page_recall_pct"]), 75)
        self.assertAlmostEqual(float(overall["qa_score_pct"]), 200 / 3)
        self.assertEqual(int(overall["chunk_count"]), 2)
        self.assertEqual(float(overall["chunk_p95_bge"]), 4)
        markdown = (directory / "summary.md").read_text("utf-8")
        self.assertIn("Page Recall@2", markdown)
        self.assertIn("Context Page Recall", markdown)
        self.assertIn("Strict Accuracy", markdown)
        saved = (directory / "summary.csv").read_bytes()
        (directory / "summary.csv").unlink()
        (directory / "summary.md").unlink()
        (self.processed / "dev.jsonl").unlink()
        minimal = {"paths": {"results_dir": str(self.results)}}
        self.config_path.write_text(yaml.safe_dump(minimal), encoding="utf-8")
        with patch("src.indexing.load_index", side_effect=AssertionError):
            self.cli("summarize", "--split", "dev")
        self.assertEqual((directory / "summary.csv").read_bytes(), saved)
        self.assertEqual((directory / "summary.md").read_text("utf-8"), markdown)
        self.assertEqual(self.client.call_count, 9)

    def test_splits_keep_separate_indexes_and_run_names(self):
        other = {**self.samples[0], "qid": "q4", "doc_id": "excluded.pdf", "split": "midterm"}
        write_jsonl(self.processed / "midterm.jsonl", [other])
        for split in ("dev", "midterm"):
            self.cli("index", "--split", split, "--experiment", "E2")
        for split, doc_id in (("dev", self.doc), ("midterm", "excluded.pdf")):
            index = indexing.load_index("E2", self.artifacts / "indexes" / split, embedder=self.embedder)
            self.assertEqual({c["doc_id"] for c in index.chunks}, {doc_id})
        self.cli("run", "--split", "midterm", "--experiment", "E2", "--run-id", "final")
        with self.assertRaisesRegex(ValueError, "split"):
            pipeline.run_experiments(self.config, "dev", ["E2"], run_id="final", resume=True)
        result = self.cli("summarize", "--split", "midterm")
        self.assertEqual(result["run_id"], "final")

    def test_audit_requires_identical_questions(self):
        self.cli("index", "--split", "dev", "--experiment", "all")
        self.cli("run", "--split", "dev", "--experiment", "all", "--run-id", "check")
        self.assertEqual(self.cli("audit", "--run-id", "check")["checked"], 9)
        directory = self.results / "check"
        path = directory / "E2" / "predictions.jsonl"
        rows = list(read_jsonl(path))
        pipeline._write_jsonl(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "缺少预测"):
            pipeline.audit_run(directory, pipeline._samples(self.config, "dev"))

    def test_resume_after_interruption_deduplicates_and_keeps_rotation(self):
        self.cli("index")
        self.client.side_effect = [reply()] * 4 + [KeyboardInterrupt()]
        args = ("run", "--run-id", "interrupt", "--experiment", "all")
        with self.assertRaises(KeyboardInterrupt):
            self.cli(*args)
        directory = self.results / "interrupt"
        self.assertEqual([len(list(read_jsonl(directory / exp / "predictions.jsonl")))
                          for exp in EXPERIMENTS], [1, 2, 1])
        # 模拟检索已落盘但预测尚未提交，以及重复的预测行。
        orphan = directory / "E3/retrieval.jsonl"
        previous, = read_jsonl(orphan)
        write_jsonl(orphan, [previous, {**previous, "qid": "q2"}])
        predictions = directory / "E1/predictions.jsonl"
        first, = read_jsonl(predictions)
        write_jsonl(predictions, [first, first])
        with predictions.open("ab") as file:
            file.write(b'{"qid": "q2", "prediction": "\xe4')
        self.client.reset_mock(side_effect=True)
        self.cli(*args, "--resume")
        self.assertEqual([c.kwargs["messages"][1]["content"].splitlines()[2].split()[0]
                          for c in self.client.call_args_list], ["E3", "E1", "E3", "E1", "E2"])
        for exp in EXPERIMENTS:
            for filename in ("retrieval.jsonl", "predictions.jsonl"):
                rows = list(read_jsonl(directory / exp / filename))
                self.assertEqual([r["qid"] for r in rows], ["q1", "q2", "q3"])
        self.client.reset_mock()
        with patch("src.indexing.load_index", side_effect=AssertionError):
            self.cli(*args, "--resume")
        self.client.assert_not_called()
        self.assertEqual([r["count"] for r in qa_eval.summarize_run(directory)
                          if r["group"] == "overall"], [3, 3, 3])
        with predictions.open("a", encoding="utf-8") as file:
            file.write("{invalid}\n")
        with self.assertRaisesRegex(ValueError, "第 4 行"):
            pipeline.run_experiments(self.config, "dev", ["E1"], run_id="interrupt", resume=True)

    def test_legacy_index_and_config_hash(self):
        indexing.build_index("E1", self.artifacts / "chunks", self.artifacts / "indexes",
                             embedder=self.embedder)
        with patch.dict(os.environ, {"LLM_MODEL": "test-model", "DASHSCOPE_API_KEY": "hidden-key"}):
            output = self.cli("run", "--experiment", "E1")
            directory = self.results / output["run_id"]
            args = ("run", "--experiment", "E1", "--run-id", directory.name, "--resume")
            self.assertNotIn("hidden-key", (directory / "run.json").read_text("utf-8"))
            self.assertEqual(self.client.call_count, 3)
            self.config_path.write_text(yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8")
            os.environ["DASHSCOPE_API_KEY"] = "rotated-key"
            self.cli(*args)
            self.assertEqual(self.client.call_count, 3)
            self.config["retrieval"]["top_k"] = 1
            self.config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
            self.cli(*args)
            self.assertEqual(self.client.call_count, 6)
            os.environ["LLM_MODEL"] = "new-model"
            self.cli(*args)
            self.assertEqual(self.client.call_count, 9)
        rows = list(read_jsonl(directory / "E1/predictions.jsonl"))
        self.assertEqual(len({row["config_hash"] for row in rows}), 3)
        self.assertTrue((directory / "E1/traces" / rows[0]["config_hash"] / "q1.json").is_file())
        self.assertEqual([r["count"] for r in qa_eval.summarize_run(directory)
                          if r["group"] == "overall"], [3, 3, 3])

    def test_failures_keep_questions_page_scores_and_status(self):
        self.cli("index", "--experiment", "E1")
        self.client.side_effect = http_error(500)
        args = ("ask", "--qid", "q1", "--experiment", "E1")
        result = self.cli(*args)
        self.assertEqual((result["status"], result["qa_score"]), ("generation_error", 0))
        self.assertEqual(result["retrieval"]["status"], "ok")
        self.assertEqual(result["page_recall"], 1)
        self.assertEqual(self.client.call_count, 1)
        self.client.reset_mock()
        with patch.object(indexing.VectorIndex, "search", side_effect=RuntimeError("retrieval")):
            result = self.cli(*args)
        self.assertEqual((result["status"], result["retrieval"]["status"]), ("retrieval_error", "error"))
        self.assertEqual((result["qa_score"], result["page_recall"]), (0, 0))
        self.assertIsNone(result["generation_ms"])
        with patch.object(indexing.VectorIndex, "search", return_value=[]):
            result = self.cli(*args)
        self.assertEqual((result["status"], result["retrieval"]["status"]), ("no_evidence", "empty"))
        self.assertEqual(result["prediction"], "Not answerable")
        self.client.assert_not_called()

    def test_index_recounts_tokens_before_embedding(self):
        with self.assertRaisesRegex(ValueError, "Token"):
            indexing.build_index("E1", self.artifacts / "chunks", self.artifacts / "indexes",
                                 embedder=self.embedder, token_counter=count_tokens, max_tokens=3)


if __name__ == "__main__":
    unittest.main()
