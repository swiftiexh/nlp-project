"""用小型本地样本验证抽检、索引、问答与三组对比评测。"""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from src import eval as evaluation
from src import indexing, inspect_chunks, qa
from src.artifacts import EXPERIMENTS, document_key, read_jsonl


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


class MockEmbedder:
    """中间片段模长最大，用来区分余弦相似度排序与未归一化的点积排序。"""

    vectors = {
        "A?": [2, 0], "B?": [0, 2],
        "标题\nA": [3, 0], "标题\nA B": [80, 60], "标题\nB": [0, 4],
    }

    def encode(self, texts):
        return [self.vectors[text] for text in texts]


class PipelineFixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parsed = self.root / "parsed"
        self.chunks = self.root / "chunks"
        self.indexes = self.root / "indexes"
        self.embedder = MockEmbedder()

    def write_chunks(self, experiment, pages, doc_id="example.pdf"):
        key = document_key(doc_id)
        chunks = []
        for order, (text, source) in enumerate(zip(["A", "A B", "B"], pages), 1):
            chunks.append({
                "doc_id": doc_id, "experiment": experiment, "order": order,
                "chunk_id": f"{experiment}:{key}:{order:05d}",
                "text": f"原文 {text}", "retrieval_text": f"标题\n{text}",
                "pages": source, "heading_path": ["标题"], "types": ["paragraph"],
                "block_ids": [f"b{order}"], "section_id": "s1", "token_count": order + 5,
                "provenance_granularity": "element" if source else "unknown",
            })
        write_jsonl(self.chunks / experiment / f"{key}.jsonl", chunks)
        return chunks

    def build(self, experiment):
        return indexing.build_index(experiment, self.chunks, self.indexes, embedder=self.embedder)


class InspectionTests(PipelineFixture):
    def setUp(self):
        super().setUp()
        blocks = [
            {"type": "heading", "heading_path": ["1 实验", "1.1 结果"], "pages": [1]},
            {"type": "paragraph", "text": "跨页正文", "pages": [1, 2]},
            {"type": "caption", "text": "说明", "pages": []},
            {"type": "table", "text": "方法 | 得分", "pages": [2, 3], "table": {
                "headers": ["方法", "得分"], "rows": [["甲", "1"], ["乙", "2"]],
                "row_pages": [None, None],
            }},
            {"type": "table", "text": "无表头", "pages": [4], "table": {
                "headers": [], "rows": [["甲", "乙", "丙"]], "row_pages": [[4]],
            }},
        ]
        for doc_id in ("example.pdf", "b.pdf", "c.pdf"):
            path = self.parsed / f"{document_key(doc_id)}.blocks.jsonl"
            write_jsonl(path, [{**b, "doc_id": doc_id, "block_id": f"b{i}"}
                               for i, b in enumerate(blocks, 1)])
        self.write_chunks("E1", [[1], [2, 3], [4]])
        self.write_chunks("E2", [[1], [], [5]])

    def inspect(self, doc_ids=None):
        return inspect_chunks.inspect_documents(doc_ids, parsed_dir=self.parsed,
                                                chunks_dir=self.chunks)["documents"]

    def test_structures_and_coverage(self):
        self.assertEqual(len(self.inspect()), 3)
        doc, = self.inspect("example.pdf")
        blocks = doc["blocks"]
        self.assertEqual(blocks["type_counts"],
                         {"heading": 1, "paragraph": 1, "caption": 1, "table": 2})
        self.assertEqual(blocks["without_pages"], 1)
        self.assertEqual(blocks["headings"][0]["heading_path"], ["1 实验", "1.1 结果"])
        self.assertEqual([b["pages"] for b in blocks["multi_page"]], [[1, 2], [2, 3]])
        table, no_header = blocks["tables"]
        self.assertEqual(table["headers"], ["方法", "得分"])
        self.assertEqual((table["row_count"], table["column_count"]), (2, 2))
        self.assertTrue(table["cross_page"])
        self.assertEqual(table["rows_without_pages"], 2)
        self.assertEqual(no_header["column_count"], 3)
        self.assertFalse(no_header["cross_page"])
        stats = doc["experiments"]
        self.assertEqual(stats["E1"]["pages"], [1, 2, 3, 4])
        self.assertEqual(stats["E1"]["count"], 3)
        self.assertEqual(stats["E1"]["max_token_count"], 8)
        self.assertEqual(stats["E1"]["avg_token_count"], 7)
        self.assertEqual(stats["E2"]["provenance_granularity"], {"element": 2, "unknown": 1})
        self.assertEqual(stats["E2"]["without_pages"], 1)
        self.assertEqual(stats["E2"]["missing_pages"], [2, 3, 4])
        self.assertEqual(stats["E2"]["extra_pages"], [5])
        self.assertIsNone(stats["E3"])
        with self.assertRaisesRegex(ValueError, "missing.pdf"):
            self.inspect(["missing.pdf"])

    def test_report_files_and_multiple_documents(self):
        markdown, data = self.root / "out/report.md", self.root / "out/report.json"
        args = ["inspect", "--doc-id", "example.pdf", "b.pdf", "--parsed-dir", str(self.parsed),
                "--chunks-dir", str(self.chunks), "--markdown", str(markdown), "--json", str(data)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as stdout:
            inspect_chunks.main()
        self.assertEqual(stdout.getvalue(), markdown.read_text(encoding="utf-8"))
        for text in ("1 实验 › 1.1 结果", "跨页正文", "方法 / 得分", "未生成", "至少 3 份", "1–4", "1、5"):
            self.assertIn(text, stdout.getvalue())
        report = json.loads(data.read_text(encoding="utf-8"))
        self.assertEqual([d["doc_id"] for d in report["documents"]], ["b.pdf", "example.pdf"])


class IndexTests(PipelineFixture):
    def test_default_model_and_cli(self):
        rows = self.write_chunks("E1", [[1], [2]])
        directory = ["--indexes-dir", str(self.indexes), "--experiment", "E1"]
        build = ["indexing", "build", "--chunks-dir", str(self.chunks), *directory]
        search = ["indexing", "search", "A?", *directory]
        with patch("src.indexing._transformer_vectors") as encode:
            encode.side_effect = [[[1, 0], [1, 0]], [[1, 0]]]
            with patch("sys.argv", build), redirect_stdout(io.StringIO()):
                indexing.main()
            with patch("sys.argv", search), redirect_stdout(io.StringIO()) as stdout:
                indexing.main()
        self.assertEqual(encode.call_args_list[0].args,
                         ([row["retrieval_text"] for row in rows], indexing.DEFAULT_MODEL))
        self.assertEqual(encode.call_args.args,
                         ([indexing.BGE_QUERY_PREFIX + "A?"], indexing.DEFAULT_MODEL))
        hits = json.loads(stdout.getvalue())
        self.assertEqual([h["rank"] for h in hits], [1, 2])
        self.assertEqual([h["chunk_id"] for h in hits], [row["chunk_id"] for row in rows])

    def test_round_trip_cosine_filter_and_metadata(self):
        self.assertEqual(document_key("example.pdf"), "87627033841afff3")
        chunks = self.write_chunks("E3", [[1], [2, 3], []])
        self.write_chunks("E3", [[9]], "other.pdf")
        initial = self.build("E3")
        self.assertTrue((self.indexes / "E3/index.npz").is_file())
        with self.assertRaisesRegex(ValueError, "embedder"):
            indexing.load_index("E3", self.indexes)
        index = indexing.load_index("E3", self.indexes, embedder=self.embedder)
        self.assertEqual(initial.search("A?"), index.search("A?"))
        self.assertEqual(len(index.search("A?", top_k=2)), 2)
        hits = index.search("A?", doc_id="example.pdf", top_k=10)
        np.testing.assert_allclose([row["score"] for row in hits], [1, 0.8, 0])
        for hit, chunk in zip(hits, chunks):
            self.assertEqual({k: hit[k] for k in chunk}, chunk)
        self.assertEqual(index.search("B?", 1, "example.pdf")[0]["pages"], [])
        self.assertEqual(index.search("A?", doc_id="unknown"), [])
        with self.assertRaises(ValueError):
            index.search(" ")
        with self.assertRaises(ValueError):
            index.search("A?", 0)

    def test_invalid_inputs_and_vectors(self):
        with self.assertRaisesRegex(ValueError, "没有可索引"):
            self.build("E1")
        rows = self.write_chunks("E1", [[1]])
        for vectors in ([], [[0, 0]], [[np.nan, 1]], [[1], [2]]):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                indexing.build_index("E1", self.chunks, self.indexes, embedder=lambda _: vectors)
        self.build("E1")
        bad = indexing.load_index("E1", self.indexes, embedder=lambda _: [[1]])
        with self.assertRaisesRegex(ValueError, "维度"):
            bad.search("A?")
        path = next((self.chunks / "E1").glob("*.jsonl"))
        for bad_rows in (rows * 2, [{**rows[0], "pages": [0]}], [{**rows[0], "experiment": "E3"}],
                         [{**rows[0], "retrieval_text": " "}]):
            write_jsonl(path, bad_rows)
            with self.assertRaises(ValueError):
                self.build("E1")

    def test_failed_rebuild_keeps_previous_index(self):
        self.write_chunks("E2", [[1]])
        self.build("E2")
        self.write_chunks("E2", [[8]])
        with patch("src.indexing.np.savez_compressed", side_effect=OSError("模拟写入失败")):
            with self.assertRaises(OSError):
                self.build("E2")
        old = indexing.load_index("E2", self.indexes, embedder=self.embedder)
        self.assertEqual(old.search("A?")[0]["pages"], [1])
        self.assertEqual(self.build("E2").search("A?")[0]["pages"], [8])


class QuestionAnsweringTests(PipelineFixture):
    def setUp(self):
        super().setUp()
        self.rows = self.write_chunks("E3", [[1, 2], [3], []])
        self.index = self.build("E3")

    def test_context_and_verified_citations(self):
        first, second, third = [row["chunk_id"] for row in self.rows]
        llm = Mock(return_value=json.dumps({
            "answer": "回答", "chunk_ids": [second, "虚构片段", first, second], "pages": [99],
        }))
        result = qa.answer_question(self.index, "A?", top_k=2, doc_id="example.pdf", llm=llm)
        messages, = llm.call_args.args
        context = json.loads(messages[1]["content"])
        self.assertEqual(context["question"], "A?")
        self.assertEqual(len(context["evidence"]), 2)
        self.assertEqual(context["evidence"][0], {
            "chunk_id": first, "doc_id": "example.pdf", "pages": [1, 2],
            "heading_path": ["标题"], "retrieval_text": "标题\nA",
        })
        self.assertEqual(result["experiment"], "E3")
        self.assertEqual(result["question"], "A?")
        self.assertEqual(result["answer_text"], "回答")
        self.assertEqual([c["chunk_id"] for c in result["citations"]], [first, second])
        self.assertEqual(result["citations"][0], {
            "chunk_id": first, "doc_id": "example.pdf", "pages": [1, 2],
            "score": 1.0, "heading_path": ["标题"],
        })
        for text in ("回答", "example.pdf", "第 1、2 页", "第 3 页", first, second):
            self.assertIn(text, result["answer"])
        self.assertNotIn(third, result["answer"])
        self.assertNotIn("虚构片段", result["answer"])

    def test_missing_pages_abstention_and_invalid_output(self):
        llm = Mock()
        result = qa.answer_question(self.index, "A?", doc_id="missing", llm=llm)
        llm.assert_not_called()
        self.assertEqual(result["citations"], [])
        llm.return_value = '{"answer":"无法核实","chunk_ids":["bad"]}'
        self.assertEqual(qa.answer_question(self.index, "A?", llm=llm)["answer"], qa.NO_ANSWER)
        llm.return_value = json.dumps({"answer": "B", "chunk_ids": [self.rows[2]["chunk_id"]]})
        result = qa.answer_question(self.index, "B?", llm=llm)
        self.assertIn("页码未知", result["answer"])
        self.assertEqual(result["citations"][0]["pages"], [])
        for invalid in ("bad", "{}", '{"answer":"A","chunk_ids":"x"}'):
            llm.return_value = invalid
            with self.assertRaises(ValueError):
                qa.answer_question(self.index, "A?", llm=llm)

    def test_chat_completions_request(self):
        messages = [{"role": "user", "content": "问题"}]
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        env = {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "test-model",
               "OPENAI_BASE_URL": "https://example.org/v1/"}
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            qa.chat_completion(messages)
        with patch.dict(os.environ, env), patch("src.qa.request.urlopen", return_value=response) as call:
            self.assertEqual(qa.chat_completion(messages, timeout=10), "ok")
        req, = call.call_args.args
        self.assertEqual(req.full_url, "https://example.org/v1/chat/completions")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(json.loads(req.data), {"model": "test-model", "messages": messages,
                                                "temperature": 0})
        self.assertEqual(call.call_args.kwargs["timeout"], 10)


class EvaluationTests(PipelineFixture):
    def setUp(self):
        super().setUp()
        self.write_chunks("E1", [[1], [2, 3], [4]])
        self.write_chunks("E2", [[2], [], [1]])
        self.write_chunks("E3", [[2, 3], [4], [1]])
        self.built = {}
        for exp in EXPERIMENTS:
            self.write_chunks(exp, [[2, 3, 4]], "other.pdf")
            self.built[exp] = self.build(exp)
        self.questions = [
            {"qid": "a", "question": "A?", "doc_id": "example.pdf", "gold_pages": [2, 3],
             "category": "table", "gold_answer": "alpha"},
            {"qid": "b", "question": "B?", "doc_id": "example.pdf", "gold_pages": [4],
             "gold_answer": "red red"},
        ]

    def test_page_metrics_and_cutoff(self):
        hits = [{"pages": []}, {"pages": [2, 3]}, {"pages": [3]}]
        scores = evaluation.retrieval_metrics(hits, [1, 2, 3, 3])
        self.assertEqual(scores, {"page_hit_at_k": 1, "page_recall_at_k": 2 / 3, "mrr": 0.5})
        self.assertEqual(sum(evaluation.retrieval_metrics([], [1]).values()), 0)
        llm = Mock()
        report = evaluation.evaluate(self.questions, self.built, top_k=1, llm=llm)
        llm.assert_not_called()
        table = report["experiments"]["E1"]["by_category"]["table"]
        self.assertEqual(table, {"count": 1, "page_hit_at_k": 0, "page_recall_at_k": 0, "mrr": 0})

    def test_qa_and_grouped_scores(self):
        def llm(messages):
            context = json.loads(messages[1]["content"])
            self.assertEqual(set(context), {"question", "evidence"})
            self.assertTrue(all(e["doc_id"] == "example.pdf" for e in context["evidence"]))
            answer = "ALPHA!" if context["question"] == "A?" else "red green"
            return json.dumps({"answer": answer, "chunk_ids": [context["evidence"][0]["chunk_id"]]})

        report = evaluation.evaluate(self.questions, self.built, top_k=2, run_qa=True, llm=llm)
        results = report["experiments"]
        self.assertEqual(results["E1"]["overall"], {
            "count": 2, "page_hit_at_k": 1, "page_recall_at_k": 1, "mrr": 0.75,
            "token_f1": 0.75, "exact_match": 0.5, "citation_page_hit": 0.5,
        })
        self.assertEqual(results["E2"]["overall"]["page_hit_at_k"], 0.5)
        self.assertEqual(results["E2"]["overall"]["page_recall_at_k"], 0.25)
        self.assertEqual(results["E2"]["overall"]["mrr"], 0.5)
        self.assertEqual(results["E3"]["by_category"]["general"]["mrr"], 0.5)
        table = results["E1"]["by_category"]["table"]
        self.assertEqual(table["page_hit_at_k"], 1)
        self.assertEqual(table["citation_page_hit"], 0)
        self.assertIn("引用页码命中率", evaluation.render_markdown(report))

    def test_chinese_tokens_and_numeric_answers(self):
        result = {"answer_text": "提高 ２.５％。", "citations": [{"pages": [3, 4]}]}
        scores = evaluation.answer_metrics(result, "提高2.5%", [4])
        self.assertEqual(scores, {"token_f1": 1, "exact_match": 1, "citation_page_hit": 1})
        scores = evaluation.answer_metrics(result, "提高-2.5%", [1])
        self.assertEqual(scores, {"token_f1": 2 / 3, "exact_match": 0, "citation_page_hit": 0})

    def test_invalid_dataset(self):
        first = self.questions[0]
        for rows in ([], [first, first], [{**first, "gold_pages": []}],
                     [{**first, "gold_pages": [True]}], [{**first, "doc_id": ""}],
                     [{**first, "gold_answer": ""}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluation.evaluate(rows, self.built, run_qa=True)
        bad = self.root / "bad.jsonl"
        bad.write_text("\n{bad}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            list(read_jsonl(bad))

    def test_retrieval_report_files(self):
        dataset = self.root / "questions.jsonl"
        write_jsonl(dataset, [{k: v for k, v in row.items() if k != "gold_answer"}
                              for row in self.questions])
        data, markdown = self.root / "results.json", self.root / "results.md"
        args = ["eval", str(dataset), "--top-k", "2", "--json", str(data), "--markdown", str(markdown)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as stdout, \
                patch("src.eval.load_index", side_effect=lambda exp, _: self.built[exp]):
            evaluation.main()
        report = json.loads(data.read_text(encoding="utf-8"))
        self.assertEqual(report["experiments"]["E2"]["overall"]["page_recall_at_k"], 0.25)
        self.assertEqual(stdout.getvalue(), markdown.read_text(encoding="utf-8"))
        self.assertIn("Page Hit@2", stdout.getvalue())
        self.assertIn("| table | E3 |", stdout.getvalue())
        self.assertNotIn("Token F1", stdout.getvalue())
