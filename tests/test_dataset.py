"""使用临时 PDF 和本地标注验证数据准备，不下载模型或数据集。"""

import json
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pypdfium2 as pdfium

from src import dataset
from src.artifacts import document_key, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/midterm.yaml"
TEXT = "Pure-text (Plain-text)"


def sample(doc_id="example.pdf", **changes):
    return {
        "doc_id": doc_id, "doc_type": "Research report / Introduction",
        "question": "检索召回率是多少？", "answer": "62%", "answer_format": "Float",
        "evidence_pages": "[1]", "evidence_sources": "['Pure-text (Plain-text)']",
        **changes,
    }


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw"
        self.docs = self.raw / "documents"
        self.docs.mkdir(parents=True)
        self.out = self.root / "processed"
        self.samples = self.raw / "samples.json"
        self.config = {"paths": {"raw_dir": self.raw, "processed_dir": self.out}}

    def pdf(self, name="example.pdf", pages=3):
        path = self.docs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(pdfium.PdfDocument.new()) as pdf:
            for _ in range(pages):
                pdf.new_page(100, 100).close()
            pdf.save(path)
        return path

    def prepare(self, rows):
        self.samples.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return dataset.prepare_dataset(self.config)

    def snapshot(self):
        return {path.name: path.read_bytes() for path in self.out.iterdir()}

    def test_config_defaults_and_validation(self):
        config = dataset.load_config(CONFIG)
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["paths"], {"raw_dir": "data/raw", "processed_dir": "data/processed",
                                           "artifacts_dir": "artifacts", "results_dir": "results"})
        self.assertIs(config["dataset"]["require_text_layer"], True)
        self.assertEqual(config["dataset"]["dev"], {"max_docs": 3, "max_questions": 10})
        self.assertEqual(config["dataset"]["midterm"], {"max_docs": 30, "max_questions": 100})
        self.assertEqual(config["parser"], {"do_ocr": False, "do_table_structure": True})
        self.assertEqual(config["embedding"]["model"], "BAAI/bge-small-en-v1.5")
        self.assertEqual(config["embedding"]["query_prefix"],
                         "Represent this sentence for searching relevant passages: ")
        self.assertEqual(config["chunking"], {"max_tokens": 320, "overlap_tokens": 32,
                                              "hybrid_merge_peers": True})
        self.assertEqual(config["retrieval"], {"top_k": 5, "metric": "cosine",
                                               "context_budget_bge": 2048})
        self.assertEqual(config["llm"]["model"], "deepseek-chat")
        self.assertEqual(config["llm"]["base_url"], "https://api.deepseek.com/v1")
        self.assertIsNone(config["llm"]["enable_thinking"])
        self.assertNotIn("api_key", CONFIG.read_text(encoding="utf-8").lower())
        self.assertEqual(config["experiments"], ["E1", "E2", "E3"])
        bad = self.root / "bad.yaml"
        for text in ("{}", "seed: true", "dataset: {dev: {max_docs: -1}}",
                     "dataset: {midterm: {max_questions: 1.5}}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                paths = "" if text == "{}" else "paths: {raw_dir: raw, processed_dir: out}\n"
                bad.write_text(paths + text, encoding="utf-8")
                dataset.load_config(bad)

    def test_filter_preserves_answer_types_and_counts_each_exclusion_once(self):
        self.pdf()
        missing = [None, "  ", [], "[]", " N/A ", "Not answerable", "no answer", "unanswerable"]
        unsupported = ["Image", "Chart", "Generalized-text (Layout)", "Table illustration", "Other"]
        rows = [
            sample(answer=0, answer_format="Int"),
            sample(answer="Not answerable", answer_format="None", evidence_sources="[]"),
            sample(answer=["甲", "乙"], answer_format="List", evidence_sources='["Table"]'),
            sample(answer="['甲', '乙']", answer_format="List",
                   evidence_sources=[TEXT, "Table"], evidence_pages="[1, 2]"),
            *(sample(answer=value) for value in missing),
            *(sample(evidence_sources=["Table", label]) for label in unsupported),
            sample(evidence_sources=[TEXT, "Image", "Image", "Chart"]),
            *(sample(evidence_sources=value) for value in ([], None, "Table", [2], "('Table',)")),
        ]
        report = self.prepare(rows)
        self.assertEqual(report["total_questions"], len(rows))
        self.assertEqual(report["eligible_questions"], 3)
        self.assertEqual(report["excluded"], {"no_answer": len(missing) + 1,
                                               "unsupported_evidence_sources": len(unsupported) + 1,
                                               "invalid_evidence_sources": 5})
        self.assertEqual(report["unsupported_sources"], {
            "Image": 2, "Chart": 2, "Generalized-text (Layout)": 1,
            "Table illustration": 1, "Other": 1,
        })
        stats = report["splits"]["dev"]
        self.assertEqual(stats["source_types"], {"text_only": 1, "with_table": 2})
        self.assertEqual(stats["page_types"], {"single_page": 2, "multi_page": 1, "invalid": 0})
        self.assertEqual(stats["doc_types"], {"Research report / Introduction": 1})
        results = {row["qid"]: row for row in dataset.load_dataset("dev", self.out)}
        self.assertEqual(set(results), {"q00001", "q00003", "q00004"})
        for qid, row in results.items():
            original = rows[int(qid[1:]) - 1]
            self.assertEqual(row["answer"], original["answer"])
            self.assertEqual(row["answer_format"], original["answer_format"])
        self.assertEqual(results["q00001"]["evidence_sources"], [TEXT])
        self.assertEqual(results["q00003"]["evidence_sources"], ["Table"])

    def test_jsonl_physical_lines_and_safe_list_parsing(self):
        self.pdf()
        marker = self.root / "executed"
        attack = f"__import__('pathlib').Path({str(marker)!r}).touch()"
        lines = [
            json.dumps(sample(evidence_sources=f"{attack} or ['Table']")),
            "", "{bad json}",
            json.dumps(sample(evidence_sources="['Table']", evidence_pages=f"[{attack}]")),
            json.dumps(sample(evidence_pages="[1, 3]", evidence_sources='["Table"]')),
        ]
        self.samples.write_text("\n".join(lines), encoding="utf-8-sig")
        with patch("builtins.eval", side_effect=AssertionError("禁止使用 eval")):
            report = dataset.prepare_dataset(self.config)
        self.assertFalse(marker.exists())
        self.assertEqual(report["total_questions"], 4)
        self.assertEqual(report["excluded"], {"invalid_evidence_sources": 1, "invalid_sample": 1})
        rows = {row["qid"]: row for row in dataset.load_dataset("dev", self.out)}
        self.assertEqual(set(rows), {"q00004", "q00005"})
        self.assertIs(rows["q00004"]["page_eval_valid"], False)
        self.assertEqual(rows["q00004"]["evidence_pages"], [])
        self.assertEqual(rows["q00005"]["evidence_pages"], [1, 3])

    def test_require_text_layer_excludes_blank_pdf(self):
        self.pdf("blank.pdf", pages=2)
        self.config["dataset"] = {"require_text_layer": True}
        report = self.prepare([sample("blank.pdf")])
        self.assertEqual(report["excluded_documents"], {"no_text_layer": 1})
        self.assertEqual(report["excluded"], {"no_text_layer": 1})
        self.assertEqual(report["eligible_documents"], 0)
        with patch("src.dataset._pdf_has_text", return_value=True):
            ok = self.prepare([sample("blank.pdf")])
        self.assertEqual(ok["eligible_documents"], 1)

    def test_bad_pdfs_are_counted_by_document_and_question(self):
        self.pdf()
        (self.docs / "lfs.pdf").write_bytes(
            b"version https://git-lfs.github.com/spec/v1\r\noid sha256:abcd\r\nsize 456\r\n")
        (self.docs / "bad.pdf").write_bytes(b"%PDF-1.7\nbroken")
        self.pdf("empty.pdf", pages=0)
        self.pdf("../external.pdf")
        rows = [sample(name) for name in ("lfs.pdf", "bad.pdf", "missing.pdf", "empty.pdf",
                                          "lfs.pdf", "../external.pdf", "example.pdf")]
        report = self.prepare(rows)
        self.assertEqual(report["excluded_documents"], {
            "lfs_pointer": 1, "invalid_pdf": 2, "missing_pdf": 1, "invalid_doc_id": 1,
        })
        self.assertEqual(report["excluded"], {**report["excluded_documents"], "lfs_pointer": 2})
        self.assertEqual(report["eligible_documents"], 1)
        row, = dataset.load_dataset("dev", self.out)
        self.assertEqual(row["qid"], "q00007")

    def test_page_bounds_keep_qa_and_exact_raw_annotations(self):
        self.pdf(pages=3)
        pages = ["[3, 1, 3]", [1], [3], [0], [1, 4], [-1], [True], [1.0], ["1"],
                 [], None, "1", "broken"]
        self.config["dataset"] = {"dev": {"max_questions": len(pages)}}
        report = self.prepare([sample(evidence_pages=value) for value in pages])
        self.assertEqual(report["invalid_page_questions"], len(pages) - 3)
        self.assertEqual(report["excluded"], {})
        rows = sorted(dataset.load_dataset("dev", self.out), key=lambda row: row["qid"])
        self.assertEqual([row["evidence_pages_raw"] for row in rows], pages)
        expected = [[1, 3], [1], [3]] + [[]] * (len(pages) - 3)
        for row, valid in zip(rows, expected, strict=True):
            with self.subTest(qid=row["qid"]):
                self.assertIs(row["page_eval_valid"], bool(valid))
                self.assertEqual(row["evidence_pages"], valid)

    def test_output_schema_and_read_only_loader(self):
        doc_id = "reports/报告 A.pdf"
        path = self.pdf(doc_id)
        report = self.prepare([sample(doc_id)])
        self.assertEqual(set(self.snapshot()),
                         {"documents.jsonl", "dev.jsonl", "midterm.jsonl", "manifest.json"})
        self.assertEqual(json.loads((self.out / "manifest.json").read_text(encoding="utf-8")), report)
        self.assertEqual(report["doc_key_check"], {"checked": 1, "collisions": 0})
        doc, = read_jsonl(self.out / "documents.jsonl")
        self.assertFalse(Path(doc["pdf_path"]).is_absolute())
        self.assertTrue((ROOT / doc["pdf_path"]).samefile(path))
        self.assertEqual(doc, {"doc_id": doc_id, "doc_key": document_key(doc_id),
                               "pdf_path": doc["pdf_path"], "num_pages": 3,
                               "doc_type": "Research report / Introduction"})
        path.unlink()
        self.samples.unlink()
        before = self.snapshot()
        row, = dataset.load_dataset("dev", self.out)
        self.assertEqual(row, {**sample(doc_id), "qid": "q00001", "split": "dev",
                               "evidence_pages": [1], "evidence_pages_raw": "[1]",
                               "page_eval_valid": True, "evidence_sources": [TEXT]})
        self.assertEqual(dataset.load_dataset("midterm", self.out), [])
        with self.assertRaises(ValueError):
            dataset.load_dataset("../other", self.out)
        self.assertEqual(before, self.snapshot())

    def test_seeded_document_split_and_question_limits(self):
        rows = [sample(answer="")]
        for i in range(8):
            name = f"{i}.pdf"
            self.pdf(name)
            for _ in range(4):
                rows.append(sample(name, question=f"问题 {len(rows) + 1}"))
        self.config["dataset"] = {"dev": {"max_docs": 2, "max_questions": 3},
                                  "midterm": {"max_docs": 3, "max_questions": 5}}
        report = self.prepare(rows)
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["eligible_documents"], 8)
        self.assertEqual(report["unsampled_questions"], 24)
        seen = set()
        for split, doc_count, count in (("dev", 2, 3), ("midterm", 3, 5)):
            selected = dataset.load_dataset(split, self.out)
            ids = {row["doc_id"] for row in selected}
            self.assertTrue(ids.isdisjoint(seen))
            seen.update(ids)
            self.assertEqual(len(ids), doc_count)
            self.assertEqual(len(selected), count)
            self.assertEqual(report["splits"][split]["documents"], doc_count)
            self.assertEqual(report["splits"][split]["questions"], count)
            for row in selected:
                self.assertEqual(row["split"], split)
                self.assertEqual(row["qid"], f"q{int(row['question'].split()[1]):05d}")
        self.assertEqual({doc["doc_id"] for doc in read_jsonl(self.out / "documents.jsonl")}, seen)
        before = self.snapshot()
        dataset.prepare_dataset(self.config)
        self.assertEqual(before, self.snapshot())
        self.config["seed"] = 11
        dataset.prepare_dataset(self.config)
        self.assertNotEqual(before["dev.jsonl"], self.snapshot()["dev.jsonl"])

    def test_small_pool_and_empty_results(self):
        self.pdf("a.pdf")
        self.pdf("b.pdf")
        report = self.prepare([sample("a.pdf"), sample("b.pdf")])
        for split in ("dev", "midterm"):
            self.assertEqual(report["splits"][split]["documents"], 1)
            self.assertEqual(report["splits"][split]["questions"], 1)
        report = self.prepare([sample("a.pdf", evidence_sources=["Chart"])])
        self.assertEqual(report["eligible_questions"], 0)
        for name in ("dev", "midterm", "documents"):
            self.assertEqual((self.out / f"{name}.jsonl").read_bytes(), b"")

    def test_collision_stops_before_sampling_and_writing(self):
        self.pdf("a.pdf")
        self.pdf("b.pdf")
        self.config["dataset"] = {"dev": {"max_docs": 1}, "midterm": {"max_docs": 0}}
        with patch("src.dataset.document_key", return_value="0" * 16):
            with self.assertRaisesRegex(ValueError, r"doc_key.*a\.pdf.*b\.pdf"):
                self.prepare([sample("a.pdf"), sample("b.pdf")])
        self.assertFalse(self.out.exists())

    def test_failed_write_preserves_previous_files(self):
        self.pdf()
        self.prepare([sample()])
        before = self.snapshot()
        self.samples.write_text("[]", encoding="utf-8")
        with patch.object(Path, "write_text", side_effect=OSError("模拟写入失败")):
            with self.assertRaisesRegex(OSError, "模拟写入失败"):
                dataset.prepare_dataset(self.config)
        self.assertEqual(self.snapshot(), before)

    def test_module_cli_overrides(self):
        self.pdf("a.pdf")
        self.pdf("b.pdf")
        rows = [sample("a.pdf"), sample("b.pdf")] * 3
        self.samples.write_text(json.dumps(rows), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-m", "src.dataset", "--config", str(CONFIG),
             "--raw-dir", str(self.raw), "--processed-dir", str(self.out), "--seed", "0",
             "--no-require-text-layer",
             "--dev-docs", "1", "--dev-questions", "1",
             "--midterm-docs", "1", "--midterm-questions", "2"],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual(report["seed"], 0)
        self.assertEqual(report["config"]["dataset"]["dev"], {"max_docs": 1, "max_questions": 1})
        self.assertEqual(len(dataset.load_dataset("dev", self.out)), 1)
        self.assertEqual(len(dataset.load_dataset("midterm", self.out)), 2)


if __name__ == "__main__":
    unittest.main()
