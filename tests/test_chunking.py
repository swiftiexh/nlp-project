"""验证 E3 的结构边界与超长单元格处理。"""

import re
import unittest

from src.chunking import _structured_chunks


class WhitespaceTokenizer:
    """测试切分行为时，每段非空白文本计为一个 Token。"""

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def encode(self, text, *, add_special_tokens, truncation):
        count = len(text.split()) + (2 if add_special_tokens else 0)
        return list(range(count))

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [match.span() for match in re.finditer(r"\S+", text)]}


def block(kind, number, text, page, heading, *, table=None, captions=None):
    return {
        "type": kind,
        "block_id": f"b{number}",
        "text": text,
        "pages": [page],
        "heading_path": [heading],
        "section_id": heading,
        "table": table,
        "caption_block_ids": captions or [],
    }


class StructuredChunkingTests(unittest.TestCase):
    def test_sections_and_table_boundaries(self):
        table = {
            "headers": ["Method", "Score"],
            "rows": [["Alpha uses four data tokens", "1"], ["Beta uses four data tokens", "2"]],
            "row_pages": [[3], [3]],
        }
        blocks = [
            block("heading", 1, "Results", 1, "Results"),
            block("paragraph", 2, "Text before table.", 2, "Results"),
            block("caption", 3, "Table caption", 2, "Results"),
            block("table", 4, "table", 3, "Results", table=table, captions=["b3"]),
            block("paragraph", 5, "Text after table.", 3, "Results"),
            block("heading", 6, "Discussion", 4, "Discussion"),
            block("paragraph", 7, "Discussion text.", 4, "Discussion"),
        ]
        chunks = _structured_chunks({"doc_id": "test.pdf", "blocks": blocks},
                                    WhitespaceTokenizer(), max_tokens=16, overlap=2)

        self.assertEqual([chunk["block_ids"] for chunk in chunks],
                         [["b2"], ["b4", "b3"], ["b4", "b3"], ["b5"], ["b7"]])
        for chunk in chunks[1:3]:
            self.assertIn("Method | Score", chunk["text"])
            self.assertIn("Table caption", chunk["retrieval_text"])
            self.assertEqual(chunk["pages"], [2, 3])
        self.assertTrue(all(chunk["token_count"] <= 16 for chunk in chunks))

    def test_long_cell_keeps_label_and_last_value(self):
        table = {
            "headers": ["Metric"],
            "rows": [[" ".join(f"value{i}" for i in range(25))]],
            "row_pages": [[2]],
        }
        blocks = [block("table", 1, "table", 2, "Results", table=table)]
        chunks = _structured_chunks({"doc_id": "test.pdf", "blocks": blocks},
                                    WhitespaceTokenizer(), max_tokens=12, overlap=2)

        self.assertGreater(len(chunks), 1)
        self.assertIn("value0", chunks[0]["text"])
        self.assertIn("value24", chunks[-1]["text"])
        for chunk in chunks:
            self.assertTrue(chunk["retrieval_text"].startswith("Results\nMetric:\n"))
            self.assertEqual(chunk["pages"], [2])
            self.assertLessEqual(chunk["token_count"], 12)
