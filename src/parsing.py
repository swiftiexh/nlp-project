"""将 PDF 解析为原始 Docling 文档和按阅读顺序排列的结构块。"""

import argparse
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableItem, TextItem

if __package__:
    from .artifacts import document_key
else:
    from artifacts import document_key  # 兼容直接运行 python src/parsing.py


LOGGER = logging.getLogger(__name__)
SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(?=[^\W\d_])")
TEXT_TYPES = {
    DocItemLabel.TITLE: "heading",
    DocItemLabel.SECTION_HEADER: "heading",
    DocItemLabel.LIST_ITEM: "list",
    DocItemLabel.CAPTION: "caption",
    DocItemLabel.TEXT: "paragraph",
    DocItemLabel.PARAGRAPH: "paragraph",
}
EXCLUDED_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}


def _pages(item):
    return sorted({source.page_no for source in item.prov})


def _table_data(item):
    grid = item.data.grid
    header_rows = 0
    # 只将表格开头连续且由 Docling 标为列标题的行视为表头。
    for row in grid:
        if not any(cell.column_header for cell in row):
            break
        header_rows += 1

    headers = []
    for column in zip(*grid[:header_rows]):
        labels = dict.fromkeys(cell.text.strip() for cell in column if cell.text.strip())
        headers.append(" / ".join(labels))
    rows = [[cell.text.strip() for cell in row] for row in grid[header_rows:]]
    pages = _pages(item)
    # 跨页表格缺少行级来源时，保留表格页码，行级页码记为空。
    row_pages = [pages.copy() if len(pages) == 1 else None for _ in rows]
    return {
        "headers": headers,
        "rows": rows,
        "row_pages": row_pages,
        "cells": [cell.model_dump(mode="json") for cell in item.data.table_cells],
    }


def _table_text(table):
    rows = table["rows"]
    if table["headers"]:
        rows = [table["headers"], *rows]
    return "\n".join(" | ".join(cell.replace("\n", " ") for cell in row) for row in rows)


def _reading_order(document):
    items = [item for item, _ in document.iterate_items()]
    seen_refs = {item.self_ref for item in items}
    for item in items:
        yield item
        # 图片内容不参加文本检索，但显式关联的说明文字仍可保留。
        for ref in getattr(item, "captions", []):
            if ref.cref not in seen_refs:
                seen_refs.add(ref.cref)
                yield ref.resolve(document)


def _add_heading(stack, item, text, use_explicit_levels):
    if item.label == DocItemLabel.SECTION_HEADER:
        if use_explicit_levels:
            level = item.level
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, (), text))
            return "Docling 层级"

        match = SECTION_NUMBER.match(text)
        if match:
            number = tuple(match[1].split("."))
            level = len(number)
            # 编号回退只沿用实际出现过的父标题，例如 3 → 3.2。
            while stack:
                parent_level, parent_number, _ = stack[-1]
                if parent_level < level and parent_number == number[:parent_level]:
                    break
                stack.pop()
            method = "标题编号" if stack else "平铺"
            stack.append((level, number, text))
            return method

    stack[:] = [(1, (), text)]
    return "平铺"


def build_blocks(document, doc_id):
    """提取标准化结构块，并保留可回查原始文档的元素引用。"""
    items = list(_reading_order(document))
    use_explicit_levels = any(
        item.label == DocItemLabel.SECTION_HEADER and item.level > 1 for item in items
    )
    methods = set()
    heading_stack = []
    section_id = None
    blocks = []
    for item in items:
        table = None
        if isinstance(item, TableItem):
            kind = "table"
            table = _table_data(item)
            text = _table_text(table)
        elif isinstance(item, TextItem) and item.label not in EXCLUDED_LABELS:
            kind = TEXT_TYPES.get(item.label, "other")
            text = item.text.strip()
        else:
            continue

        if not text.strip(" |\n"):
            continue

        order = len(blocks) + 1
        if kind == "heading":
            section_id = f"s{order:05d}"
            methods.add(_add_heading(heading_stack, item, text, use_explicit_levels))
        blocks.append({
            "doc_id": doc_id,
            "block_id": f"b{order:05d}",
            "order": order,
            "type": kind,
            "text": text,
            "pages": _pages(item),
            "heading_path": [title for _, _, title in heading_stack],
            "section_id": section_id,
            "source_refs": [item.self_ref],
            "caption_block_ids": [],
            "table": table,
        })

    blocks_by_ref = {block["source_refs"][0]: block for block in blocks}
    for item in items:
        block = blocks_by_ref.get(item.self_ref)
        if block is not None:
            block["caption_block_ids"] = [
                blocks_by_ref[ref.cref]["block_id"]
                for ref in getattr(item, "captions", [])
                if ref.cref in blocks_by_ref
            ]
    LOGGER.info("%s 的标题层级来源为 %s", doc_id, ", ".join(sorted(methods)) or "无")
    return blocks


def parse_pdf(pdf_path, doc_id, config):
    """返回原始 Docling 文档和标准化结构块，供三种切分策略复用。"""
    parser_config = config.get("parser", {})
    options = PdfPipelineOptions(
        do_ocr=parser_config.get("do_ocr", False),
        do_table_structure=parser_config.get("do_table_structure", True),
        artifacts_path=parser_config.get("artifacts_path"),
    )
    LOGGER.info("解析 %s，OCR=%s，表格结构识别=%s", doc_id, options.do_ocr, options.do_table_structure)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    result = converter.convert(Path(pdf_path), raises_on_error=False)
    if result.status != ConversionStatus.SUCCESS:
        details = "；".join(error.error_message for error in result.errors)
        raise RuntimeError(f"{doc_id} 解析状态为 {result.status.value}。{details}")

    document = result.document
    blocks = build_blocks(document, doc_id)
    if not blocks:
        raise RuntimeError(f"未从 {doc_id} 提取到可用的结构块")
    missing_pages = sum(not block["pages"] for block in blocks)
    if missing_pages:
        LOGGER.warning("%s 有 %d 个结构块缺少来源页码", doc_id, missing_pages)
    return {"doc_id": doc_id, "docling_document": document, "blocks": blocks}


def _cache_paths(doc_id, output_dir):
    doc_key = document_key(doc_id)
    directory = Path(output_dir)
    return directory / f"{doc_key}.docling.json", directory / f"{doc_key}.blocks.jsonl"


def save_parsed(parsed, output_dir):
    """将原始文档和结构块分别写入约定的缓存文件。"""
    document_path, blocks_path = _cache_paths(parsed["doc_id"], output_dir)
    document_path.parent.mkdir(parents=True, exist_ok=True)
    # 两个文件都序列化成功后，再替换已有缓存。
    with TemporaryDirectory(dir=document_path.parent) as temp_dir:
        staged_document = Path(temp_dir) / document_path.name
        staged_blocks = Path(temp_dir) / blocks_path.name
        parsed["docling_document"].save_as_json(staged_document)
        with staged_blocks.open("w", encoding="utf-8") as file:
            for block in parsed["blocks"]:
                file.write(json.dumps(block, ensure_ascii=False) + "\n")
        staged_document.replace(document_path)
        staged_blocks.replace(blocks_path)
    return document_path, blocks_path


def load_parsed(doc_id, output_dir):
    """读取缓存，返回与 parse_pdf 相同的数据结构。"""
    document_path, blocks_path = _cache_paths(doc_id, output_dir)
    document = DoclingDocument.load_from_json(document_path)
    with blocks_path.open(encoding="utf-8") as file:
        blocks = [json.loads(line) for line in file if line.strip()]
    return {"doc_id": doc_id, "docling_document": document, "blocks": blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--doc-id", help="文档 ID，默认使用 PDF 文件名")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/parsed"))
    parser.add_argument("--model-dir", type=Path, help="已下载的 Docling 模型目录")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = {"parser": {"artifacts_path": args.model_dir}}
        parsed = parse_pdf(args.pdf, args.doc_id or args.pdf.name, config)
        document_path, blocks_path = save_parsed(parsed, args.output_dir)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    LOGGER.info("已保存 %s 和 %s，共 %d 个结构块", document_path, blocks_path, len(parsed["blocks"]))


if __name__ == "__main__":
    main()
