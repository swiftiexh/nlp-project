"""抽检结构块和三组片段，列出需要对照原文核实的标题、表格和跨页来源。"""

import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path

from .artifacts import EXPERIMENTS, add_report_options, output_report, read_documents


def _coverage(records):
    return {
        "count": len(records),
        "pages": sorted({page for row in records for page in row["pages"]}),
        "without_pages": sum(not row["pages"] for row in records),
    }


def _block_summary(blocks):
    counts = Counter(dict.fromkeys(("heading", "paragraph", "table", "caption"), 0))
    counts.update(block["type"] for block in blocks)
    headings, multi_page, tables = [], [], []
    for block in blocks:
        source = {"block_id": block["block_id"], "pages": block["pages"]}
        if block["type"] == "heading" and len(headings) < 10:
            headings.append({**source, "heading_path": block["heading_path"]})
        if len(block["pages"]) > 1:
            text = " ".join(block["text"].split())
            excerpt = text if len(text) <= 100 else text[:50] + "…" + text[-50:]
            multi_page.append({**source, "type": block["type"], "excerpt": excerpt})
        if block["type"] == "table":
            table = block["table"]
            headers, rows = table["headers"], table["rows"]
            tables.append({
                **source,
                "headers": headers,
                "row_count": len(rows),
                "column_count": max(len(headers), max(map(len, rows), default=0)),
                "cross_page": len(block["pages"]) > 1 if block["pages"] else None,
                "rows_without_pages": len(rows) - sum(map(bool, table.get("row_pages", []))),
            })
    return {
        **_coverage(blocks),
        "type_counts": dict(counts),
        "headings": headings,
        "multi_page": multi_page,
        "tables": tables,
    }


def _chunk_summary(chunks, block_pages):
    counts = [chunk["token_count"] for chunk in chunks]
    coverage = _coverage(chunks)
    pages = set(coverage["pages"])
    return {
        **coverage,
        "max_token_count": max(counts, default=0),
        "avg_token_count": sum(counts) / len(counts) if counts else 0,
        "provenance_granularity": dict(Counter(c["provenance_granularity"] for c in chunks)),
        "missing_pages": sorted(set(block_pages) - pages),
        "extra_pages": sorted(pages - set(block_pages)),
    }


def inspect_documents(doc_ids=None, *, parsed_dir="artifacts/parsed", chunks_dir="artifacts/chunks"):
    """按文档汇总，保留只有结构块或只有部分实验结果的文档。"""
    if isinstance(doc_ids, str):
        doc_ids = [doc_ids]
    blocks = {doc_id: _block_summary(rows)
              for doc_id, rows in read_documents(parsed_dir, doc_ids=doc_ids)}
    experiments = {}
    for experiment in EXPERIMENTS:
        for doc_id, chunks in read_documents(chunks_dir, experiment=experiment, doc_ids=doc_ids):
            if doc_id not in blocks:
                blocks[doc_id] = _block_summary([])
            experiments[doc_id, experiment] = _chunk_summary(chunks, blocks[doc_id]["pages"])

    unknown = set(doc_ids or []) - blocks.keys()
    if unknown:
        raise ValueError(f"未找到文档 {', '.join(sorted(unknown))}")
    if not blocks:
        raise ValueError("未找到结构块或片段，请检查输入目录")
    documents = []
    for doc_id, summary in sorted(blocks.items()):
        documents.append({
            "doc_id": doc_id,
            "blocks": summary,
            "experiments": {exp: experiments.get((doc_id, exp)) for exp in EXPERIMENTS},
        })
    return {"documents": documents}


def _pages(pages):
    """连续页合并展示，保留中间断页的位置。"""
    ranges = []
    for _, group in groupby(enumerate(pages), key=lambda pair: pair[1] - pair[0]):
        values = [page for _, page in group]
        start, end = values[0], values[-1]
        ranges.append(str(start) if start == end else f"{start}–{end}")
    return "、".join(ranges) or "—"


def render_markdown(report):
    """展示前十个标题路径以及所有表格和跨页块。"""
    documents = report["documents"]
    lines = [f"# PDF 抽检报告（{len(documents)} 份）"]
    if len(documents) < 3:
        lines.append("\n建索引前请累计对照至少 3 份 PDF 原文。")
    for doc in documents:
        blocks = doc["blocks"]
        counts = Counter(blocks["type_counts"])
        lines.extend(["", f"## {doc['doc_id']}", ""])
        if not blocks["count"]:
            lines.append("缺少结构块文件。")
        lines.extend([
            f"共 {blocks['count']} 块，标题 {counts['heading']}，正文 {counts['paragraph']}，"
            f"列表 {counts['list']}，表格 {counts['table']}，图注 {counts['caption']}，"
            f"其他 {counts['other']}，无页码 {blocks['without_pages']}。"
            f"覆盖页码 {_pages(blocks['pages'])}。",
            "", f"### 标题路径样本（{len(blocks['headings'])}）", "",
        ])
        for heading in blocks["headings"]:
            lines.append(f"- {heading['block_id']}（页码 {_pages(heading['pages'])}）"
                         + " › ".join(heading["heading_path"]))
        lines.extend(["", f"### 表格（{len(blocks['tables'])}）", ""])
        for table in blocks["tables"]:
            cross_page = {True: "是", False: "否", None: "未知"}[table["cross_page"]]
            lines.append(f"- {table['block_id']}（页码 {_pages(table['pages'])}）"
                         f"表头 {' / '.join(table['headers']) or '未识别'}，"
                         f"{table['row_count']} 个数据行 × {table['column_count']} 列，"
                         f"跨页 {cross_page}，"
                         f"缺少行级页码 {table['rows_without_pages']} 行")
        lines.extend(["", f"### 跨页块（{len(blocks['multi_page'])}）", ""])
        for block in blocks["multi_page"]:
            lines.append(f"- {block['block_id']} {block['type']}（页码 {_pages(block['pages'])}）"
                         f"{block['excerpt']}")
        lines.extend([
            "", "### 切分对比", "",
            "| 实验 | 片段 | 最大 Token | 平均 Token | 来源粒度 | 无页码 | 覆盖页码 | 缺页 | 额外页 |",
            "|---|---:|---:|---:|---|---:|---|---|---|",
        ])
        for exp, stats in doc["experiments"].items():
            if stats is None:
                lines.append(f"| {exp} | 未生成 | — | — | — | — | — | — | — |")
                continue
            granularity = "，".join(f"{key} {n}" for key, n in stats["provenance_granularity"].items())
            lines.append(f"| {exp} | {stats['count']} | {stats['max_token_count']} | "
                         f"{stats['avg_token_count']:.2f} | {granularity} | {stats['without_pages']} | "
                         f"{_pages(stats['pages'])} | {_pages(stats['missing_pages'])} | "
                         f"{_pages(stats['extra_pages'])} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", action="extend", nargs="+", help="指定一份或多份文档，默认扫描全部")
    parser.add_argument("--parsed-dir", type=Path, default=Path("artifacts/parsed"))
    parser.add_argument("--chunks-dir", type=Path, default=Path("artifacts/chunks"))
    add_report_options(parser)
    args = parser.parse_args()
    try:
        report = inspect_documents(args.doc_id, parsed_dir=args.parsed_dir, chunks_dir=args.chunks_dir)
        output_report(report, render_markdown(report), args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
