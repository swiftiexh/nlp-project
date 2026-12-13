"""按统一实验格式生成文档片段。"""

import argparse
import json
import logging
import re
from bisect import bisect_right
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import document_key


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
LOGGER = logging.getLogger(__name__)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def _linearize(blocks):
    """拼接正文并记录每个块在原始字符串中的字符区间。"""
    parts = []
    spans = []
    position = 0
    for block in blocks:
        if parts:
            position += 2
        text = block["text"]
        end = position + len(text)
        spans.append((position, end, block))
        parts.append(text)
        position = end
    return "\n\n".join(parts), spans


def _chunk_record(doc_id, experiment, order, text, retrieval_text, count, blocks):
    sections = {block["section_id"] for block in blocks}
    section_id = sections.pop() if len(sections) == 1 else None
    pages = sorted({page for block in blocks for page in block["pages"]})
    if not pages:
        granularity = "unknown"
    elif all(len(block["pages"]) == 1 for block in blocks):
        granularity = "span"
    else:
        # 只有元素级页码时保留原始页码集合，避免猜测跨页元素的边界。
        granularity = "element"
    return {
        "doc_id": doc_id,
        "chunk_id": f"{experiment}:{document_key(doc_id)}:{order:05d}",
        "experiment": experiment,
        "order": order,
        "text": text,
        "retrieval_text": retrieval_text,
        "pages": pages,
        "provenance_granularity": granularity,
        "heading_path": blocks[0]["heading_path"] if section_id is not None else [],
        "section_id": section_id,
        "block_ids": [block["block_id"] for block in blocks],
        "types": list(dict.fromkeys(block["type"] for block in blocks)),
        "token_count": count,
    }


def _token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


def _with_context(context, text):
    return f"{context}\n{text}" if context else text


def _token_windows(text, tokenizer, max_tokens, overlap, *, context=""):
    """按 Token 开窗，返回原文字符区间及对实际片段重新计算的长度。"""
    window_size = max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= overlap < window_size:
        raise ValueError("重叠长度必须非负且小于扣除特殊 Token 后的窗口长度")
    if context:
        window_size = max_tokens - _token_count(tokenizer, context)
        if window_size <= 0:
            raise ValueError("上下文已用完片段的 Token 预算")

    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    start = 0
    while start < len(offsets):
        stop = min(start + window_size, len(offsets))
        left = offsets[start][0]
        while stop > start:
            right = offsets[stop - 1][1]
            count = _token_count(tokenizer, _with_context(context, text[left:right]))
            # 原文子串单独编码时，词边界的变化可能使 Token 数增加。
            if count <= max_tokens:
                break
            stop -= 1
        if stop == start:
            raise ValueError("Token 预算不足，无法容纳当前字符")
        yield left, right, count
        if stop == len(offsets):
            break
        start = max(start + 1, stop - overlap)


def _fixed_length_chunks(parsed, tokenizer, max_tokens, overlap):
    text, spans = _linearize(parsed["blocks"])
    block_ends = [end for _, end, _ in spans]
    chunks = []
    for left, right, count in _token_windows(text, tokenizer, max_tokens, overlap):
        blocks = []
        index = bisect_right(block_ends, left)
        while index < len(spans) and spans[index][0] < right:
            blocks.append(spans[index][2])
            index += 1
        chunk_text = text[left:right]
        chunks.append(_chunk_record(
            parsed["doc_id"], "E1", len(chunks) + 1, chunk_text, chunk_text, count, blocks,
        ))
    return chunks


def _hybrid_chunks(parsed, tokenizer, max_tokens, overlap, merge_peers):
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from docling_core.types.doc import DocItemLabel

    from .parsing import EXCLUDED_LABELS

    # Docling 的计数不含特殊 Token，传入扣除后的正文及元数据预算。
    content_budget = max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= overlap < content_budget:
        raise ValueError("重叠长度必须非负且小于扣除特殊 Token 后的窗口长度")
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=content_budget),
        merge_peers=merge_peers,
        always_emit_headings=True,
    )
    document = parsed["docling_document"]
    labels = {item.label for item in document.texts} - EXCLUDED_LABELS
    # 保留图片节点供 Docling 提取关联图注，默认序列化器不输出图片像素。
    labels.update({DocItemLabel.TABLE, DocItemLabel.PICTURE})
    blocks_by_ref = {
        ref: block for block in parsed["blocks"] for ref in block["source_refs"]
    }
    seen_refs = set()
    overflow_count = 0
    chunks = []
    for chunk in chunker.chunk(dl_doc=document, labels=labels):
        retrieval_text = chunker.contextualize(chunk=chunk)
        if not retrieval_text.strip():
            continue

        headings = chunk.meta.headings or []
        # 只从原始内容元素定位来源页。标题前缀本身不增加证据页。
        source_items = {
            item.self_ref: item for item in chunk.meta.doc_items
            if item.label not in EXCLUDED_LABELS
        }
        if chunk.text.strip():
            source_items = {
                ref: item for ref, item in source_items.items()
                if item.label not in {DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER}
            }
        seen_refs.update(source_items)
        pages = sorted({source.page_no for item in source_items.values() for source in item.prov})
        blocks = [blocks_by_ref[ref] for ref in source_items if ref in blocks_by_ref]

        count = _token_count(tokenizer, retrieval_text)
        # 标题独立成块时，Docling 把标题放在元数据里，正文可能为空。
        raw_text = chunk.text if chunk.text.strip() else retrieval_text.strip()
        segments = [(raw_text, retrieval_text, count)]
        if count > max_tokens:
            overflow_count += 1
            body_start = len(retrieval_text) - len(raw_text) if retrieval_text.endswith(raw_text) else 0
            segments = []
            for left, right, size in _token_windows(retrieval_text, tokenizer, max_tokens, overlap):
                snippet = retrieval_text[left:right]
                body = retrieval_text[max(left, body_start):right]
                segments.append((body or snippet, snippet, size))

        for raw, enhanced, size in segments:
            record = _chunk_record(
                parsed["doc_id"], "E2", len(chunks) + 1, raw, enhanced, size, blocks,
            )
            record["heading_path"] = headings
            record["pages"] = pages
            record["provenance_granularity"] = "element" if pages else "unknown"
            chunks.append(record)

    missing_blocks = {
        ref for ref, block in blocks_by_ref.items()
        if block["type"] != "heading" and ref not in seen_refs
    }
    if missing_blocks:
        LOGGER.warning("E2 有 %d 个非标题元素未绑定到输出片段，示例引用为 %s",
                       len(missing_blocks), ", ".join(sorted(missing_blocks)[:5]))
    LOGGER.info("E2 官方输出中有 %d 个片段需要按长度再次切分", overflow_count)
    return chunks


def _pack_units(units, fits, separator):
    """贪心合并相邻单元。单个超长单元留给调用方细分。"""
    group = []
    for unit in units:
        if group and not fits(separator.join(text for text, _ in [*group, unit])):
            yield group
            group = []
        group.append(unit)
    if group:
        yield group


def _split_body(text, tokenizer, max_tokens, overlap, context):
    """先沿句子或自然换行拆分，仍过长的单元用 Token 窗口处理。"""
    def fits(body):
        return _token_count(tokenizer, _with_context(context, body)) <= max_tokens

    if fits(text):
        yield text
        return

    sentences = [(part.strip(), None) for part in SENTENCE_BOUNDARY.split(text) if part.strip()]
    for group in _pack_units(sentences, fits, " "):
        body = " ".join(part for part, _ in group)
        if fits(body):
            yield body
        else:
            for left, right, _ in _token_windows(
                body, tokenizer, max_tokens, overlap, context=context,
            ):
                yield body[left:right]


def _table_fragments(table, tokenizer, max_tokens, overlap, context):
    """按完整数据行分组；单行过长时按单元格细分，并保留对应列名。"""
    def fits(body):
        return _token_count(tokenizer, _with_context(context, body)) <= max_tokens

    def render_row(cells):
        return " | ".join(cell.replace("\n", " ") for cell in cells)

    headers = table["headers"]
    rows = table["rows"]
    header = render_row(headers)
    if not rows:
        for body in _split_body(header, tokenizer, max_tokens, overlap, context):
            yield body, []
        return

    units = [(render_row(row), row_index) for row_index, row in enumerate(rows)]
    for group in _pack_units(units, lambda body: fits(_with_context(header, body)), "\n"):
        body = _with_context(header, "\n".join(text for text, _ in group))
        if fits(body):
            yield body, [index for _, index in group]
            continue

        _, index = group[0]
        LOGGER.info("E3 表格第 %d 个数据行超限，按单元格切分", index + 1)
        cells = []
        for column, value in enumerate(rows[index]):
            label = headers[column] if column < len(headers) else ""
            label = label or f"Column {column + 1}"
            cells.append((f"{label}: {value}", label))

        for cell_group in _pack_units(cells, fits, "\n"):
            body = "\n".join(text for text, _ in cell_group)
            if fits(body):
                yield body, [index]
                continue

            cell, label = cell_group[0]
            label_prefix = f"{label}:"
            cell_context = _with_context(context, label_prefix)
            if _token_count(tokenizer, cell_context) < max_tokens:
                # 极长单元格只对值开窗，并在每段重复对应的列名。
                value = cell[len(label_prefix):].lstrip()
                for left, right, _ in _token_windows(
                    value, tokenizer, max_tokens, overlap, context=cell_context,
                ):
                    yield _with_context(label_prefix, value[left:right]), [index]
            else:
                LOGGER.info("E3 列名过长，列名与数据一起分段")
                for body in _split_body(cell, tokenizer, max_tokens, overlap, context):
                    yield body, [index]


def _table_source(block, row_indices):
    """行和重复表头都有可靠来源时使用细粒度页码。"""
    table = block["table"]
    row_pages = [table["row_pages"][index] for index in row_indices]
    if table["headers"]:
        row_pages.append(table.get("header_pages"))
    if row_pages and all(row_pages):
        return {**block, "pages": sorted({page for pages in row_pages for page in pages})}
    return block


def _structured_chunks(parsed, tokenizer, max_tokens, overlap):
    blocks = parsed["blocks"]
    blocks_by_id = {block["block_id"]: block for block in blocks}
    caption_ids = {
        caption_id for block in blocks if block["type"] == "table"
        for caption_id in block["caption_block_ids"]
    }
    chunks = []

    def emit(body, context, sources):
        retrieval_text = _with_context(context, body)
        count = _token_count(tokenizer, retrieval_text)
        if not body.strip() or count > max_tokens:
            raise ValueError(f"E3 片段为空或超出 Token 预算，来源 {sources[0]['block_id']}")
        record = _chunk_record(
            parsed["doc_id"], "E3", len(chunks) + 1, body, retrieval_text, count, sources,
        )
        # 关联图注可能来自别处，片段的章节仍由正文或表格本身决定。
        record["heading_path"] = sources[0]["heading_path"]
        record["section_id"] = sources[0]["section_id"]
        chunks.append(record)

    # 为正文至少留出少量预算。标题极长时先省去较远的父标题。
    context_limit = max_tokens - max(1, min(32, max_tokens // 4))
    for _, section in groupby(blocks, key=lambda block: block["section_id"]):
        section = list(section)
        headings = [block for block in section if block["type"] == "heading"]
        heading_path = section[0]["heading_path"].copy()
        while heading_path and _token_count(tokenizer, "\n".join(heading_path)) > context_limit:
            heading_path.pop(0)
        if heading_path != section[0]["heading_path"]:
            LOGGER.info("E3 章节 %s 的标题前缀过长，已缩短", section[0]["section_id"])
        context = "\n".join(heading_path)
        content = [block for block in section if block["type"] != "heading"
                   and block["block_id"] not in caption_ids]
        if not content or not heading_path:
            for heading in headings:
                for body in _split_body(heading["text"], tokenizer, max_tokens, overlap, ""):
                    emit(body, "", [heading])

        # 除了章节边界，表格也会打断正文的合并。
        for is_table, group in groupby(content, key=lambda block: block["type"] == "table"):
            if not is_table:
                def fits(body):
                    return _token_count(tokenizer, _with_context(context, body)) <= max_tokens

                units = ((block["text"], block) for block in group)
                for packed in _pack_units(units, fits, "\n\n"):
                    body = "\n\n".join(text for text, _ in packed)
                    for part in _split_body(body, tokenizer, max_tokens, overlap, context):
                        emit(part, context, [block for _, block in packed])
                continue

            for block in group:
                captions = [blocks_by_id[cid] for cid in block["caption_block_ids"]
                            if cid in blocks_by_id]
                table_context = _with_context(context, "\n".join(cap["text"] for cap in captions)).strip()
                if captions and _token_count(tokenizer, table_context) > context_limit:
                    LOGGER.info("E3 表格 %s 的说明文字过长，单独切分", block["block_id"])
                    for caption in captions:
                        for body in _split_body(caption["text"], tokenizer, max_tokens, overlap, context):
                            emit(body, context, [caption])
                    table_context = context
                    captions = []
                for body, row_indices in _table_fragments(
                    block["table"], tokenizer, max_tokens, overlap, table_context,
                ):
                    emit(body, table_context, [_table_source(block, row_indices), *captions])
    return chunks


def build_chunks(parsed, experiment, config):
    """从解析结果生成统一格式的片段。"""
    from transformers import AutoTokenizer

    if experiment not in {"E1", "E2", "E3"}:
        raise ValueError(f"未知实验编号 {experiment}")
    options = config.get("chunking", {})
    model = config.get("embedding", {}).get("model", DEFAULT_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("切分需要能提供字符偏移量的 Fast Tokenizer")
    max_tokens = options.get("max_tokens", 320)
    overlap = options.get("overlap_tokens", 32)
    if experiment == "E1":
        return _fixed_length_chunks(parsed, tokenizer, max_tokens, overlap)
    if experiment == "E3":
        return _structured_chunks(parsed, tokenizer, max_tokens, overlap)
    return _hybrid_chunks(parsed, tokenizer, max_tokens, overlap,
                          options.get("hybrid_merge_peers", True))


def main():
    from .parsing import load_parsed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_id", help="解析时使用的文档 ID")
    parser.add_argument("--experiment", choices=("E1", "E2", "E3"), default="E1")
    parser.add_argument("--parsed-dir", type=Path, default=Path("artifacts/parsed"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/chunks"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parsed = load_parsed(args.doc_id, args.parsed_dir)
    chunks = build_chunks(parsed, args.experiment, {})
    if not chunks:
        parser.exit(1, f"{args.doc_id} 没有可切分的文本\n")

    output = args.output_dir / args.experiment / f"{document_key(args.doc_id)}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / output.name
        with staged.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        staged.replace(output)
    max_count = max(chunk["token_count"] for chunk in chunks)
    print(f"已保存 {output}，共 {len(chunks)} 个片段，最大长度 {max_count} Token")


if __name__ == "__main__":
    main()
