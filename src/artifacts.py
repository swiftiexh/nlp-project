"""共用的文档标识、JSONL 读取和报告写入工具。"""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


EXPERIMENTS = ("E1", "E2", "E3")


def document_key(doc_id):
    return hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16]


def valid_pages(pages):
    return isinstance(pages, list) and all(type(p) is int and p > 0 for p in pages)


def read_jsonl(path):
    """逐行读取 JSON 对象，格式错误时指出文件和行号。"""
    with Path(path).open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} 第 {number} 行不是有效的 JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path} 第 {number} 行应为 JSON 对象")
            yield record


def read_documents(directory, *, experiment=None, doc_ids=None):
    """按文件读取结构块或片段，以记录内的文档 ID 为准。"""
    directory = Path(directory)
    pattern = "*.blocks.jsonl"
    if experiment is not None:
        if experiment not in EXPERIMENTS:
            raise ValueError(f"未知实验编号 {experiment}")
        directory = directory / experiment
        pattern = "*.jsonl"

    seen = set()
    for path in sorted(directory.glob(pattern)):
        records = read_jsonl(path)
        first = next(records, None)
        if first is None:
            raise ValueError(f"{path} 没有记录")
        doc_id = first.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{path} 缺少文档 ID")
        if doc_ids and doc_id not in doc_ids:
            continue
        if doc_id in seen:
            raise ValueError(f"{directory} 中有重复文档 {doc_id}")
        seen.add(doc_id)
        rows = [first, *records]
        for row in rows:
            if row.get("doc_id") != doc_id or row.get("experiment") != experiment:
                raise ValueError(f"{path} 中的文档 ID 或实验编号不一致")
            if not valid_pages(row.get("pages")):
                raise ValueError(f"{path} 的 pages 应为从 1 开始的页码列表，可为空")
        yield doc_id, rows


@contextmanager
def atomic_path(path):
    """在目标的同一文件系统内暂存，写入成功后再整体替换。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        yield staged
        staged.replace(path)


def add_report_options(parser):
    parser.add_argument("--json", type=Path, help="JSON 报告路径")
    parser.add_argument("--markdown", type=Path, help="Markdown 报告路径")


def output_report(report, markdown, args):
    """终端显示和 Markdown 文件共用同一份报告。"""
    if args.json:
        with atomic_path(args.json) as staged:
            staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    if args.markdown:
        with atomic_path(args.markdown) as staged:
            staged.write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
