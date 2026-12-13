"""准备 MMLongBench-Doc 文本和表格问答子集，按文档隔离 dev 和 midterm。"""

import argparse
import ast
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from itertools import islice, zip_longest
from pathlib import Path

import yaml

from .artifacts import atomic_path, document_key, read_jsonl, valid_pages


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIMITS = {
    "dev": {"max_docs": 3, "max_questions": 10},
    "midterm": {"max_docs": 15, "max_questions": 100},
}
ALLOWED_SOURCES = {"pure-text (plain-text)", "pure-text", "plain-text", "text", "table"}
NO_ANSWERS = {"", "[]", "not answerable", "unanswerable", "no answer", "no_answer",
              "n/a", "none", "null", "nan", "无答案", "无法回答"}


def _settings(config):
    """只校验本阶段使用的配置，允许直接传入含 Path 的字典。"""
    if not isinstance(config, dict) or not isinstance(config.get("paths"), dict):
        raise ValueError("配置需要 paths 字典")
    paths = {}
    for name in ("raw_dir", "processed_dir"):
        value = config["paths"].get(name)
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"paths.{name} 应为非空路径")
        paths[name] = str(value)
    seed = config.get("seed", 42)
    if type(seed) is not int:
        raise ValueError("seed 应为整数")
    dataset = config.get("dataset", {})
    if not isinstance(dataset, dict):
        raise ValueError("dataset 应为字典")
    require_text = dataset.get("require_text_layer", False)
    if type(require_text) is not bool:
        raise ValueError("dataset.require_text_layer 应为布尔值")
    limits = {}
    for split, defaults in DEFAULT_LIMITS.items():
        options = dataset.get(split, {})
        if not isinstance(options, dict):
            raise ValueError(f"dataset.{split} 应为字典")
        limits[split] = {}
        for name, default in defaults.items():
            value = options.get(name, default)
            if type(value) is not int or value < 0:
                raise ValueError(f"dataset.{split}.{name} 应为非负整数")
            limits[split][name] = value
    return seed, paths, limits, require_text


def load_config(path):
    """安全加载统一配置，保留其他阶段的配置项。"""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _settings(config)
    return config


def _records(data):
    """数组按元素编号，JSONL 按物理行编号，空行和坏行均不改变后续 qid。"""
    text = data.decode("utf-8-sig")
    if text.lstrip().startswith("["):
        yield from enumerate(json.loads(text), 1)
        return
    for index, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            yield index, json.loads(line)
        except json.JSONDecodeError:
            yield index, None


def _parse_list(value):
    """兼容 JSON 数组和官方标注中的单引号列表，解析失败返回 None。"""
    if isinstance(value, str):
        for parse in (json.loads, ast.literal_eval):
            try:
                value = parse(value)
                break
            except (SyntaxError, ValueError, RecursionError):
                continue
    return value if isinstance(value, list) else None


def _has_answer(value):
    if isinstance(value, str):
        return value.strip().casefold().rstrip(".") not in NO_ANSWERS
    if isinstance(value, list):
        return any(_has_answer(item) for item in value)
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _sample_error(row, sources):
    if not isinstance(row.get("doc_id"), str) or not row["doc_id"].strip():
        return "invalid_doc_id"
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        return "invalid_question"
    if row.get("doc_type") is not None and not isinstance(row["doc_type"], str):
        return "invalid_sample"
    if not _has_answer(row.get("answer")) or row.get("answer_format") == "None":
        return "no_answer"
    if not sources or not all(isinstance(s, str) and s.strip() for s in sources):
        return "invalid_evidence_sources"
    return None


def _pdf_has_text(pdf):
    for page in pdf:
        try:
            textpage = page.get_textpage()
            try:
                if textpage.get_text_range().strip():
                    return True
            finally:
                textpage.close()
        finally:
            page.close()
    return False


def _pdf_pages(directory, doc_id, *, require_text_layer=False):
    """一个候选文档只检查一次，返回物理页数和失败原因。"""
    import pypdfium2 as pdfium

    path = directory / doc_id
    if Path(doc_id).is_absolute() or ".." in Path(doc_id).parts or "\0" in doc_id:
        return 0, "invalid_doc_id"
    try:
        if not path.resolve().is_relative_to(directory.resolve()):
            return 0, "invalid_doc_id"
        if not path.is_file():
            return 0, "missing_pdf"
        with path.open("rb") as file:
            if file.readline(128).strip() == b"version https://git-lfs.github.com/spec/v1":
                return 0, "lfs_pointer"
        with closing(pdfium.PdfDocument(path)) as pdf:
            count = len(pdf)
            if count <= 0:
                return 0, "invalid_pdf"
            if require_text_layer and not _pdf_has_text(pdf):
                return 0, "no_text_layer"
    except (OSError, pdfium.PdfiumError):
        return 0, "invalid_pdf"
    return count, None


def _candidates(data, directory, *, require_text_layer=False):
    grouped = defaultdict(list)
    excluded = Counter()
    unsupported_sources = Counter()
    total = 0
    for index, row in _records(data):
        total += 1
        if not isinstance(row, dict):
            excluded["invalid_sample"] += 1
            continue
        sources = _parse_list(row.get("evidence_sources"))
        reason = _sample_error(row, sources)
        if reason:
            excluded[reason] += 1
            continue
        unsupported = {s.strip() for s in sources if s.strip().casefold() not in ALLOWED_SOURCES}
        if unsupported:
            # 排除原因每题只计一次，另按标签统计混合来源。
            excluded["unsupported_evidence_sources"] += 1
            unsupported_sources.update(sorted(unsupported))
            continue
        grouped[row["doc_id"]].append({
            "qid": f"q{index:05d}", "doc_id": row["doc_id"], "question": row["question"],
            "answer": row["answer"], "answer_format": row.get("answer_format"),
            "evidence_pages_raw": row.get("evidence_pages"), "evidence_sources": sources,
            "doc_type": row.get("doc_type") or "unknown",
        })

    keys = {}
    documents = {}
    candidates = {}
    excluded_docs = Counter()
    invalid_pages = 0
    for doc_id, rows in grouped.items():
        key = document_key(doc_id)
        if key in keys:
            raise ValueError(f"doc_key {key} 碰撞：{keys[key]} 和 {doc_id}")
        keys[key] = doc_id
        count, reason = _pdf_pages(directory, doc_id, require_text_layer=require_text_layer)
        if reason:
            excluded_docs[reason] += 1
            excluded[reason] += len(rows)
            continue
        documents[doc_id] = {
            "doc_id": doc_id, "doc_key": key, "pdf_path": os.path.relpath(directory / doc_id, ROOT),
            "num_pages": count, "doc_type": rows[0]["doc_type"],
        }
        for row in rows:
            pages = _parse_list(row["evidence_pages_raw"])
            valid = bool(pages) and valid_pages(pages) and max(pages) <= count
            # 任一页无法确认，整题仅参与问答评测，避免部分页码带来的偏差。
            row["page_eval_valid"] = valid
            row["evidence_pages"] = sorted(set(pages)) if valid else []
            if not valid:
                invalid_pages += 1
        candidates[doc_id] = rows

    stats = {
        "total_questions": total, "excluded": dict(excluded),
        "unsupported_sources": dict(unsupported_sources),
        "excluded_documents": dict(excluded_docs),
        "eligible_documents": len(documents), "eligible_questions": total - sum(excluded.values()),
        "invalid_page_questions": invalid_pages,
        "doc_key_check": {"checked": len(keys), "collisions": 0},
    }
    return documents, candidates, stats


def _sample(candidates, seed, limits):
    rng = random.Random(seed)
    ids = sorted(candidates)
    rng.shuffle(ids)
    sizes = {split: min(opts["max_docs"], opts["max_questions"])
             for split, opts in limits.items()}
    if sizes["midterm"] and len(ids) >= 2:
        sizes["dev"] = min(sizes["dev"], len(ids) - 1)
    splits = {}
    for split, size in sizes.items():
        selected, ids = ids[:size], ids[size:]
        groups = [candidates[doc_id].copy() for doc_id in selected]
        for rows in groups:
            rng.shuffle(rows)
        # 每轮每份文档最多取一题，避免题数上限使部分已选文档没有题目。
        ordered = (row for batch in zip_longest(*groups) for row in batch if row is not None)
        splits[split] = [dict(row, split=split)
                         for row in islice(ordered, limits[split]["max_questions"])]
    return splits


def _split_stats(rows, documents):
    ids = sorted({row["doc_id"] for row in rows})
    tables = sum(any(s.strip().casefold() == "table" for s in row["evidence_sources"])
                 for row in rows)
    return {
        "documents": len(ids), "questions": len(rows),
        "doc_types": dict(Counter(documents[doc_id]["doc_type"] for doc_id in ids)),
        "source_types": {"text_only": len(rows) - tables, "with_table": tables},
        "page_types": {
            "single_page": sum(len(row["evidence_pages"]) == 1 for row in rows),
            "multi_page": sum(len(row["evidence_pages"]) > 1 for row in rows),
            "invalid": sum(not row["page_eval_valid"] for row in rows),
        },
    }


def _write_outputs(directory, documents, splits, manifest):
    # 所有文件写完后再逐个替换，最后发布 manifest。
    with ExitStack() as stack:
        summary = stack.enter_context(atomic_path(directory / "manifest.json"))
        for name, rows in {"documents": documents, **splits}.items():
            staged = stack.enter_context(atomic_path(directory / f"{name}.jsonl"))
            with staged.open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


def prepare_dataset(config):
    """生成文档清单、两组问答和统计报告，返回与 manifest.json 一致的字典。"""
    seed, paths, limits, require_text = _settings(config)
    raw = ROOT / paths["raw_dir"]
    data = (raw / "samples.json").read_bytes()
    documents, candidates, stats = _candidates(data, raw / "documents", require_text_layer=require_text)
    splits = _sample(candidates, seed, limits)
    selected = sorted({row["doc_id"] for rows in splits.values() for row in rows})
    manifest = {
        "seed": seed, "config": {"paths": paths, "dataset": {**limits, "require_text_layer": require_text}},
        "samples_sha256": hashlib.sha256(data).hexdigest(),
        "sampling_rule": "按 doc_id 排序后用 seed 打乱，先 dev 后 midterm，文档不复用。"
                         "至少两份文档时为启用的 midterm 预留一份。文档内随机打乱后轮流取题。",
        **stats,
        "unsampled_questions": stats["eligible_questions"] - sum(map(len, splits.values())),
        "splits": {name: _split_stats(rows, documents) for name, rows in splits.items()},
    }
    _write_outputs(ROOT / paths["processed_dir"], [documents[doc_id] for doc_id in selected],
                   splits, manifest)
    return manifest


def load_dataset(split, processed_dir="data/processed"):
    """只读加载已生成的问答，不访问原始 PDF 或重新抽样。"""
    if split not in DEFAULT_LIMITS:
        raise ValueError(f"未知数据集划分 {split}")
    return list(read_jsonl(ROOT / processed_dir / f"{split}.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/midterm.yaml")
    parser.add_argument("--raw-dir")
    parser.add_argument("--processed-dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-require-text-layer", action="store_true",
                        help="允许保留无文字层的扫描/纯图片 PDF")
    for split in DEFAULT_LIMITS:
        parser.add_argument(f"--{split}-docs", type=int, help=f"{split} 文档数上限")
        parser.add_argument(f"--{split}-questions", type=int, help=f"{split} 题数上限")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.seed is not None:
            config["seed"] = args.seed
        if args.no_require_text_layer:
            config.setdefault("dataset", {})["require_text_layer"] = False
        for name in ("raw_dir", "processed_dir"):
            if getattr(args, name) is not None:
                config["paths"][name] = getattr(args, name)
        for split in DEFAULT_LIMITS:
            for name in ("docs", "questions"):
                value = getattr(args, f"{split}_{name}")
                if value is not None:
                    config.setdefault("dataset", {}).setdefault(split, {})[f"max_{name}"] = value
        print(json.dumps(prepare_dataset(config), ensure_ascii=False, indent=2))
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
