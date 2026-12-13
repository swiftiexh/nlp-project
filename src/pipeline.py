<<<<<<< Updated upstream
"""中期实验统一入口。离线准备索引，在线逐题检索、生成、评分和持久化。"""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
=======
"""Shared midterm CLI. Run from repository root."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import distributions
>>>>>>> Stashed changes
from pathlib import Path

import yaml

<<<<<<< Updated upstream
from . import chunking, dataset, generation, indexing, qa_eval
from .artifacts import EXPERIMENTS, atomic_path, document_key, read_jsonl
from .dataset import ROOT


def _path(config, name):
    default = {"artifacts": "artifacts", "processed": "data/processed", "results": "results"}
    return ROOT / config.get("paths", {}).get(name + "_dir", default[name])


def _write_json(path, record):
    with atomic_path(path) as staged:
        staged.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8")


def _write_jsonl(path, records):
    with atomic_path(path) as staged, staged.open("w", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _digest(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _versions():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    versions = {"code_commit": commit, "python": platform.python_version()}
    for name in ("numpy", "docling", "docling-core", "transformers", "torch", "openai", "pypdfium2", "pyyaml"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _settings(config, split, samples):
    """固定有效配置及数据、提示词、评分器和软件版本。排除密钥、输出位置及运行时间。"""
    manifest = _path(config, "processed") / "manifest.json"
    index_report = _path(config, "artifacts") / "reports" / split / "index.json"
    data = json.loads(manifest.read_text("utf-8")) if manifest.exists() else {}
    index = json.loads(index_report.read_text("utf-8")) if index_report.exists() else {}
    return {
        "split": split, "samples_sha256": _digest(samples),
        "source_sha256": data.get("samples_sha256"),
        "dataset_commit": config.get("dataset", {}).get("commit") or data.get("dataset_commit"),
        "embedding_revision": index.get("embedding_revision"),
        "seed": config.get("seed", 42),
        **{key: config.get(key, {}) for key in ("dataset", "embedding", "parser", "chunking", "retrieval")},
        "llm": generation.llm_settings(config),
        "prompt_sha256": _digest([generation.SYSTEM_PROMPT, generation.USER_PROMPT]),
        "scorer_commit": qa_eval.SCORER_COMMIT, "versions": _versions(),
    }


def _safe_name(name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"无效的文件名 {name!r}")
    return name


def _samples(config, split):
    samples = dataset.load_dataset(split, _path(config, "processed"))
    if not samples:
        raise ValueError(f"{split} 问答集为空")
    if len({_safe_name(s["qid"]) for s in samples}) != len(samples):
        raise ValueError(f"{split} 含重复的 qid")
    return samples


def _documents(config, samples):
    ids = {sample["doc_id"] for sample in samples}
    documents = [row for row in read_jsonl(_path(config, "processed") / "documents.jsonl")
                 if row["doc_id"] in ids]
    missing = ids - {row["doc_id"] for row in documents}
    if missing or len(documents) != len(ids):
        raise ValueError(f"documents.jsonl 文档重复或缺失 {sorted(missing)}")
    return documents


def _parse_failure(config, doc_id):
    return _path(config, "artifacts") / "parsed" / f"{document_key(doc_id)}.error.json"


def _offline(command, config, split, experiments, samples, embedder, token_counter, force):
    artifacts = _path(config, "artifacts")
    parsed_dir, chunks_dir = artifacts / "parsed", artifacts / "chunks"
    documents = _documents(config, samples)
    start = time.perf_counter()
    report = {"stage": command, "split": split, "documents": len(documents), "failed": []}
    if command == "index":
        ids = {d["doc_id"] for d in documents if not _parse_failure(config, d["doc_id"]).exists()}
        options = config.get("embedding", {})
        if not ids:
            raise ValueError(f"{split} 没有成功解析的文档")
        for experiment in experiments:
            index = indexing.build_index(
                experiment, chunks_dir, artifacts / "indexes" / split, doc_ids=ids,
                model=options.get("model", chunking.DEFAULT_MODEL), embedder=embedder,
                batch_size=options.get("batch_size", 32),
                token_counter=token_counter or generation.bge_counter(config),
                max_tokens=config.get("chunking", {}).get("max_tokens", 320))
            report[experiment] = len(index.chunks)
        if embedder is None:
            _, model = indexing._load_model(index.model)
            report["embedding_revision"] = getattr(model.config, "_commit_hash", None)
    else:
        from . import parsing

        for doc in documents:
            doc_id = doc["doc_id"]
            key = document_key(doc_id)
            failure = _parse_failure(config, doc_id)
            if command == "parse":
                if not force and not failure.exists() and all(
                    (parsed_dir / f"{key}.{suffix}").is_file()
                    for suffix in ("docling.json", "blocks.jsonl")
                ):
                    continue
                try:
                    parsed = parsing.parse_pdf(ROOT / doc["pdf_path"], doc_id, config)
                    parsing.save_parsed(parsed, parsed_dir)
                except (OSError, ValueError, RuntimeError) as error:
                    _write_json(failure, {"doc_id": doc_id, "error": str(error)})
                    report["failed"].append(doc_id)
                    continue
                failure.unlink(missing_ok=True)
            elif failure.exists():
                report["failed"].append(doc_id)
            else:
                parsed = parsing.load_parsed(doc_id, parsed_dir)
                for experiment in experiments:
                    chunks = chunking.build_chunks(parsed, experiment, config)
                    if not chunks:
                        raise ValueError(f"{experiment} 未从 {doc_id} 切出片段")
                    _write_jsonl(chunks_dir / experiment / f"{key}.jsonl", chunks)
                    report[experiment] = report.get(experiment, 0) + len(chunks)
    report["elapsed_ms"] = (time.perf_counter() - start) * 1000
    _write_json(artifacts / "reports" / split / f"{command}.json", report)
    return report


def _load_index(config, split, experiment, embedder):
    base = _path(config, "artifacts") / "indexes"
    # 优先使用分组隔离的索引，也可读取 src.indexing 已构建的全库索引。
    directory = base / split if (base / split / experiment / "index.npz").exists() else base
    index = indexing.load_index(experiment, directory, embedder=embedder)
    if index.embedder is None:
        if index.model != config.get("embedding", {}).get("model", chunking.DEFAULT_MODEL):
            raise ValueError("索引模型与配置不一致，请重新建索引")
        indexing._load_model(index.model)  # 排除首次权重加载的耗时
    return index


def _online(question, doc_id, index, config, top_k, token_counter, client):
    """此处及下游检索与生成函数不接收问答样本或标注。"""
    start = time.perf_counter()
    options = {}
    if "query_prefix" in config.get("embedding", {}) and getattr(index, "embedder", None) is None:
        options["query_prefix"] = config["embedding"]["query_prefix"]
    try:
        hits = index.search(question, top_k=top_k, doc_id=doc_id, **options)
    except Exception as error:
        return [], {"status": "retrieval_error", "error": str(error),
                    "retrieval_ms": (time.perf_counter() - start) * 1000}
    retrieval_ms = (time.perf_counter() - start) * 1000
    context = generation.build_context(hits, config, token_counter=token_counter)
    answer = generation.generate_answer(question, context, config, client=client)
    return hits, {**context, **answer, "retrieval_ms": retrieval_ms,
                  "total_ms": (time.perf_counter() - start) * 1000}


def run_question(sample, experiment, config, *, index=None, token_counter=None, client=None,
                 embedder=None, config_hash=None) -> dict:
    """返回逐题预测、原始检索、实际消息和使用的证据。离线加载与评分不计入在线耗时。"""
    split = sample.get("split", "dev")
    doc_id = sample["doc_id"]
    top_k = config.get("retrieval", {}).get("top_k", 5)
    identity = {"experiment": experiment, "qid": sample["qid"], "doc_id": doc_id,
                "config_hash": config_hash or _digest(_settings(config, split, [sample]))}
    failure = _parse_failure(config, doc_id)
    hits = []
    if failure.exists():
        online = {"status": "parse_error", "error": json.loads(failure.read_text("utf-8"))["error"]}
    else:
        if index is None:
            index = _load_index(config, split, experiment, embedder)
        hits, online = _online(sample["question"], doc_id, index, config, top_k, token_counter, client)

    if online["status"] in ("parse_error", "retrieval_error"):
        online = {
            "prediction": None, "raw_answer": None, "model": None, "messages": [],
            "used_chunks": [], "used_chunk_ids": [], "used_pages": [], "context_text": "",
            "context_tokens_bge": None, "prompt_tokens": None, "completion_tokens": None,
            "retrieval_ms": None, "context_ms": None, "generation_ms": None, "total_ms": None,
            "retry_count": 0, "retry_wait_ms": 0, **online,
        }
        status = "error"
    else:
        status = "ok" if hits else "empty"
    retrieval = {
        **identity, "status": status, "retrieval_ms": online["retrieval_ms"],
        "error": online["error"] if status == "error" else None,
        "hits": [{"rank": h["rank"], "score": h["score"],
                  "chunk": {k: v for k, v in h.items() if k not in ("rank", "score")}} for h in hits],
    }
    result = {
        **identity, "split": split, "top_k": top_k, **online, "retrieval": retrieval,
        "retrieved_chunk_ids": [h["chunk_id"] for h in hits],
        "retrieved_pages": sorted({p for h in hits for p in h["pages"]}),
    }
    result.update(qa_eval.score_prediction(sample, result))
    return result


def _resume_keys(directory):
    """预测最后落盘，作为完成标记。续跑时清除中断遗留的孤立检索及重复记录。"""
    completed = set()
    for name in ("predictions", "retrieval"):
        path = directory / f"{name}.jsonl"
        if not path.exists():
            continue
        unique = {}
        rewrite = False
        with path.open("rb") as file:
            for number, line in enumerate(file, 1):
                # 只修复未以换行结束的末尾写入。中间坏行必须显式报错。
                complete = line.endswith(b"\n")
                rewrite |= not complete
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as error:
                    if complete:
                        raise ValueError(f"{path} 第 {number} 行不是有效的 JSON") from error
                    break
                key = qa_eval.prediction_key(row)
                if name == "retrieval" and key not in completed:
                    rewrite = True
                    continue
                rewrite |= key in unique
                unique[key] = row
        if name == "predictions":
            completed.update(unique)
        if rewrite:
            _write_jsonl(path, unique.values())
    return completed


def _save_question(directory, result):
    trace_path = directory / "traces" / f"{_safe_name(result['qid'])}.json"
    if trace_path.exists():
        old = json.loads(trace_path.read_text(encoding="utf-8"))
        if old["config_hash"] != result["config_hash"]:
            # 同名运行切换配置时保留旧消息，固定路径指向最近一次调用。
            _write_json(trace_path.parent / _safe_name(old["config_hash"]) / trace_path.name, old)
    trace = {key: result[key] for key in ("experiment", "qid", "config_hash", "messages")}
    _write_json(trace_path, trace)
    prediction = {key: value for key, value in result.items()
                  if key not in ("retrieval", "messages", "context_text", "used_chunks")}
    for name, record in (("retrieval", result["retrieval"]), ("predictions", prediction)):
        with (directory / f"{name}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_directory(config, split, run_id, *, latest=False):
    root = _path(config, "results")
    if run_id:
        directory = root / _safe_name(run_id)
        info = directory / "run.json"
        if info.exists() and split and json.loads(info.read_text("utf-8"))["split"] != split:
            raise ValueError(f"{run_id} 与指定的 split 不一致")
        return directory
    if latest:
        for path in sorted(root.glob("*/run.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            if not split or json.loads(path.read_text("utf-8"))["split"] == split:
                return path.parent
        raise ValueError("未找到已有运行，请指定 --run-id")
    return root / (split + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))


def run_experiments(config, split, experiments, *, run_id=None, resume=False, embedder=None,
                    token_counter=None, client=None):
    """按冻结问答集中的题目次序轮换实验。续跑时先轮换再跳过已完成的键。"""
    samples = _samples(config, split)
    directory = _run_directory(config, split, run_id, latest=resume)
    settings = _settings(config, split, samples)
    digest = _digest(settings)
    meta_path = directory / "run.json"
    meta = (json.loads(meta_path.read_text("utf-8")) if meta_path.exists()
            else {"split": split, "configurations": {}})
    completed = set()
    for experiment in experiments:
        folder = directory / experiment
        if resume:
            completed.update(_resume_keys(folder))
        elif (folder / "predictions.jsonl").exists():
            raise ValueError(f"{folder} 已有预测，请使用 --resume 或更换 --run-id")
    profile = meta["configurations"].setdefault(digest, {
        "started_at": datetime.now(timezone.utc).isoformat(), "settings": settings,
    })
    _write_json(meta_path, meta)
    indexes = {}
    doc_ids = {sample["doc_id"] for sample in samples}
    for i, sample in enumerate(samples):
        offset = i % len(experiments)
        for experiment in experiments[offset:] + experiments[:offset]:
            if (experiment, sample["qid"], digest) in completed:
                continue
            if not _parse_failure(config, sample["doc_id"]).exists():
                if experiment not in indexes:
                    index = _load_index(config, split, experiment, embedder)
                    indexes[experiment] = index
                    profile.setdefault("chunk_stats", {})[experiment] = qa_eval.chunk_stats(
                        chunk for chunk in index.chunks if chunk["doc_id"] in doc_ids)
                    _write_json(meta_path, meta)
                if token_counter is None:
                    token_counter = generation.bge_counter(config)
            result = run_question(
                {**sample, "split": split}, experiment, config, config_hash=digest,
                index=indexes.get(experiment), token_counter=token_counter, client=client)
            _save_question(directory / experiment, result)
    qa_eval.summarize_run(directory)
    return directory


def audit_run(directory, samples):
    """按冻结样本重算三组评分，禁止缺题、重复或混用配置。"""
    meta = json.loads((directory / "run.json").read_text("utf-8"))
    gold = {s["qid"]: s for s in samples}
    fingerprint = _digest(samples)
    digest = None
    records = {}
    for exp in EXPERIMENTS:
        for row in read_jsonl(directory / exp / "predictions.jsonl"):
            qid = row["qid"]
            sample = gold.get(qid)
            if (not sample or row["experiment"] != exp or row["split"] != meta["split"]
                    or row["doc_id"] != sample["doc_id"] or (exp, qid) in records):
                raise ValueError(f"{exp} {qid} 重复或样本不匹配")
            if digest is None:
                digest = row["config_hash"]
                settings = meta["configurations"].get(digest, {}).get("settings", {})
                if settings.get("samples_sha256") != fingerprint:
                    raise ValueError("冻结样本与运行记录不一致")
            if row["config_hash"] != digest:
                raise ValueError(f"{exp} {qid} 配置不一致")
            expected = qa_eval.score_prediction(sample, row)
            for field, value in expected.items():
                if row[field] != value:
                    raise ValueError(f"{exp} {qid} {field} 复算结果不一致")
            records[exp, qid] = row
        missing = [q for q in gold if (exp, q) not in records]
        if missing:
            raise ValueError(f"{exp} 缺少预测 {missing}")

    lines = ["# 三组问答逐题复核", "", "来源页表示实际送入模型的片段页码。"]
    for qid, sample in gold.items():
        pages = sample["evidence_pages"] if sample["page_eval_valid"] else "不参与页码评分"
        lines.extend(["", f"## {qid} · {sample['doc_id']}", "", sample["question"].strip(),
                      "", f"参考答案 {sample['answer']}，参考页 {pages}", ""])
        for exp in EXPERIMENTS:
            r = records[exp, qid]
            lines.append(f"- {exp} · {r['status']} · {r['prediction']} · 得分 {r['qa_score']:.4f}"
                         f" · 来源页 {r['used_pages']} · 片段 {', '.join(r['used_chunk_ids'])}")
    path = directory / "qa_cases.md"
    with atomic_path(path) as staged:
        staged.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"checked": len(records), "cases": path}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("prepare", "准备数据集"), ("parse", "解析并缓存 PDF"), ("chunk", "按实验切分"),
        ("index", "按 split 建索引"), ("ask", "单题检索并输出答案及证据"),
        ("run", "轮换实验并逐题保存结果"), ("summarize", "从已有预测重新汇总"),
        ("audit", "对照冻结数据复核三组预测并输出逐题对照"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, default=ROOT / "configs/midterm.yaml")
        if name != "prepare":
            command.add_argument("--split", choices=("dev", "midterm"),
                                 default=None if name in ("summarize", "audit") else "dev")
        if name in ("chunk", "index", "run"):
            command.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="all")
        if name == "parse":
            command.add_argument("--force", action="store_true", help="忽略已有解析缓存")
        if name == "ask":
            command.add_argument("--experiment", choices=EXPERIMENTS, required=True)
            command.add_argument("--qid", required=True)
        if name in ("run", "summarize", "audit"):
            command.add_argument("--run-id")
        if name == "run":
            command.add_argument("--resume", action="store_true")
    return parser


def _dispatch(args, embedder, token_counter, client):
    if args.command == "prepare":
        return dataset.prepare_dataset(dataset.load_config(args.config))
    # 冻结数据集后的阶段不依赖原始 PDF 目录及抽样参数。
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("paths", {}), dict):
        raise ValueError("配置及 paths 应为字典")
    if args.command == "audit":
        directory = _run_directory(config, args.split, args.run_id, latest=True)
        split = json.loads((directory / "run.json").read_text("utf-8"))["split"]
        return audit_run(directory, _samples(config, split))
    if args.command == "summarize":
        directory = _run_directory(config, args.split, args.run_id, latest=True)
        qa_eval.summarize_run(directory)
        return _summary_paths(directory)

    choice = getattr(args, "experiment", "all")
    experiments = list(config.get("experiments", EXPERIMENTS)) if choice == "all" else [choice]
    if not experiments or len(set(experiments)) != len(experiments) or set(experiments) - set(EXPERIMENTS):
        raise ValueError("experiments 需由不重复的 E1、E2、E3 组成")
    if args.command == "run":
        directory = run_experiments(config, args.split, experiments, run_id=args.run_id,
                                    resume=args.resume, embedder=embedder,
                                    token_counter=token_counter, client=client)
        return _summary_paths(directory)
    samples = _samples(config, args.split)
    if args.command == "ask":
        sample = next((s for s in samples if s["qid"] == args.qid), None)
        if sample is None:
            raise ValueError(f"{args.split} 中没有 qid {args.qid}")
        digest = _digest(_settings(config, args.split, samples))
        return run_question({**sample, "split": args.split}, choice, config, embedder=embedder,
                            config_hash=digest, token_counter=token_counter, client=client)
    return _offline(args.command, config, args.split, experiments, samples, embedder,
                    token_counter, getattr(args, "force", False))


def _summary_paths(directory):
    return {"run_id": directory.name, "summary_csv": directory / "summary.csv",
            "summary_md": directory / "summary.md"}


def main(argv=None, *, embedder=None, token_counter=None, client=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _dispatch(args, embedder, token_counter, client)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")
=======
from . import generation as gen
from .qa_eval import score_answer


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def append(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(item, ensure_ascii=False), file=f)


def run_question(sample, experiment, config):
    qid, doc, question = (sample[k] for k in ("qid", "doc_id", "question"))
    identity = dict(qid=qid, doc_id=doc, experiment=experiment)
    start = time.perf_counter()
    try:
        if "_replay" in config:
            ret = dict(config["_replay"][experiment, qid], retrieval_ms=None)
            if ret["doc_id"] != doc:
                raise ValueError("Replay document mismatch")
        else:
            ret = config["_retrieve"](config["_indices"][experiment, doc], question,
                                      top_k=config["retrieval"]["top_k"])
        hits = ret["hits"] if ret["status"] == "ok" else []
        if any(h["chunk"]["doc_id"] != doc or h["chunk"]["experiment"] != experiment for h in hits):
            raise ValueError("Index mismatch")
    except Exception as exc:
        ret = dict(status="error", error=type(exc).__name__, hits=[], retrieval_ms=None)
        hits = []
    before = time.perf_counter()
    context = gen.build_context(hits, config)
    row = gen.generate_answer(question, context, config)
    end = time.perf_counter()
    total = None if "_replay" in config else (end-start)*1000
    if ret["status"] == "error":
        row.update(status="retrieval_error", error=ret["error"], prediction=None)
    row.update(identity, config_hash=config["config_hash"], total_ms=total,
               context_ms=(end-before)*1000 - (row["generation_ms"] or 0),
               retrieval_ms=ret["retrieval_ms"],
               retrieved_chunk_ids=[h["chunk"]["chunk_id"] for h in hits],
               retrieved_pages=sorted({p for h in hits for p in h["chunk"]["pages"]}),
               retrieval=dict(ret, **identity), **context)
    row["qa_score"] = 0.
    if row["status"] == "ok" and "answer" in sample:
        try:
            row["qa_score"] = score_answer(sample["answer"], row["prediction"], sample["answer_format"])
        except Exception as exc:
            row.update(status="parse_error", error="Scoring: " + type(exc).__name__)
    return row


def setup_mock(cfg):
    from types import SimpleNamespace as Obj
    def retrieve(index, question, top_k):
        return dict(status="ok", hits=index[:top_k], retrieval_ms=None, error=None)

    def create(messages, **kwargs):
        answer = messages[1]["content"].split("\n")[2]
        return Obj(model="mock", choices=[Obj(message=Obj(content=answer))])

    cfg.update(_retrieve=retrieve, _tokenizer=Obj(encode=lambda text, **kw: text.split()),
               _client=Obj(chat=Obj(completions=Obj(create=create))))
    for r in read(Path("tests/fixtures/hits.jsonl")):
        cfg["_indices"][r["experiment"], r["doc_id"]] = r["hits"]


def offline(stage, cfg, docs, experiments, root):
    from .parsing import document_key, parse_pdf, save_parsed, load_parsed
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    parsed = artifacts / "parsed"
    parsed.mkdir(parents=True, exist_ok=True)
    if stage == "chunk":
        from .chunking import build_chunks
    if stage == "index":
        from .retrieval import build_index
    for doc, info in docs.items():
        for exp in (["shared"] if stage == "parse" else experiments):
            path = artifacts / "chunks" / exp / (document_key(doc)+".jsonl")
            start = time.perf_counter()
            stats = dict(stage=stage, experiment=exp, doc_id=doc)
            if stage == "parse":
                save_parsed(parse_pdf(Path(info["pdf_path"]), doc, cfg), parsed)
            elif stage == "chunk":
                chunks = build_chunks(load_parsed(doc, parsed), exp, cfg)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(c, ensure_ascii=False)+"\n" for c in chunks), encoding="utf8")
                tmp.replace(path)
                stats.update(chunk_count=len(chunks), tokens=sum(c["token_count"] for c in chunks))
            else:
                cfg["_indices"][exp, doc] = build_index(read(path), cfg)
            stats["ms"] = (time.perf_counter()-start)*1000
            append(root/"offline.jsonl", stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices="prepare parse chunk index ask run summarize".split())
    p.add_argument("--config", default="configs/midterm.yaml")
    p.add_argument("--split", choices=["dev", "midterm"], default="dev")
    p.add_argument("--experiment", choices=["all","E1","E2","E3"], default="all")
    p.add_argument("--qid")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if args.replay and (args.mock or args.stage not in ("ask","run","summarize")):
        p.error("--replay is for real ask/run/summarize only")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))
    if args.mock and (args.split != "dev" or args.stage not in ("ask","run","summarize")):
        p.error("Mock supports dev ask/run/summarize only")
    if args.stage == "prepare":
        from .dataset import prepare_dataset
        return prepare_dataset(cfg)
    paths = cfg["paths"]
    data = Path("tests/fixtures" if args.mock else paths["processed_dir"])
    split = args.split
    source = data/(split+".jsonl")
    if not source.exists():
        p.error(f"Missing B dataset {source}. Use --mock for local checks.")
    samples = read(source)
    if not samples or len({s["qid"] for s in samples}) != len(samples):
        p.error("Empty data or duplicate qid")
    if args.stage == "ask":
        samples = [s for s in samples if s["qid"] == args.qid]
        if not samples:
            p.error("Specify a valid --qid")
    exps = cfg["experiments"] if args.experiment == "all" else [args.experiment]
    base = Path(paths["results_dir"])/("mock" if args.mock else split)
    if args.replay:
        base = base/"replay"
    cfg["_indices"] = {}
    docs = {s["doc_id"] for s in samples}
    if args.stage in ("parse","chunk","index"):
        info = {d["doc_id"]: d for d in read(data/"documents.jsonl")}
        return offline(args.stage, cfg, {d:info[d] for d in sorted(docs)}, exps, base)
    if args.stage == "summarize":
        from .summary import summarize
        return summarize(base, samples, exps)
    if args.mock:
        setup_mock(cfg)
    else:
        if not os.getenv("DASHSCOPE_API_KEY"):
            p.error("Missing DASHSCOPE_API_KEY")
        opts = cfg["llm"]
        opts.update(model=os.getenv("LLM_MODEL", opts["model"]),
                    base_url=os.getenv("LLM_BASE_URL", opts["base_url"]))
        emb = cfg["embedding"]
        cfg.update(_client=gen.client(opts),
                   _tokenizer=gen.tokenizer(emb["model"], emb.get("revision")))
        if args.replay:
            cfg["_replay"] = {(e,r["qid"]):r for e in exps
                              for r in read(args.replay/e/"retrieval.jsonl") if r["experiment"] == e}
        else:
            from .retrieval import retrieve
            cfg["_retrieve"] = retrieve
            offline("index", cfg, dict.fromkeys(sorted(docs)), exps, base)

    files = [source, *Path("src").glob("*.py")]
    if args.mock:
        files.append(data/"hits.jsonl")
    elif args.replay:
        files.extend(args.replay/e/"retrieval.jsonl" for e in cfg["experiments"])
    else:
        from .parsing import document_key
        files.extend(Path(paths["artifacts_dir"])/"chunks"/e/(document_key(d)+".jsonl")
                     for e in cfg["experiments"] for d in docs)
    metadata = dict(config={k:v for k,v in cfg.items() if not k.startswith("_")},
                    manifest=json.loads((data/"manifest.json").read_text(encoding="utf-8-sig"))
                    if (data/"manifest.json").exists() else None,
                    python=sys.version, prompt=gen.SYSTEM, mock=args.mock,
                    commit=subprocess.getoutput("git rev-parse HEAD"),
                    dependencies={d.metadata["Name"]:d.version for d in distributions() if d.metadata["Name"]},
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()})
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    cfg["config_hash"] = key
    root = base/key[:16]
    done = set()
    if args.stage == "run":
        root.mkdir(parents=True, exist_ok=True)
        if (base/"offline.jsonl").exists() and not (root/"offline.jsonl").exists():
            (root/"offline.jsonl").write_bytes((base/"offline.jsonl").read_bytes())
        append(root/"runs.jsonl", dict(metadata, config_hash=key, date=datetime.now(timezone.utc).isoformat()))
        (base/"latest").write_text(key[:16])
        for e in exps:
            file = root/e/"predictions.jsonl"
            if file.exists():
                done.update((e,r["qid"]) for r in read(file) if r["config_hash"] == key)
    for i,s in enumerate(samples):
        offset = i % len(exps)
        for e in exps[offset:]+exps[:offset]:
            if (e,s["qid"]) in done:
                continue
            row = run_question(s,e,cfg)
            if args.stage == "ask":
                print(json.dumps(row, ensure_ascii=False, indent=2))
                continue
            append(root/e/"retrieval.jsonl", row.pop("retrieval"))
            trace = {k:row.pop(k) for k in ("messages","text","used_chunks")}
            append(root/e/"trace.jsonl", dict(trace, experiment=e, qid=s["qid"], config_hash=key))
            append(root/e/"predictions.jsonl", row)
            print(e, s["qid"], row["status"], flush=True)
    if args.stage == "run":
        from .summary import summarize
        summarize(base, samples, exps)
>>>>>>> Stashed changes


if __name__ == "__main__":
    main()
<<<<<<< Updated upstream
=======

>>>>>>> Stashed changes
