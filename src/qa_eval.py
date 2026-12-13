<<<<<<< Updated upstream
"""MMLongBench-Doc 单题评分、页面覆盖和分组汇总。"""

import ast
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .artifacts import EXPERIMENTS, atomic_path, read_jsonl


SCORER_COMMIT = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
GROUPS = ("overall", "text_only", "with_table", "single_page", "multi_page")
PAGE_METRICS = ("page_recall", "page_hit", "full_coverage")


def score_pages(gold_pages, retrieved_pages) -> dict:
    """每页只计一次。无参考页时三项均不可测。"""
    gold = set(gold_pages)
    if not gold:
        return dict.fromkeys(PAGE_METRICS)
    covered = gold.intersection(retrieved_pages)
    return {"page_recall": len(covered) / len(gold), "page_hit": int(bool(covered)),
            "full_coverage": int(covered == gold)}


def _clean(value):
    text = re.sub(r"\s*\([^)]*\)", "", str(value).lower().strip()).strip()
    text = re.sub(r"""^['"]|['"]$""", "", text).strip()
    return text.lstrip("$").strip().rstrip("%").strip()


def _exact(text):
    """官方对网址、文件、页码、数字、日期、时间及邮箱要求精确匹配。"""
    return (text.startswith("page") or text.endswith((".py", "ipynb"))
            or any(part in text for part in ("https://", "a.m.", "p.m."))
            or re.fullmatch(r"\d+(?:[-\s]\d+)?|\d{4}[-\s]\d{2}[-\s]\d{2}", text)
            or re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", text))


def _anls(left, right):
    """按较长字符串归一化 Levenshtein 距离，只有相似度严格大于 0.5 才得分。"""
    if left == right:
        return 1.0
    if len(left) < len(right):
        left, right = right, left
    costs = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        diagonal, costs[0] = costs[0], i
        for j, b in enumerate(right, 1):
            diagonal, costs[j] = costs[j], min(
                diagonal + (a != b), costs[j - 1] + 1, costs[j] + 1)
    similarity = 1 - costs[-1] / max(len(left.upper()), len(right.upper()))
    return similarity if similarity > 0.5 else 0.0


def _float_match(answer, prediction):
    def precision(number):
        _, dot, decimals = str(number).partition(".")
        return len(decimals) if dot else 3

    gold, guess = float(_clean(answer)), float(_clean(prediction))
    if not math.isfinite(gold) or not math.isfinite(guess):
        return False
    for value in (gold / 100, gold, gold * 100):
        places = max(2, min(precision(value), precision(guess)))
        if math.isclose(value, guess, rel_tol=0.01) or round(value, places) == round(guess, places):
            return True
    return False


def _items(value):
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = ast.literal_eval(value.strip())
        if not isinstance(value, list):
            raise ValueError("列表格式错误")
    if not isinstance(value, list):
        value = [value]
    return sorted(_clean(item) for item in value)


def score_answer(answer, prediction, answer_format) -> float:
    """适配 MMLongBench-Doc 的 eval_score，直接评分短答案，省略独立模型抽取。

    来源 https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/eval/eval_score.py
    Integer/String 映射到 Int/Str，Not answerable 按官方 None 类字符串处理。
    列表只解析 JSON 和 Python 字面量，解析失败或空列表记零，保留 ANLS 部分分。
    """
    if prediction is None:
        return 0.0
    kind = str(answer_format).strip().lower()
    try:
        if kind in ("int", "integer"):
            return float(int(answer) == int(float(prediction)))
        if kind == "float":
            return float(_float_match(answer, prediction))
        if kind == "list":
            gold, guess = _items(answer), _items(prediction)
            if not gold or len(gold) != len(guess):
                return 0.0
            try:
                float(gold[0])
                exact = True
            except ValueError:
                exact = _exact(gold[0])
            if exact:
                return float("-".join(gold) == "-".join(guess))
            return min(_anls(a, b) for a, b in zip(gold, guess))
    except (ValueError, TypeError, OverflowError, SyntaxError, RecursionError):
        return 0.0
    gold, guess = _clean(answer), _clean(prediction)
    return float(gold == guess) if _exact(gold) else _anls(gold, guess)


def score_prediction(sample, result):
    """在线问答结束后才访问标注。只把分组和得分写入预测。"""
    pages = sample["evidence_pages"] if sample.get("page_eval_valid") is True else []
    table = any(s.strip().lower() == "table" for s in sample.get("evidence_sources", []))
    page_group = None
    if pages:
        page_group = "single_page" if len(set(pages)) == 1 else "multi_page"
    score = 0.0
    if result["status"] in ("ok", "no_evidence"):
        score = score_answer(sample["answer"], result["prediction"], sample.get("answer_format"))
    return {
        "qa_score": score, "page_eval_valid": bool(pages), "page_group": page_group,
        "source_group": "with_table" if table else "text_only",
        **score_pages(pages, result["retrieved_pages"]),
        "context_page_recall": score_pages(pages, result["used_pages"])["page_recall"],
    }


def _mean(values, scale=1):
    available = [v for v in values if v is not None]
    return fmean(available) * scale if available else None


def chunk_stats(chunks):
    """对本 split 的索引片段一次性统计，避免按文档题数重复加权。"""
    counts = [chunk.get("token_count") for chunk in chunks]
    lengths = [n for n in counts if n is not None]
    return {
        "chunk_count": len(counts), "avg_chunk_tokens_bge": _mean(lengths),
        "chunk_p50_bge": float(np.percentile(lengths, 50)) if lengths else None,
        "chunk_p95_bge": float(np.percentile(lengths, 95)) if lengths else None,
    }


def _metrics(rows):
    valid = [r for r in rows if r["page_eval_valid"]]
    success = [r for r in rows if r["status"] == "ok"]
    metrics = {
        "count": len(rows), "page_eval_count": len(valid), "success_count": len(success),
        "qa_score_pct": _mean((r["qa_score"] for r in rows), 100),
        "strict_accuracy_pct": _mean((r["qa_score"] == 1.0 for r in rows), 100),
        "failure_count": len(rows) - len(success),
        "no_evidence_count": sum(r["status"] == "no_evidence" for r in rows),
        "failure_rate_pct": _mean((r["status"] != "ok" for r in rows), 100),
        "retry_rate_pct": _mean((r["retry_count"] > 0 for r in rows), 100),
        "avg_retrieved_pages": _mean(len(r["retrieved_pages"]) for r in rows),
        "avg_used_chunks": _mean(len(r["used_chunk_ids"]) for r in rows),
        "avg_context_tokens_bge": _mean(r["context_tokens_bge"] for r in rows),
        "avg_prompt_tokens": _mean(r["prompt_tokens"] for r in success),
        "avg_completion_tokens": _mean(r["completion_tokens"] for r in success),
    }
    for key in (*PAGE_METRICS, "context_page_recall"):
        metrics[f"{key}_pct"] = _mean((r[key] for r in valid), 100)
    for stage in ("retrieval", "generation", "total"):
        times = [r[f"{stage}_ms"] for r in success if r[f"{stage}_ms"] is not None]
        for p in (50, 95):
            metrics[f"{stage}_p{p}_ms"] = float(np.percentile(times, p)) if times else None
    return metrics


def prediction_key(row):
    return row["experiment"], row["qid"], row["config_hash"]


def summarize_predictions(predictions, configurations=None):
    """同一实验、题号、配置只取最后一条，不混合不同配置的样本。"""
    unique = {prediction_key(row): row for row in predictions}
    buckets = defaultdict(list)
    for row in unique.values():
        buckets[row["experiment"], row["config_hash"]].append(row)
    summary = []
    for (experiment, digest), records in sorted(buckets.items()):
        profile = (configurations or {}).get(digest, {})
        stats = profile.get("chunk_stats", {}).get(experiment, {})
        for group in GROUPS:
            rows = [r for r in records if group in ("overall", r["source_group"], r["page_group"])]
            summary.append({
                "experiment": experiment, "config_hash": digest, "group": group,
                "top_k": records[0]["top_k"], **_metrics(rows),
                **{key: stats.get(key) if group == "overall" else None
                   for key in ("chunk_count", "avg_chunk_tokens_bge", "chunk_p50_bge", "chunk_p95_bge")},
            })
    return summary


def render_markdown(summary):
    def show(value):
        if value is None:
            return "—"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = ["# 中期问答实验", "", "各比例均为百分数。页面指标仅计有效标注，延迟仅计成功题。"
             "失败数含无证据题，重试率按至少重试一次的题数计算。缺测值以 — 表示。"]
    for digest in sorted({row["config_hash"] for row in summary}):
        rows = [row for row in summary if row["config_hash"] == digest]
        k = rows[0]["top_k"]
        lines.extend(["", f"## 配置 `{digest[:12]}`"])
        for title, columns in (
            ("质量", {
                "count": "题数", "page_eval_count": "有效页码题数",
                "page_recall_pct": f"Page Recall@{k}", "page_hit_pct": f"Page Hit@{k}",
                "full_coverage_pct": "Full Coverage", "context_page_recall_pct": "Context Page Recall",
                "qa_score_pct": "QA Score", "strict_accuracy_pct": "Strict Accuracy",
            }),
            ("在线延迟（毫秒）", {
                "success_count": "成功题数", "retrieval_p50_ms": "检索 P50", "retrieval_p95_ms": "检索 P95",
                "generation_p50_ms": "生成 P50", "generation_p95_ms": "生成 P95",
                "total_p50_ms": "总计 P50", "total_p95_ms": "总计 P95",
            }),
            ("开销与失败", {
                "avg_prompt_tokens": "平均输入 Tokens", "avg_completion_tokens": "平均输出 Tokens",
                "avg_context_tokens_bge": "平均证据 Tokens (BGE)", "avg_used_chunks": "平均使用块数",
                "avg_retrieved_pages": "平均检索页数", "failure_count": "失败数",
                "no_evidence_count": "无证据数", "failure_rate_pct": "失败率", "retry_rate_pct": "重试率",
            }),
            ("索引片段长度（BGE Tokens）", {
                "chunk_count": "片段数", "avg_chunk_tokens_bge": "均值",
                "chunk_p50_bge": "P50", "chunk_p95_bge": "P95",
            }),
        ):
            selected = rows if "chunk_count" not in columns else [
                row for row in rows if row.get("chunk_count") is not None]
            if not selected:
                continue
            lines.extend(["", f"### {title}", "", "| 实验 | 分组 | " + " | ".join(columns.values()) + " |",
                          "|---|---|" + "---:|" * len(columns)])
            for row in selected:
                values = " | ".join(show(row[key]) for key in columns)
                lines.append(f"| {row['experiment']} | {row['group']} | {values} |")
    return "\n".join(lines) + "\n"


def summarize_run(run_dir):
    """从预测及随运行保存的切分统计重建摘要，无需检索、访问 API 或读取原始标注。"""
    directory = Path(run_dir)
    paths = [directory / exp / "predictions.jsonl" for exp in EXPERIMENTS]
    meta = directory / "run.json"
    profiles = json.loads(meta.read_text("utf-8"))["configurations"] if meta.is_file() else {}
    predictions = (row for path in paths if path.is_file() for row in read_jsonl(path))
    summary = summarize_predictions(predictions, profiles)
    if not summary:
        raise ValueError(f"{directory} 没有可汇总的预测")
    with (atomic_path(directory / "summary.csv") as staged,
          staged.open("w", encoding="utf-8", newline="") as file):
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with atomic_path(directory / "summary.md") as staged:
        staged.write_text(render_markdown(summary), encoding="utf-8")
    return summary
=======
import ast
import json
import re

from ._official import eval_score


def clean(text):
    text = text.strip()
    match = re.fullmatch(r'```(?:json|text)?\s*(.*?)\s*```', text, re.I | re.S)
    return match[1] if match else text


def score_answer(answer, prediction, answer_format):
    kind = {"Integer": "Int", "String": "Str"}.get(answer_format, answer_format)
    if kind == "List":
        if isinstance(answer, str) and answer.strip().startswith("["):
            answer = ast.literal_eval(answer.strip())
        if isinstance(prediction, str) and prediction.startswith("["):
            try:
                prediction = json.loads(prediction)
            except ValueError:
                return 0.0
        if prediction == []:
            return 0.0
    elif kind not in ("Int", "Float", "Str", "None"):
        raise ValueError(f"Unknown format {kind}")
    return eval_score(answer, prediction, kind)
>>>>>>> Stashed changes
