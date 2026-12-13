"""按相同的问题、文档和 K 值比较 E1、E2、E3 的检索与可选问答结果。"""

import argparse
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .artifacts import EXPERIMENTS, add_report_options, output_report, read_jsonl, valid_pages
from .indexing import load_index
from .qa import answer_from_hits


def _tokens(text):
    """汉字逐字计分，其他文字按词计分，保留表格数值的正负号、小数和百分号。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[\u3400-\u9fff]|[+-]?\d+(?:\.\d+)?%?|[^\W_\d\u3400-\u9fff]+", text)


def _validate_questions(questions, run_qa):
    if not questions:
        raise ValueError("评测集不能为空")
    seen = set()
    for i, row in enumerate(questions, 1):
        for field in ("qid", "question", "doc_id"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"第 {i} 题的 {field} 应为非空字符串")
        qid = row["qid"]
        if qid in seen:
            raise ValueError(f"重复的 qid {qid}")
        seen.add(qid)
        if not row.get("gold_pages") or not valid_pages(row["gold_pages"]):
            raise ValueError(f"{qid} 的 gold_pages 应为非空的正整数列表")
        category = row.get("category", "general")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{qid} 的 category 应为非空字符串")
        if run_qa and (not isinstance(row.get("gold_answer"), str) or not _tokens(row["gold_answer"])):
            raise ValueError(f"{qid} 需要可计分的 gold_answer")


def retrieval_metrics(hits, gold_pages):
    """按排名遍历已截取的 Top-K 片段，跨页片段的任一来源页命中即算命中。"""
    gold = set(gold_pages)
    if not gold:
        raise ValueError("gold_pages 不能为空")
    covered = set()
    reciprocal_rank = 0.0
    for rank, hit in enumerate(hits, 1):
        matched = gold.intersection(hit["pages"])
        if matched and not covered:
            reciprocal_rank = 1 / rank
        covered.update(matched)
    return {
        "page_hit_at_k": float(bool(covered)),
        "page_recall_at_k": len(covered) / len(gold),
        "mrr": reciprocal_rank,
    }


def answer_metrics(result, gold_answer, gold_pages):
    """只对正文计算 F1 和 EM，引用命中只看回答实际使用的片段。"""
    prediction = _tokens(result["answer_text"]) if result["citations"] else []
    gold = _tokens(gold_answer)
    overlap = sum((Counter(prediction) & Counter(gold)).values())
    cited = {page for citation in result["citations"] for page in citation["pages"]}
    return {
        "token_f1": 2 * overlap / (len(prediction) + len(gold)),
        "exact_match": float(prediction == gold),
        "citation_page_hit": float(bool(cited.intersection(gold_pages))),
    }


def _average(metrics):
    return {"count": len(metrics),
            **{key: fmean(row[key] for row in metrics) for key in metrics[0]}}


def evaluate(questions, indexes, top_k=5, *, run_qa=False, llm=None):
    """逐题限定文档，三组实验采用相同口径，汇总时每题权重相同。"""
    questions = list(questions)
    _validate_questions(questions, run_qa)
    experiments = {}
    for experiment in EXPERIMENTS:
        index = indexes[experiment]
        groups = defaultdict(list)
        details = []
        for row in questions:
            category = row.get("category", "general")
            hits = index.search(row["question"], top_k=top_k, doc_id=row["doc_id"])
            metrics = retrieval_metrics(hits, row["gold_pages"])
            detail = {
                "qid": row["qid"], "category": category, "doc_id": row["doc_id"],
                "gold_pages": row["gold_pages"], "metrics": metrics,
                "hits": [{"chunk_id": h["chunk_id"], "pages": h["pages"], "score": h["score"]}
                         for h in hits],
            }
            if run_qa:
                result = answer_from_hits(row["question"], experiment, hits, llm=llm)
                metrics.update(answer_metrics(result, row["gold_answer"], row["gold_pages"]))
                detail["qa"] = result
            details.append(detail)
            groups[category].append(metrics)
        experiments[experiment] = {
            "overall": _average([detail["metrics"] for detail in details]),
            "by_category": {key: _average(rows) for key, rows in sorted(groups.items())},
            "details": details,
        }
    return {"top_k": top_k, "qa": run_qa, "experiments": experiments}


def render_markdown(report):
    k = report["top_k"]
    labels = {"page_hit_at_k": f"Page Hit@{k}", "page_recall_at_k": f"Page Recall@{k}",
              "mrr": f"MRR@{k}"}
    if report["qa"]:
        labels.update(token_f1="Token F1", exact_match="EM", citation_page_hit="引用页码命中率")
    lines = [
        "# E1 / E2 / E3 评测对比", "",
        "| 类别 | 实验 | 题数 | " + " | ".join(labels.values()) + " |",
        "|---|---|---:|" + "---:|" * len(labels),
    ]
    experiments = report["experiments"]
    for category in [None, *experiments["E1"]["by_category"]]:
        name = (category or "总体").replace("|", "\\|").replace("\n", " ")
        for exp, results in experiments.items():
            scores = results["by_category"][category] if category else results["overall"]
            values = " | ".join(f"{scores[key]:.4f}" for key in labels)
            lines.append(f"| {name} | {exp} | {scores['count']} | {values} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="评测集 JSONL 文件")
    parser.add_argument("--indexes-dir", type=Path, default=Path("artifacts/indexes"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--qa", action="store_true", help="同时调用问答服务并评测答案及引用")
    add_report_options(parser)
    args = parser.parse_args()
    try:
        indexes = {exp: load_index(exp, args.indexes_dir) for exp in EXPERIMENTS}
        report = evaluate(read_jsonl(args.dataset), indexes, args.top_k, run_qa=args.qa)
        output_report(report, render_markdown(report), args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
