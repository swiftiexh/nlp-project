import csv
import hashlib
import math
from statistics import mean

from .pipeline import read


def average(values):
    values = [x for x in values if x is not None]
    return round(mean(values), 4) if values else None


def metrics(rows, gold):
    ok = [r for r in rows if r["status"] == "ok"]
    times = sorted(r["total_ms"] for r in ok if r["total_ms"] is not None)
    def percentile(p):
        return times[math.ceil(p*len(times))-1]/1000 if times else None

    recall, context = [], []
    for r in rows:
        sample = gold[r["qid"]]
        pages = set(sample["evidence_pages"] or [])
        if pages and sample["page_eval_valid"]:
            recall.append(len(pages.intersection(r["retrieved_pages"]))/len(pages))
            context.append(len(pages.intersection(r["used_pages"]))/len(pages))
    result = dict(n=len(rows), page_n=len(recall), success_n=len(ok),
                  page_recall_pct=average(x*100 for x in recall),
                  page_hit_pct=average(100*(x>0) for x in recall),
                  full_coverage_pct=average(100*(x==1) for x in recall),
                  context_recall_pct=average(x*100 for x in context),
                  qa_score_pct=average(100*r["qa_score"] for r in rows),
                  strict_acc_pct=average(100*(r["qa_score"]==1) for r in rows),
                  p50_s=percentile(.5), p95_s=percentile(.95),
                  failures=len(rows)-len(ok),
                  failure_pct=average(100*(r["status"]!="ok") for r in rows),
                  retry_pct=average(100*(r["retry_count"]>0) for r in rows),
                  avg_pages=average(len(r["retrieved_pages"]) for r in rows),
                  avg_used_chunks=average(len(r["used_chunk_ids"]) for r in rows))
    for field in ("retrieval_ms","context_ms","generation_ms","context_tokens_bge",
                  "prompt_tokens","completion_tokens"):
        result["avg_"+field] = average(r[field] for r in ok)
    return result


def write_csv(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(base, samples, experiments):
    root = base/(base/"latest").read_text().strip()
    meta = read(root/"runs.jsonl")[-1]
    gold = {s["qid"]:s for s in samples}
    data = next(k for k in meta["hashes"] if k.endswith(("dev.jsonl","midterm.jsonl")))
    from pathlib import Path
    if hashlib.sha256(Path(data).read_bytes()).hexdigest() != meta["hashes"][data]:
        raise ValueError("Dataset changed since run")
    offline = root/"offline.jsonl"
    stats = {(r["stage"],r["experiment"],r["doc_id"]):r
             for r in (read(offline) if offline.exists() else [])}
    summary, groups, results = [], [], {}
    cases = ["# QA cases" + (" (MOCK ONLY)" if meta["mock"] else "")]
    for exp in experiments:
        records = {r["qid"]:r for r in read(root/exp/"predictions.jsonl")
                   if r["config_hash"] == meta["config_hash"]}
        if records.keys() != gold.keys():
            raise ValueError(f"Incomplete run: {exp}")
        results[exp] = records
        rows = list(records.values())
        row = dict(experiment=exp, **metrics(rows,gold))
        for stage in ("parse","chunk","index"):
            items = [r for (s,e,d),r in stats.items() if s == stage and e in ("shared", exp)
                     and d in {x["doc_id"] for x in samples}]
            row[stage+"_ms"] = sum(r["ms"] for r in items) if items else None
            if stage == "chunk":
                n = sum(r["chunk_count"] for r in items)
                row["chunks"] = n if items else None
                row["mean_chunk_tokens"] = sum(r["tokens"] for r in items)/n if n else None
        summary.append(row)
        subsets = {}
        for q,s in gold.items():
            label = "table" if "table" in str(s["evidence_sources"]).lower() else "text"
            subsets.setdefault(label, []).append(records[q])
            if s["page_eval_valid"] and s["evidence_pages"]:
                label = "single" if len(set(s["evidence_pages"]))==1 else "multi"
                subsets.setdefault(label, []).append(records[q])
        groups.extend(dict(experiment=exp, group=k, **metrics(v,gold)) for k,v in subsets.items())
    for q,s in gold.items():
        cases.append(f"## {q} · {s['question']}\n\nGold: {s['answer']} · pages {s['evidence_pages']}")
        for e in experiments:
            r = results[e][q]
            cases.append(f"- {e} · {r['status']} · {r['prediction']} · score {r['qa_score']} "
                         f"· pages {r['used_pages']} · chunks {r['used_chunk_ids']}")
    write_csv(root/"summary.csv", summary)
    write_csv(root/"groups.csv", groups)
    (root/"qa_cases.md").write_text("\n\n".join(cases), encoding="utf8")
    print(root.resolve())
