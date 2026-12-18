"""
Score every run against my judgments.

Inputs:  judgments.csv (graded), queries.tsv, corpus.jsonl, runs/*.run
Outputs: results/summary.md     - overall and by-variant-type tables (for slides/report)
         results/per_query.csv  - nDCG@10 per query per method (for picking examples)
         results/by_type.csv    - mean nDCG@10 by type and method (for the chart)
         qrels.txt              - judgments in TREC qrels format (to release)

Metrics:  nDCG@10 with graded gains (0-3); P@10 counting grade >= 2 as relevant.
Unjudged documents count as 0 and are reported.
"""

import csv
import glob
import math
import os
import re
from collections import defaultdict

from make_pool import read_run
from run_search import load_docs, load_queries

K = 10
REL = 2  # grade threshold for P@10 and the variant tally


def load_judgments(path="judgments.csv"):
    qrels, blank = defaultdict(dict), 0
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            g = r["grade"].strip()
            if g == "":
                blank += 1
                continue
            if g not in {"0", "1", "2", "3"}:
                raise SystemExit(f"Bad grade '{g}' for {r['qid']} {r['docid']} (use 0-3)")
            qrels[r["qid"]][r["docid"]] = int(g)
    return qrels, blank


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranking, judged, k=K):
    gains = [judged.get(d, 0) for d in ranking[:k]]
    ideal = sorted(judged.values(), reverse=True)[:k]
    return dcg(gains) / dcg(ideal) if dcg(ideal) > 0 else 0.0


def p_at_k(ranking, judged, k=K):
    return sum(1 for d in ranking[:k] if judged.get(d, 0) >= REL) / k


def contains(text, phrase):
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])",
                     text.lower()) is not None


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def main():
    queries = load_queries()
    qrels, blank = load_judgments()
    docs = {d["id"]: d for d in load_docs()}
    runs = {os.path.basename(p)[:-4]: read_run(p) for p in sorted(glob.glob("runs/*.run"))}
    methods = list(runs)
    judged_qs = [q for q in queries if qrels.get(q["qid"])]
    # A query with no relevant documents scores 0 for every method; standard
    # practice is to leave it out of averages and report it separately.
    no_rel = [q["qid"] for q in judged_qs if max(qrels[q["qid"]].values()) < REL]
    judged_qs = [q for q in judged_qs if q["qid"] not in no_rel]
    if no_rel:
        print(f"Left out (no document graded {REL}+): {', '.join(no_rel)}")
    if blank:
        print(f"Note: {blank} rows still have no grade; they count as 0.")
    print(f"Evaluating {len(judged_qs)} judged queries, methods: {', '.join(methods)}")

    per_q, unjudged = [], 0
    for q in judged_qs:
        row = {"qid": q["qid"], "query": q["query"], "type": q["type"]}
        for m in methods:
            ranking = runs[m].get(q["qid"], [])
            unjudged += sum(1 for d in ranking[:K] if d not in qrels[q["qid"]])
            row[f"{m}_ndcg"] = ndcg_at_k(ranking, qrels[q["qid"]])
            row[f"{m}_p10"] = p_at_k(ranking, qrels[q["qid"]])
        per_q.append(row)

    os.makedirs("results", exist_ok=True)
    with open("results/per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0]))
        w.writeheader()
        for r in per_q:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    types = sorted({r["type"] for r in per_q})
    with open("results/by_type.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "n_queries"] + methods)
        for t in types:
            rs = [r for r in per_q if r["type"] == t]
            w.writerow([t, len(rs)] + [f"{mean([r[f'{m}_ndcg'] for r in rs]):.3f}" for m in methods])

    # Variant tally: relevant docs that never contain the query's variant
    rel_docs = [(q, d) for q in judged_qs for d, g in qrels[q["qid"]].items() if g >= REL]
    without = sum(1 for q, d in rel_docs if not contains(docs[d]["title"] + " " + docs[d]["text"], q["variant"]))

    lines = [f"# Results ({len(judged_qs)} queries)\n",
             "## Overall\n",
             "| Method | nDCG@10 | P@10 |", "| --- | --- | --- |"]
    for m in methods:
        lines.append(f"| {m} | {mean([r[f'{m}_ndcg'] for r in per_q]):.3f} | "
                     f"{mean([r[f'{m}_p10'] for r in per_q]):.3f} |")
    lines += ["\n## nDCG@10 by variant type\n",
              "| Type | Queries | " + " | ".join(methods) + " |",
              "| --- | --- | " + " | ".join("---" for _ in methods) + " |"]
    for t in types:
        rs = [r for r in per_q if r["type"] == t]
        lines.append(f"| {t} | {len(rs)} | " +
                     " | ".join(f"{mean([r[f'{m}_ndcg'] for r in rs]):.3f}" for m in methods) + " |")
    lines += [f"\n## Variant tally\n",
              f"{without} of {len(rel_docs)} documents graded {REL} or higher do not contain "
              f"the query's variant anywhere in their text.\n",
              f"Unjudged documents in the top {K} (counted as 0): {unjudged}\n",
              f"Queries left out (no document graded {REL}+): {', '.join(no_rel) or 'none'}"]
    with open("results/summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    with open("qrels.txt", "w") as f:
        for q in judged_qs:
            for d, g in qrels[q["qid"]].items():
                f.write(f"{q['qid']} 0 {d} {g}\n")

    print("\n".join(lines))
    print("\nWrote results/summary.md, results/per_query.csv, results/by_type.csv, qrels.txt")


if __name__ == "__main__":
    main()