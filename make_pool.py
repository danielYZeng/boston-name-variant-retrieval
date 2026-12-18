"""
Pool the top results from every run into one judging sheet.

Inputs:  corpus.jsonl, queries.tsv, runs/*.run
Outputs: judgments.csv  - open in Excel, complete the grade (and note) columns
         pool.json      - which methods retrieved each document (kept out of the
                          sheet so I judged without knowing the method)

Rerunning keeps any grades already entered in judgments.csv.
"""

import csv
import glob
import json
import os
import random
import re
import sys

from run_search import load_docs, load_queries

DEPTH = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SNIPPET_WORDS = 110


def read_run(path):
    ranks = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, docid, rank = parts[0], parts[1], parts[2], int(parts[3])
            ranks.setdefault(qid, []).append((rank, docid))
    return {q: [d for _, d in sorted(v)] for q, v in ranks.items()}


def make_snippet(text, terms):
    """Opening words, then short windows around query or official-name terms."""
    words = text.split()
    parts = [" ".join(words[:45])]
    used = set(range(45))
    lowered = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in words]
    for i, w in enumerate(lowered):
        if len(" ".join(parts).split()) >= SNIPPET_WORDS:
            break
        if i in used or not w:
            continue
        if any(w.startswith(t) for t in terms):
            lo, hi = max(0, i - 10), min(len(words), i + 15)
            parts.append(" ".join(words[lo:hi]))
            used.update(range(lo, hi))
    return " ... ".join(parts)


def main():
    docs = {d["id"]: d for d in load_docs()}
    queries = load_queries()
    runs = {os.path.basename(p)[:-4]: read_run(p) for p in sorted(glob.glob("runs/*.run"))}
    if not runs:
        raise SystemExit("No run files in runs/. Run run_search.py first.")
    print(f"Pooling top {DEPTH} from: {', '.join(runs)}")

    old = {}
    if os.path.exists("judgments.csv"):
        with open("judgments.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                old[(r["qid"], r["docid"])] = (r.get("grade", ""), r.get("note", ""))

    pool, rows = {}, []
    rng = random.Random(4220)
    for q in queries:
        qid = q["qid"]
        found = {}
        for method, ranking in runs.items():
            for docid in ranking.get(qid, [])[:DEPTH]:
                found.setdefault(docid, []).append(method)
        pool[qid] = found
        ids = list(found)
        rng.shuffle(ids)  # hide the ranking order while judging
        terms = {t for t in re.findall(r"[a-z0-9]+", (q["query"] + " " + q["official"]).lower())
                 if len(t) > 2 and t not in {"the", "for", "and", "station", "line"}}
        for docid in ids:
            d = docs[docid]
            grade, note = old.get((qid, docid), ("", ""))
            rows.append({"qid": qid, "query": q["query"], "docid": docid,
                         "title": d["title"], "url": d["url"],
                         "snippet": make_snippet(d["text"], terms),
                         "grade": grade, "note": note})

    with open("judgments.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "query", "docid", "title", "url",
                                          "snippet", "grade", "note"])
        w.writeheader()
        w.writerows(rows)
    with open("pool.json", "w") as f:
        json.dump(pool, f, indent=1)

    done = sum(1 for r in rows if r["grade"] != "")
    print(f"{len(rows)} documents to judge across {len(queries)} queries "
          f"({done} already graded). Wrote judgments.csv and pool.json")
    for q in queries:
        print(f"  {q['qid']}: {len(pool[q['qid']])}")


if __name__ == "__main__":
    main()