"""
Approach 4: LLM expansion. Runs BM25 on the LLM-expanded queries in expansions.tsv.

Inputs:  corpus.jsonl, queries.tsv, expansions.tsv (qid<TAB>expanded query, no header)
Output:  runs/llm.run, and the [llm] section appended to runs/preview.txt
"""

import os
import re

from rank_bm25 import BM25Okapi

from run_search import load_docs, load_queries, search, word_tokens


def load_expansions(path="expansions.tsv"):
    """Accepts tabs or spaces after the qid, since pasting from a chat often turns tabs into spaces."""
    exp = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            m = re.match(r"\s*\**\s*(Q\d+)\**\s*[:.\-]?\s+(.+?)\s*$", line)
            if m:
                exp[m.group(1)] = m.group(2).strip("*` ")
    return exp


def main():
    docs = load_docs()
    queries = load_queries()
    exp = load_expansions()

    missing = [q["qid"] for q in queries if q["qid"] not in exp]
    if missing:
        raise SystemExit(f"expansions.tsv is missing: {', '.join(missing)}")

    expanded = [dict(q, query=exp[q["qid"]]) for q in queries]
    texts = [f"{d['title']} {d['text']}" for d in docs]
    bm25 = BM25Okapi([word_tokens(t) for t in texts])
    run, preview = search(bm25, word_tokens, docs, expanded, "llm")

    os.makedirs("runs", exist_ok=True)
    with open("runs/llm.run", "w") as f:
        f.write("\n".join(run) + "\n")
    with open("runs/preview.txt", "a") as f:
        f.write("\n".join(preview) + "\n")
    print("Wrote runs/llm.run")


if __name__ == "__main__":
    main()