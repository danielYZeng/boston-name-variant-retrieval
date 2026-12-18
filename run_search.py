"""
Run BM25 (words) and BM25 over character n-grams on every query.

Inputs:  corpus.jsonl, queries.tsv
Outputs: runs/bm25.run, runs/ngram.run   (TREC run format: qid Q0 docid rank score tag)
         runs/preview.txt                (top 5 titles per query per method, for a sanity check)
"""

import csv
import json
import os
import re

from rank_bm25 import BM25Okapi

TOP_K = 20
NGRAM_N = 4


def word_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def char_ngrams(text, n=NGRAM_N):
    grams = []
    for w in word_tokens(text):
        w = f"#{w}#"  # mark word boundaries so "dot" != middle of "massdot"
        if len(w) <= n:
            grams.append(w)
        else:
            grams += [w[i:i + n] for i in range(len(w) - n + 1)]
    return grams


def load_docs(path="corpus.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_queries(path="queries.tsv"):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def search(index, tokenize, docs, queries, tag):
    lines, preview = [], []
    for q in queries:
        scores = index.get_scores(tokenize(q["query"]))
        ranked = sorted(range(len(docs)), key=lambda i: -scores[i])[:TOP_K]
        preview.append(f"\n[{tag}] {q['qid']}: {q['query']}")
        for rank, i in enumerate(ranked, 1):
            lines.append(f"{q['qid']} Q0 {docs[i]['id']} {rank} {scores[i]:.4f} {tag}")
            if rank <= 5:
                preview.append(f"  {rank}. {docs[i]['title'][:80]}  ({docs[i]['source']}, {scores[i]:.2f})")
    return lines, preview


def main():
    docs = load_docs()
    queries = load_queries()
    os.makedirs("runs", exist_ok=True)
    print(f"{len(docs)} documents, {len(queries)} queries")

    # Index title + text so short pages with informative titles still match
    texts = [f"{d['title']} {d['text']}" for d in docs]

    print("Indexing words...")
    bm25 = BM25Okapi([word_tokens(t) for t in texts])
    run1, prev1 = search(bm25, word_tokens, docs, queries, "bm25")

    print("Indexing character n-grams (slower)...")
    ngram = BM25Okapi([char_ngrams(t) for t in texts])
    run2, prev2 = search(ngram, char_ngrams, docs, queries, "ngram")

    with open("runs/bm25.run", "w") as f:
        f.write("\n".join(run1) + "\n")
    with open("runs/ngram.run", "w") as f:
        f.write("\n".join(run2) + "\n")
    with open("runs/preview.txt", "w") as f:
        f.write("\n".join(prev1 + prev2) + "\n")
    print("Wrote runs/bm25.run, runs/ngram.run, runs/preview.txt")


if __name__ == "__main__":
    main()
