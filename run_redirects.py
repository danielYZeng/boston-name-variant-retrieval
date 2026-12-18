"""
Method 4: query expansion with Wikipedia redirects (no hand-built list, no LLM).

For each query, every phrase of 1-4 consecutive words is looked up on Wikipedia.
If a phrase is a REDIRECT (e.g. "Southie" -> "South Boston"), the redirect's
target title is appended to the query. Longer phrases are tried first, and words
already covered by a matched phrase are not looked up again. Redirects that
lead to disambiguation pages, or that only change case or plural ("Trains" ->
"Train"), are ignored. Parenthetical qualifiers are dropped from targets
("Commonwealth Avenue (Boston)" -> "Commonwealth Avenue").

The expanded query is then searched with the same word-level BM25 as bm25/llm,
so any difference from bm25 comes only from the added redirect targets.

Inputs:  corpus.jsonl, queries.tsv
Outputs: runs/redirects.run
         redirect_expansions.tsv   (qid, original query, expanded query, what fired)
         redirects_cache.json      (Wikipedia answers, so reruns don't refetch)
"""

import json
import os
import re
import time

import requests
from rank_bm25 import BM25Okapi

from run_search import load_docs, load_queries, search, word_tokens

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "NEU-IR-course-project/1.0 (student research; zeng.da@northeastern.edu)"}
CACHE = "redirects_cache.json"
MAX_N = 4


def wiki_get(params, tries=6):
    wait = 5
    for _ in range(tries):
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            delay = int(r.headers.get("Retry-After", wait))
            print(f"  Wikipedia throttled ({r.status_code}), waiting {delay}s...")
            time.sleep(delay)
            wait = min(wait * 2, 120)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Wikipedia kept throttling; wait a few minutes and rerun.")


def lookup(phrases, cache):
    """Fill cache[phrase] with the redirect target title, or None."""
    todo = [p for p in phrases if p not in cache]
    for i in range(0, len(todo), 50):  # API accepts 50 titles per request
        batch = todo[i:i + 50]
        data = wiki_get({
            "action": "query", "titles": "|".join(batch), "redirects": 1,
            "prop": "pageprops", "ppprop": "disambiguation",
            "format": "json", "maxlag": "5",
        })
        q = data.get("query", {})
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
        disamb = {p["title"] for p in q.get("pages", {}).values()
                  if "disambiguation" in p.get("pageprops", {})}
        for p in batch:
            t = norm.get(p, p)
            target = redir.get(t)
            cache[p] = target if target and target not in disamb else None
        time.sleep(1)


def clean_target(title):
    return re.sub(r"\s*\(.*?\)", "", title).strip()


def trivial(phrase, target):
    a = re.sub(r"[^a-z0-9 ]", "", phrase.lower()).rstrip("s")
    b = re.sub(r"[^a-z0-9 ]", "", target.lower()).rstrip("s")
    return a == b


def candidate_phrases(query):
    words = query.split()
    out = []
    for n in range(MAX_N, 0, -1):
        for i in range(len(words) - n + 1):
            out.append((i, n, " ".join(words[i:i + n])))
    return out


def expand(query, cache):
    used = set()
    added, fired = [], []
    for i, n, phrase in candidate_phrases(query):
        span = set(range(i, i + n))
        if span & used:
            continue
        target = cache.get(phrase)
        if not target or trivial(phrase, target):
            continue
        t = clean_target(target)
        used |= span
        if t not in added:
            added.append(t)
            fired.append(f"{phrase} -> {target}")
    return (query + " " + " ".join(added)).strip(), fired


def main():
    try:
        cache = json.load(open(CACHE))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}

    queries = load_queries()
    phrases = sorted({p for q in queries for _, _, p in candidate_phrases(q["query"])})
    print(f"Looking up {len(phrases)} phrases on Wikipedia...")
    lookup(phrases, cache)
    json.dump(cache, open(CACHE, "w"), indent=1)

    expanded, rows = [], []
    for q in queries:
        new_q, fired = expand(q["query"], cache)
        expanded.append(dict(q, query=new_q))
        rows.append(f"{q['qid']}\t{q['query']}\t{new_q}\t{'; '.join(fired) or '(none)'}")
    with open("redirect_expansions.tsv", "w") as f:
        f.write("qid\toriginal\texpanded\tredirects_used\n" + "\n".join(rows) + "\n")

    docs = load_docs()
    texts = [f"{d['title']} {d['text']}" for d in docs]
    bm25 = BM25Okapi([word_tokens(t) for t in texts])
    run, preview = search(bm25, word_tokens, docs, expanded, "redirects")

    os.makedirs("runs", exist_ok=True)
    with open("runs/redirects.run", "w") as f:
        f.write("\n".join(run) + "\n")
    with open("runs/preview.txt", "a") as f:
        f.write("\n".join(preview) + "\n")
    print("Wrote runs/redirects.run and redirect_expansions.tsv")


if __name__ == "__main__":
    main()