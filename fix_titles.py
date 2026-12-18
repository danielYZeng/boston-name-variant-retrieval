"""
Replace the "Main Menu" titles of mbta.com pages with real names.

Default: fixes titles in judgments.csv only. Grades, notes, rankings and
results are untouched.
"""

import csv
import json
import re
import sys

BAD = {"main menu", ""}


def clean_route(rid):
    if rid.startswith("CR-"):
        return f"Commuter Rail {rid[3:]} Line"
    if rid.startswith("Green-"):
        return f"Green Line {rid[6:]} branch"
    if rid in ("Red", "Orange", "Blue"):
        return f"{rid} Line"
    if rid == "Mattapan":
        return "Mattapan Line"
    return f"Route {rid}"


def stop_name(text):
    """The station name: the capitalized words just before 'station Information'."""
    i = text.find(" station Information")
    if i < 0:
        return None
    before = re.sub(r"(?: Zone \S+)?(?: P)?$", "", text[:i].rstrip())
    words, name = before.split(), []
    for w in reversed(words):
        if not (w[0].isupper() or w[0].isdigit() or w in ("of", "/", "&")):
            break
        if name and w[-1] in ".:!?" and w not in ("St.", "Ave.", "Sq."):
            break  # end of the sentence before the name
        name.insert(0, w)
        if len(name) == 5:
            break
    return " ".join(name) or None


def better_title(url, text, old):
    if (old or "").strip().lower() not in BAD and old != url:
        return old
    m = re.search(r"mbta\.com/(.*)", url or "")
    path = m.group(1).strip("/") if m else ""

    if path.startswith("stops/"):
        name = stop_name(text)
        if name:
            return f"{name} station (MBTA stop page)"
        return f"MBTA stop page ({path.split('/', 1)[1]})"

    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "schedules":
        rid, kind = parts[1], parts[2]
        named = re.search(r'"route":\{"id":"' + re.escape(rid) + r'","name":"([^"]+)"', text)
        route = named.group(1) if named else clean_route(rid)
        return f"{route}: MBTA {kind} page"
    if path.startswith("alerts/"):
        return f"MBTA {parts[1]} alerts"
    if path:
        return "MBTA " + path.replace("/", " ").replace("-", " ")
    return old


def main():
    with open("corpus.jsonl") as f:
        docs = [json.loads(line) for line in f]
    fixed = {d["id"]: better_title(d["url"], d["text"], d["title"]) for d in docs}

    with open("judgments.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    changed = 0
    for r in rows:
        new = fixed.get(r["docid"], r["title"])
        if new != r["title"]:
            r["title"], changed = new, changed + 1
    with open("judgments.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"judgments.csv: fixed {changed} titles (grades and notes unchanged)")

    if "--corpus" in sys.argv:
        n = 0
        for d in docs:
            if fixed[d["id"]] != d["title"]:
                d["title"], n = fixed[d["id"]], n + 1
        with open("corpus.jsonl", "w") as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")
        print(f"corpus.jsonl: fixed {n} titles. Now rerun run_search.py, run_llm.py, make_pool.py")

    still = sorted({r["title"] for r in rows if r["title"].lower() in BAD})
    if still:
        print("Still unnamed:", still)


if __name__ == "__main__":
    main()