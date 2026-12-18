"""
Collect the corpus for the Boston name-variant retrieval project.

Sources:
  1. Wikipedia: every page in the categories below, plus the explicit titles
     (answer pages and deliberate "trap" pages).
  2. MBTA: every subway and commuter rail station page and every route page
     on mbta.com (IDs come from the MBTA V3 API, so nothing is guessed),
     plus all current service alerts as their own documents.
  3. Any extra pages listed in urls.txt (mass.gov, boston.gov, bluebikes.com...).

Output: corpus.jsonl  (one document per line: id, title, url, source,
        date_collected, text) and collect_log.txt (what was missing or empty).

Optional: set MBTA_API_KEY in environment for a higher rate limit.
"""

import hashlib
import json
import os
import sys
import time
from datetime import date

import requests
import trafilatura
from tqdm import tqdm

HEADERS = {"User-Agent": "NEU-IR-course-project/1.0 (student research; zeng.da@northeastern.edu)"}
WIKI_API = "https://en.wikipedia.org/w/api.php"
MBTA_API = "https://api-v3.mbta.com"
TODAY = date.today().isoformat()
MIN_WORDS = 40  # skip near-empty pages

# --- Wikipedia categories (bulk). Empty or misspelled ones are reported in the log. ---
WIKI_CATEGORIES = [
    "Category:Massachusetts Bay Transportation Authority",
    "Category:Red Line (MBTA) stations",
    "Category:Orange Line (MBTA) stations",
    "Category:Blue Line (MBTA) stations",
    "Category:Green Line (MBTA) stations",
    "Category:MBTA Commuter Rail stations",
    "Category:Neighborhoods in Boston",
    "Category:Bridges in Boston",
    "Category:Streets in Boston",
    "Category:Squares in Boston",
    "Category:Transportation in Boston",
    "Category:Parks in Boston",
    "Category:Buildings and structures in Boston",
    "Category:Museums in Boston",
    "Category:Hospitals in Boston",
    "Category:Universities and colleges in Boston",
    "Category:Cities in Massachusetts",
]

# --- Pages your queries need (answer pages). Redirects are followed automatically. ---
WIKI_ANSWER_TITLES = [
    "South Boston", "East Boston", "Jamaica Plain", "Dorchester, Boston",
    "Government Center station", "Government Center, Boston",
    "Commonwealth Avenue (Boston)", "Green Line D branch", "Green Line E branch",
    "Massachusetts Turnpike", "Allston", "Prudential Center", "Prudential station",
    "Scollay Square", "Worcester, Massachusetts", "Framingham/Worcester Line",
    "MBTA Commuter Rail", "Ashmont station", "Mattapan Line",
    "Downtown Crossing station", "Red Line (MBTA)", "Orange Line (MBTA)",
    "Blue Line (MBTA)", "Nubian station", "Nubian Square",
    "Leominster, Massachusetts", "Massachusetts Registry of Motor Vehicles",
    "Longwood Medical and Academic Area", "Longwood Medical Area station",
    "Museum of Fine Arts, Boston", "Museum of Fine Arts station",
    "Charles/MGH station", "JFK/UMass station", "Bluebikes", "TD Garden",
    "Harvard Bridge", "Longfellow Bridge", "Tobin Bridge",
    "Haverhill, Massachusetts", "Gloucester, Massachusetts",
    "Fitchburg Line", "Haverhill Line", "Rockport Line",
]

# --- Deliberate traps: wrong meanings your methods might retrieve. Keep these! ---
WIKI_TRAP_TITLES = [
    "Massachusetts Department of Transportation",     # "Dot"
    "United States Department of Transportation",     # "Dot"
    "Dudley, Massachusetts",                          # "Dudley"
    "Purple Line (CTA)",                              # "Purple Line"
    "Purple Line (Maryland)",                         # "Purple Line"
    "Master of Fine Arts",                            # "MFA"
    "Multi-factor authentication",                    # "MFA"
    "Reinforcement learning",                         # "RL"
    "High-speed rail",                                # "high-speed line"
    "Longwood station",                               # D branch stop, not the LMA
    "Fenway Park",
]

EXCLUDE_WORDS = ("people", "images", "template", "wikipedia", "stub",
                 "alumni", "faculty", "births", "deaths", "photographs", "media")

SUBCAT_CACHE = "subcat_cache.json"
try:
    _subcat_cache = json.load(open(SUBCAT_CACHE))
except (FileNotFoundError, json.JSONDecodeError):
    _subcat_cache = {}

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
    raise RuntimeError(f"Gave up after {tries} tries: {params.get('cmtitle')}")

def get_subcategories(cat):
    if cat in _subcat_cache:
        return _subcat_cache[cat]
    subs, cont = [], {}
    while True:
        params = {"action": "query", "list": "categorymembers", "cmtitle": cat,
                  "cmtype": "subcat", "cmlimit": "500", "format": "json",
                  "maxlag": "5", **cont}
        data = wiki_get(params)
        subs += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
        if "continue" not in data:
            break
        cont = data["continue"]
        time.sleep(1)
    _subcat_cache[cat] = subs
    json.dump(_subcat_cache, open(SUBCAT_CACHE, "w"), indent=1)
    return subs

def expand_categories(cats):
    out = list(cats)
    for c in cats:
        for s in get_subcategories(c):
            if s not in out and not any(w in s.lower() for w in EXCLUDE_WORDS):
                out.append(s)
        time.sleep(1)
    return out

EXEMPT_TITLES = set(WIKI_ANSWER_TITLES + WIKI_TRAP_TITLES)
MIN_WORDS_ALERT = 5

# Cache fetched pages so reruns only download what failed before
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(key):
    return os.path.join(CACHE_DIR, hashlib.md5(key.encode()).hexdigest() + ".json")


def cache_get(key):
    p = _cache_path(key)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def cache_put(key, value):
    with open(_cache_path(key), "w") as f:
        json.dump(value, f)


log_lines = []


def log(msg):
    log_lines.append(msg)
    print(msg, file=sys.stderr)


def get_json(url, params=None, headers=None, retries=5):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers or HEADERS, timeout=30)
            if r.status_code in (429, 503):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            # Wikipedia signals throttling inside a normal 200 response
            if isinstance(data, dict) and "error" in data:
                code = data["error"].get("code", "")
                time.sleep(5 * (attempt + 1))
                if attempt == retries - 1:
                    log(f"FAILED (API error {code}) {url} {params}")
                    return None
                continue
            return data
        except (requests.RequestException, ValueError) as e:
            if attempt == retries - 1:
                log(f"FAILED {url} {params}: {e}")
                return None
            time.sleep(2 * (attempt + 1))
    return None


# ---------------- Wikipedia ----------------

def wiki_category_members(category):
    titles, cont = [], None
    while True:
        params = {"action": "query", "list": "categorymembers", "cmtitle": category,
                  "cmlimit": "500", "cmtype": "page", "format": "json"}
        if cont:
            params["cmcontinue"] = cont
        data = get_json(WIKI_API, params)
        if not data:
            break
        titles += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            break
    return titles


def wiki_page(title):
    """Full plain-text extract. Returns (page, reason); page is None when not found."""
    cached = cache_get("wiki:" + title)
    if cached:
        return cached, "cached"
    params = {"action": "query", "prop": "extracts|info", "explaintext": "1",
              "inprop": "url", "redirects": "1", "titles": title,
              "format": "json", "maxlag": "5"}
    for attempt in range(4):
        data = get_json(WIKI_API, params)
        pages = (data or {}).get("query", {}).get("pages", {})
        if not pages:
            time.sleep(3 * (attempt + 1))  # empty response = throttled, not missing
            continue
        p = next(iter(pages.values()))
        if "missing" in p or "invalid" in p:
            return None, "does not exist"
        text = p.get("extract", "")
        if not text:
            time.sleep(3 * (attempt + 1))  # extract dropped under load; retry
            continue
        page = {"title": p.get("title", title), "url": p.get("fullurl", ""), "text": text}
        cache_put("wiki:" + title, page)
        return page, "ok"
    return None, "no response after retries (throttled)"


def collect_wikipedia():
    titles = []
    cats = expand_categories(WIKI_CATEGORIES)
    print(f"{len(cats)} categories after expansion")
    for cat in cats:
        members = wiki_category_members(cat)
        log(f"Wikipedia {cat}: {len(members)} pages")
        titles += members
    titles += WIKI_ANSWER_TITLES + WIKI_TRAP_TITLES
    titles = list(dict.fromkeys(titles))  # dedupe, keep order

    docs = []
    for t in tqdm(titles, desc="Wikipedia"):
        page, reason = wiki_page(t)
        if not page:
            log(f"Wikipedia MISSING ({reason}): {t}")
            continue
        docs.append({"title": page["title"], "url": page["url"],
                     "source": "wikipedia", "text": page["text"],
                     "exempt": t in EXEMPT_TITLES})
        if reason != "cached":
            time.sleep(0.5)
    return docs


# ---------------- MBTA ----------------

def mbta_headers():
    h = dict(HEADERS)
    key = os.environ.get("MBTA_API_KEY")
    if key:
        h["x-api-key"] = key
    return h


def fetch_page_text(url):
    cached = cache_get("url:" + url)
    if cached:
        return cached["title"], cached["text"]
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None, None
    text = trafilatura.extract(downloaded, include_tables=True) or ""
    meta = trafilatura.extract_metadata(downloaded)
    title = meta.title if meta and meta.title else url
    if text:
        cache_put("url:" + url, {"title": title, "text": text})
    return title, text


def collect_mbta():
    docs = []
    h = mbta_headers()

    # Station pages: subway (0 light rail, 1 heavy rail) and commuter rail (2).
    # The API returns platform-level stops for these route types, so map each
    # platform to its parent station (the ID mbta.com uses for station pages).
    stops = get_json(f"{MBTA_API}/stops", {"filter[route_type]": "0,1,2"}, h)
    stop_ids = []
    for s in (stops or {}).get("data", []):
        parent = (s.get("relationships", {}).get("parent_station", {}) or {}).get("data")
        stop_ids.append(parent["id"] if parent else s["id"])
    stop_ids = list(dict.fromkeys(stop_ids))
    log(f"MBTA stations from API: {len(stop_ids)}")
    if not stop_ids:
        log("WARNING: no MBTA stations returned; station pages will be missing")

    routes = get_json(f"{MBTA_API}/routes", {}, h)
    route_ids = [r["id"] for r in (routes or {}).get("data", [])]
    log(f"MBTA routes from API: {len(route_ids)}")

    urls = [f"https://www.mbta.com/stops/{sid}" for sid in stop_ids]
    urls += [f"https://www.mbta.com/schedules/{rid}/line" for rid in route_ids]
    urls += [f"https://www.mbta.com/schedules/{rid}/alerts" for rid in route_ids
             if rid in ("Red", "Orange", "Blue", "Green-B", "Green-C", "Green-D",
                        "Green-E", "Mattapan")]

    for url in tqdm(urls, desc="mbta.com pages"):
        title, text = fetch_page_text(url)
        if not text:
            log(f"MBTA EMPTY: {url}")
            continue
        docs.append({"title": title, "url": url, "source": "mbta.com", "text": text})
        time.sleep(0.2)

    # Current alerts, one document each (service alerts expire, so note the date)
    alerts = get_json(f"{MBTA_API}/alerts", {}, h)
    for a in (alerts or {}).get("data", []):
        attr = a.get("attributes", {})
        text = "\n".join(x for x in [attr.get("header"), attr.get("description")] if x)
        if text:
            effect = (attr.get("effect") or "").replace("_", " ").title()
            docs.append({"title": f"MBTA alert: {effect} ({a['id']})",
                         "url": f"https://www.mbta.com/alerts#{a['id']}",
                         "source": "mbta-api-alert", "text": text})
    log(f"MBTA alerts: {len((alerts or {}).get('data', []))}")
    return docs


# ---------------- Extra URLs ----------------

def collect_extra_urls(path="urls.txt"):
    docs = []
    if not os.path.exists(path):
        log("No urls.txt found; skipping extra pages")
        return docs
    with open(path) as f:
        urls = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    for url in tqdm(urls, desc="extra pages"):
        title, text = fetch_page_text(url)
        if not text:
            log(f"EXTRA EMPTY: {url}")
            continue
        source = url.split("/")[2].replace("www.", "")
        docs.append({"title": title, "url": url, "source": source, "text": text})
        time.sleep(0.3)
    return docs


# ---------------- Main ----------------

def main():
    all_docs = collect_wikipedia() + collect_mbta() + collect_extra_urls()

    seen, kept = set(), []
    for d in all_docs:
        words = len(d["text"].split())
        # Alerts and named answer/trap pages are short by nature; keep them
        min_words = MIN_WORDS_ALERT if d["source"] == "mbta-api-alert" or d.get("exempt") else MIN_WORDS
        if words < min_words:
            log(f"TOO SHORT ({words} words): {d['url']}")
            continue
        h = hashlib.md5(" ".join(d["text"].split()).lower().encode()).hexdigest()
        if h in seen:
            continue  # exact duplicate text (e.g., the same alert on several pages)
        seen.add(h)
        kept.append(d)

    with open("corpus.jsonl", "w") as f:
        for i, d in enumerate(kept, 1):
            d["id"] = f"D{i:05d}"
            d["date_collected"] = TODAY
            f.write(json.dumps({k: d[k] for k in
                                ["id", "title", "url", "source", "date_collected", "text"]}) + "\n")

    by_source = {}
    for d in kept:
        by_source[d["source"]] = by_source.get(d["source"], 0) + 1
    log(f"\nKept {len(kept)} documents (dropped {len(all_docs) - len(kept)} short/duplicate)")
    for s, n in sorted(by_source.items(), key=lambda x: -x[1]):
        log(f"  {s}: {n}")

    with open("collect_log.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()