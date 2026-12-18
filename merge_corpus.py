import json, hashlib
from collections import Counter

old = [json.loads(l) for l in open("corpus_dec8.jsonl")]
new = [json.loads(l) for l in open("corpus.jsonl")]

url_count = Counter(d["url"] for d in old if d.get("url"))
old_urls = {u for u, c in url_count.items() if c == 1}
h = lambda d: hashlib.md5(d["text"].encode()).hexdigest()
old_hashes = {h(d) for d in old}

next_id = max(int(d["id"][1:]) for d in old) + 1
merged, added = list(old), 0
for d in new:
    if d.get("url") in old_urls or h(d) in old_hashes:
        continue
    d["id"] = f"D{next_id:05d}"
    next_id += 1
    old_hashes.add(h(d))
    merged.append(d)
    added += 1

with open("corpus.jsonl", "w") as f:
    for d in merged:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(f"kept {len(old)} old, added {added} new, total {len(merged)}")