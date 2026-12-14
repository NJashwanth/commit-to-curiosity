"""Merges gcov JSON output from many objects into per-file line coverage."""
import collections
import json
import sys

hits = collections.defaultdict(dict)
dec = json.JSONDecoder()
text = sys.stdin.read()
i = 0
while i < len(text):
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text):
        break
    obj, i = dec.raw_decode(text, i)
    for f in obj["files"]:
        name = f["file"]
        if not name.startswith("src/") or name == "src/main.cpp":
            continue
        for ln in f["lines"]:
            n = ln["line_number"]
            hits[name][n] = max(hits[name].get(n, 0), ln["count"])

total_hit = total = 0
for name in sorted(hits):
    lines = hits[name]
    n = len(lines)
    h = sum(1 for c in lines.values() if c > 0)
    total_hit += h
    total += n
    print(f"  {name:28s} {100 * h / n:6.1f}% of {n:5d} lines")
print(f"  {'TOTAL':28s} {100 * total_hit / total:6.1f}% of {total:5d} lines")
