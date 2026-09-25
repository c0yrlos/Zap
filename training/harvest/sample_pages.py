"""Save N decoded HTML pages (with form fields) from one WARC + the Python extractor output, for JS parity tests."""
import json, os, sys, urllib.request
sys.path.insert(0, "/job/work")
from harvest.warc_stream import BASE, members, parse_record
from zap.extract import extract_page, serialize
out, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True)
res, k = [], 0
with urllib.request.urlopen(BASE + path, timeout=300) as r:
    for raw in members(r):
        rec = parse_record(raw)
        if not rec:
            continue
        url, lang, http_h, body = rec
        import re
        m = re.search(r"charset=([a-z0-9_\-]+)", http_h)
        try:
            html = body.decode(m.group(1) if m else "utf-8")
        except (LookupError, UnicodeDecodeError):
            continue
        forms = extract_page(html, url, want_teacher=False)
        if not forms:
            continue
        open(f"{out}/{k:04d}.html", "w").write(html)
        res.append({"file": f"{k:04d}.html", "url": url, "texts": [serialize(f["ctx"], f["fields"]) for f in forms]})
        k += 1
        if k >= n:
            break
json.dump(res, open(f"{out}/py.json", "w"), ensure_ascii=False)
print("saved", k)
