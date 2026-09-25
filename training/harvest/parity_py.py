import json, sys
sys.path.insert(0, "/job/work")
from zap.extract import extract_page, serialize
d = sys.argv[1]
py = json.load(open(f"{d}/py.json"))
for p in py:
    html = open(f"{d}/{p['file']}").read()
    p["texts"] = [serialize(f["ctx"], f["fields"]) for f in extract_page(html, p["url"], want_teacher=False)]
json.dump(py, open(f"{d}/py5.json", "w"), ensure_ascii=False)
print("ok", sum(len(p["texts"]) for p in py))
