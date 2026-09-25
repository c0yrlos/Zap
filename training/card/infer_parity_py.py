"""Python side of the JS/Python inference parity test: classify saved pages with zap_infer.Zap."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zap_infer import Zap
model_dir, pdir, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
zap = Zap.from_pretrained(model_dir)
pages = json.load(open(os.path.join(pdir, "py.json")))[:n]
res = []
for p in pages:
    r = zap.classify_html(open(os.path.join(pdir, p["file"])).read(), p["url"])
    res.append({"file": p["file"], "forms": [{"form": f["form"], "fields": [x["label"] for x in f["fields"]]} for f in r]})
json.dump(res, open(out, "w"))
print("ok", sum(len(r["forms"]) for r in res))
