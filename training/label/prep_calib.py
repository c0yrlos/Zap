"""Calibration set: deduped pilot forms with >=1 mappable autocomplete token."""
import json, sys
sys.path.insert(0, "/job/work")
from label.common import load_forms, ac_label
seen, out = set(), []
for r in load_forms(sys.argv[1]):
    if not r.get("html") or r["sig"] in seen:
        continue
    seen.add(r["sig"])
    if any(ac_label(f["ac"]) for f in r["fields"]):
        out.append(r)
with open(sys.argv[2], "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out), "calibration forms")
