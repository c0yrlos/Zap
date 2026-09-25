"""Score teacher labels against developer autocomplete tokens (the teacher may or may not have seen them).

Usage: python eval_calib.py CALIB.jsonl TEACHER.jsonl [N_EXAMPLES]
"""
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/job/work")
from label.common import ac_label  # noqa: E402
from zap.extract import serialize_field  # noqa: E402

# Format-based semantics: an identifier field with autocomplete=username may legitimately be email/tel.
ALSO_OK = {"username": {"email", "tel"}}

forms = {json.loads(l)["uid"]: json.loads(l) for l in open(sys.argv[1])}
teach = {}
for l in open(sys.argv[2]):
    j = json.loads(l)
    teach[j["uid"]] = j
n_ex = int(sys.argv[3]) if len(sys.argv) > 3 else 25
per = defaultdict(Counter)
conf = Counter()
bad = []
fail = 0
for uid, f in forms.items():
    t = teach.get(uid)
    if not t or not t["fields"]:
        fail += 1
        continue
    for fld, tl in zip(f["fields"], t["fields"]):
        g = ac_label(fld["ac"])
        if not g:
            continue
        ok = tl == g or tl in ALSO_OK.get(g, ())
        per[g]["ok" if ok else "bad"] += 1
        if not ok:
            conf[(g, tl)] += 1
            bad.append((g, tl, t["form"], f["url"], serialize_field(fld)))
tot_ok = sum(c["ok"] for c in per.values())
tot = sum(c["ok"] + c["bad"] for c in per.values())
print(f"teacher failures {fail}/{len(forms)}; autocomplete agreement {tot_ok}/{tot} = {tot_ok / max(tot, 1):.3f}")
for g, c in sorted(per.items(), key=lambda x: -(x[1]["ok"] + x[1]["bad"])):
    print(f"  {g:18s} {c['ok']:4d}/{c['ok'] + c['bad']:4d}")
print("confusions:", conf.most_common(15))
for b in bad[:n_ex]:
    print("  AC", b[0], "-> T", b[1], "| form", b[2], "|", b[3][:80], "|", b[4][:200])
print("form labels:", Counter(t["form"] for t in teach.values()).most_common())
