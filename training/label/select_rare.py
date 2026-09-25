"""Round 3 selection: unlabeled real forms whose fields look like rare classes (card payment, OTP, address parts).

Usage: python select_rare.py REPS_DIR OUT_DIR --labeled DIR [--labeled DIR ...]
"""
import argparse
import gzip
import json
import os
import random
import re
import sys

sys.path.insert(0, "/job/work")
from label.select import labeled_sigs  # noqa: E402

POOLS = {
    "payment": (re.compile(r"card.?(number|no\b|num)|\bcc.?(num|number|exp|cvv|csc|name)|\bcvv|\bcvc|\bcsc\b|expir|exp.?(date|month|year)|"
                           r"kartennummer|tarjeta|carte|cartão|cardholder|name.?on.?card|security.?code|card.?code|kreditkart"), 20000),
    "otp": (re.compile(r"\botp\b|one.?time|verification.?code|verify.?code|sms.?code|\b2fa\b|\bmfa\b|totp|authenticat\w*.?code|"
                       r"passcode|auth.?code|confirmation.?code|code.?(sent|sms|e.?mail)|pin.?code|digit|認証コード|验证码|код"), 20000),
    "address": (re.compile(r"address.?(line)?.?[23]|\bapt\b|apartment|suite|\bstate\b|province|region|county|\bcity\b|town|\bzip|postal|"
                           r"postcode|\bplz\b|street|house.?(number|no)|hausnummer|ciudad|\bcep\b|district|stadt|ville|provincia"), 16000),
}


def field_text(f):
    return " ".join(str(f.get(k, "")) for k in ("name", "id", "ac", "ph", "lbl", "aria", "near", "data")).lower()


def main(a):
    os.makedirs(a.out, exist_ok=True)
    done = labeled_sigs(a.labeled)
    rng = random.Random(21)
    picked = {p: [] for p in POOLS}
    with gzip.open(os.path.join(a.reps, "reps.jsonl.gz"), "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["sig"] in done or not r.get("html"):
                continue
            txt = " ".join(field_text(x) for x in r["fields"])
            for p, (rx, _) in POOLS.items():
                if rx.search(txt):
                    picked[p].append(r)
                    break
    keep = ("uid", "url", "host", "ctx", "fields", "html", "sig", "split", "prio")
    rows = []
    for p, (_, cap) in POOLS.items():
        rng.shuffle(picked[p])
        rows += picked[p][:cap]
        print(p, len(picked[p]), "->", min(cap, len(picked[p])), flush=True)
    rng.shuffle(rows)
    for c in range(0, len(rows), 10000):
        with open(os.path.join(a.out, f"queue-{c // 10000:03d}.jsonl"), "w") as f:
            for r in rows[c:c + 10000]:
                f.write(json.dumps({k: r[k] for k in keep}, ensure_ascii=False) + "\n")
    print("queued", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reps")
    ap.add_argument("out")
    ap.add_argument("--labeled", action="append", default=[])
    main(ap.parse_args())
