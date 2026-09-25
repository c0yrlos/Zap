"""Stage B: fetch WARC records by byte range and extract forms.

Usage: python fetch_extract.py CANDIDATES.jsonl OUT_DIR N_PROCS [CONC_PER_PROC]
Writes OUT_DIR/forms-XX.jsonl.gz (one form per line, with page metadata).
"""
import asyncio
import gzip
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from zap.extract import extract_page  # noqa: E402

BASE = "https://data.commoncrawl.org/"
CHARSET_RE = re.compile(rb"""<meta[^>]+charset=["']?([A-Za-z0-9_\-]+)""", re.I)
XMLDECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>", re.I)
FORMISH = re.compile(rb"<(input|select|textarea)\b", re.I)


def decode_record(raw: bytes):
    raw = gzip.decompress(raw)
    i = raw.find(b"\r\n\r\n")
    rest = raw[i + 4:]
    j = rest.find(b"\r\n\r\n")
    if j < 0:
        return None
    http_h, body = rest[:j].decode("latin-1").lower(), rest[j + 4:]
    if "\ncontent-encoding: gzip" in http_h and body[:2] == b"\x1f\x8b":
        try:
            body = gzip.decompress(body)
        except OSError:
            return None
    if len(body) > 3_000_000 or not FORMISH.search(body):
        return None
    cs = None
    m = re.search(r"content-type:[^\n]*charset=([a-z0-9_\-]+)", http_h)
    if m:
        cs = m.group(1)
    else:
        m = CHARSET_RE.search(body[:4096])
        if m:
            cs = m.group(1).decode("ascii", "ignore").lower()
    for enc in [cs, "utf-8", "cp1252"]:
        if not enc:
            continue
        try:
            html = body.decode(enc)
            break
        except (LookupError, UnicodeDecodeError):
            continue
    else:
        html = body.decode("utf-8", "replace")
    return XMLDECL_RE.sub("", html)


async def fetch(session, rec, tries=6):
    for t in range(tries):
        try:
            async with session.get(BASE + rec["filename"],
                                   headers={"Range": f"bytes={rec['offset']}-{rec['offset'] + rec['length'] - 1}"},
                                   timeout=aiohttp.ClientTimeout(total=60)) as r:
                if r.status in (200, 206):
                    return await r.read()
                if r.status in (429, 503, 500, 502, 504):
                    await asyncio.sleep(2 ** t + random.random())
                    continue
                return None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            await asyncio.sleep(2 ** t + random.random())
    return None


async def run_worker(wid, recs, out_dir, conc):
    out = gzip.open(os.path.join(out_dir, f"forms-{wid:02d}.jsonl.gz"), "wt")
    stats = {"pages": 0, "fetched": 0, "with_forms": 0, "forms": 0, "fail": 0}
    q: asyncio.Queue = asyncio.Queue()
    for r in recs:
        q.put_nowait(r)
    t0 = time.time()

    async def consumer(session):
        while True:
            try:
                rec = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            data = await fetch(session, rec)
            stats["pages"] += 1
            if data is None:
                stats["fail"] += 1
                continue
            stats["fetched"] += 1
            try:
                html = decode_record(data)
                forms = extract_page(html, rec["url"]) if html else []
            except Exception as e:  # noqa: BLE001 - malformed pages must not kill the worker
                stats.setdefault("err", 0)
                stats["err"] += 1
                forms = []
            if forms:
                stats["with_forms"] += 1
            for k, f in enumerate(forms):
                f.update(url=rec["url"], host=rec["host"], lang=rec["lang"], src=rec["src"], fidx=k)
                out.write(json.dumps(f, ensure_ascii=False) + "\n")
                stats["forms"] += 1
            if wid == 0 and stats["pages"] % 500 == 0:
                el = time.time() - t0
                print(f"w0 {stats} {stats['pages'] / el:.1f} pages/s", flush=True)
            await asyncio.sleep(0)

    conn = aiohttp.TCPConnector(limit=conc)
    async with aiohttp.ClientSession(connector=conn) as session:
        await asyncio.gather(*[consumer(session) for _ in range(conc)])
    out.close()
    return stats


def worker(args):
    wid, recs, out_dir, conc = args
    return asyncio.run(run_worker(wid, recs, out_dir, conc))


if __name__ == "__main__":
    cand, out_dir, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3])
    conc = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    os.makedirs(out_dir, exist_ok=True)
    recs = [json.loads(l) for l in open(cand)]
    random.Random(7).shuffle(recs)
    chunks = [(i, recs[i::nproc], out_dir, conc) for i in range(nproc)]
    t0 = time.time()
    with mp.Pool(nproc) as pool:
        results = pool.map(worker, chunks)
    tot = {}
    for r in results:
        for k, v in r.items():
            tot[k] = tot.get(k, 0) + v
    print(f"DONE {time.time() - t0:.0f}s {tot}", flush=True)
