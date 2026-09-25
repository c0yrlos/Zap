"""Stream whole Common Crawl WARC files (one HTTP request per file) and extract forms.

A WARC.gz is a concatenation of per-record gzip members; we split members on the fly and hand
HTML response records to a process pool. Far fewer requests than per-page range fetches.

Usage: python warc_stream.py OUT_DIR N_FILES [--procs 24] [--parallel 3] [--seed 7]
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from threading import Lock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from harvest.fetch_extract import FORMISH  # noqa: E402
from harvest.polite_harvest import Writer  # noqa: E402
from zap.extract import extract_page  # noqa: E402

BASE = "https://data.commoncrawl.org/"
CRAWL = "CC-MAIN-2026-39"


def members(stream):
    """Yield decompressed gzip members from a byte stream."""
    buf = b""
    d = zlib.decompressobj(31)
    out = []
    while True:
        chunk = stream.read(1 << 20)
        if not chunk:
            break
        buf += chunk
        while buf:
            data = d.decompress(buf)
            out.append(data)
            if d.eof:
                yield b"".join(out)
                out = []
                buf = d.unused_data
                d = zlib.decompressobj(31)
            else:
                buf = b""


def parse_record(raw):
    i = raw.find(b"\r\n\r\n")
    if i < 0:
        return None
    wh = raw[:i].decode("latin-1")
    if "WARC-Type: response" not in wh:
        return None
    url = ""
    for line in wh.split("\r\n"):
        if line.startswith("WARC-Target-URI:"):
            url = line.split(":", 1)[1].strip()
    lang = ""
    for line in wh.split("\r\n"):
        if line.startswith("WARC-Identified-Content-Language:"):
            lang = line.split(":", 1)[1].strip()
    rest = raw[i + 4:]
    j = rest.find(b"\r\n\r\n")
    if j < 0:
        return None
    http_h = rest[:j].decode("latin-1").lower()
    if "content-type: text/html" not in http_h and "application/xhtml" not in http_h:
        return None
    body = rest[j + 4:]
    if len(body) > 3_000_000 or not FORMISH.search(body):
        return None
    return url, lang, http_h, body


def extract_job(item):
    url, lang, http_h, body = item
    import re
    cs = None
    m = re.search(r"content-type:[^\n]*charset=([a-z0-9_\-]+)", http_h)
    if m:
        cs = m.group(1)
    else:
        m = re.search(rb"""<meta[^>]+charset=["']?([A-Za-z0-9_\-]+)""", body[:4096], re.I)
        if m:
            cs = m.group(1).decode("ascii", "ignore").lower()
    html = None
    for enc in [cs, "utf-8", "cp1252"]:
        if not enc:
            continue
        try:
            html = body.decode(enc)
            break
        except (LookupError, UnicodeDecodeError):
            continue
    if html is None:
        html = body.decode("utf-8", "replace")
    html = re.sub(r"^\s*<\?xml[^>]*\?>", "", html, flags=re.I)
    try:
        return url, lang, extract_page(html, url)
    except Exception:  # noqa: BLE001
        return url, lang, []


def host_of(url):
    try:
        h = url.split("/")[2].lower()
    except IndexError:
        return ""
    return ",".join(reversed(h.split(":")[0].split(".")))


def process_file(path, pool, writer, lock, stats):
    t0 = time.time()
    req = urllib.request.Request(BASE + path)
    batch, futures = [], []
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in members(r):
            rec = parse_record(raw)
            if rec:
                batch.append(rec)
            if len(batch) >= 64:
                futures.append(pool.submit(_batch, batch))
                batch = []
    if batch:
        futures.append(pool.submit(_batch, batch))
    n_pages = n_forms = 0
    for fu in futures:
        for url, lang, forms in fu.result():
            n_pages += 1
            host = host_of(url)
            with lock:
                for k, f in enumerate(forms):
                    f.update(url=url, host=host, lang=lang, src="warc", fidx=k)
                    writer.write(f)
                    n_forms += 1
    with lock:
        stats["files"] += 1
        stats["pages"] += n_pages
        stats["forms"] += n_forms
    print(f"{path.split('/')[-1]} {n_pages} form-pages {n_forms} forms {time.time() - t0:.0f}s total {stats}", flush=True)


def _batch(items):
    return [extract_job(it) for it in items]


def main(a):
    os.makedirs(a.out, exist_ok=True)
    paths_file = os.path.join(a.out, "..", "warc.paths")
    if not os.path.exists(paths_file):
        with urllib.request.urlopen(f"{BASE}crawl-data/{CRAWL}/warc.paths.gz") as r:
            open(paths_file, "wb").write(gzip.decompress(r.read()))
    paths = open(paths_file).read().split()
    random.Random(a.seed).shuffle(paths)
    paths = paths[:a.n_files]
    writer = Writer(a.out, per_shard=10000)
    lock = Lock()
    stats = {"files": 0, "pages": 0, "forms": 0}
    with ProcessPoolExecutor(a.procs) as pool, ThreadPoolExecutor(a.parallel) as tp:
        futs = [tp.submit(process_file, p, pool, writer, lock, stats) for p in paths]
        for f in futs:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print("file failed:", e, flush=True)
    writer.close()
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("n_files", type=int)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    main(ap.parse_args())
