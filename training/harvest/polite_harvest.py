"""Polite streaming Common Crawl harvester (replaces the burst-y two-stage pilot).

One asyncio fetcher with an adaptive global request rate (backs off hard on 403/429/503),
CDX index blocks fetched on demand, form-likely URLs prioritized, parsing in a process pool.
Forms are written to rotating shards OUT/part-NNNN.jsonl.gz (a shard is complete once renamed from .tmp).

Usage: python polite_harvest.py OUT_DIR MAX_PAGES [--rate 15] [--max-rate 40] [--procs 12]
"""
import argparse
import asyncio
import gzip
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from harvest.fetch_extract import decode_record  # noqa: E402
from zap.extract import extract_page  # noqa: E402

CRAWL = "CC-MAIN-2026-39"
BASE = "https://data.commoncrawl.org/"
IDX = f"{BASE}cc-index/collections/{CRAWL}/indexes/"
HTML_MIMES = ("text/html", "application/xhtml+xml")
TIER1 = re.compile(
    r"log-?_?in|sign-?_?in|signon|logon|/auth|sso|register|registration|sign-?_?up|create-?_?account|passw|forgot|"
    r"reset|recover|checkout|wp-login|my-?account|/account|anmelden|registrier|passwort|connexion|inscription|"
    r"mot-de-passe|iniciar-sesion|registro|contrase|entrar|cadastro|senha|accedi|registrati|inloggen|registreren|"
    r"wachtwoord|logowanie|rejestracja|zaloguj|giris|kayit|sifre|dang-nhap|dang-ky|masuk|daftar|vhod|parol|2fa|"
    r"verify|otp|mfa|billing|payment|%e7%99%bb|%e6%b3%a8%e5%86%8c|%e3%83%ad%e3%82%b0|%eb%a1%9c%ea%b7%b8")
TIER2 = re.compile(
    r"account|join|subscribe|newsletter|contact|profile|member|/user|customer|konto|compte|cuenta|conta|accesso|"
    r"uye|verification|shipping|address|booking|reserv|quote|apply|enquiry|inquiry|order|cart|basket|kirjaudu|"
    r"logga|tilmeld|registr|prihlas|belepes|autentic|%d0%b2%d1%85%d0%be%d0%b4")


class Limiter:
    def __init__(self, rate, max_rate):
        self.rate, self.max_rate = rate, max_rate
        self.next_t = time.monotonic()
        self.pause_until = 0.0
        self.ok_streak = 0
        self.blocks = 0

    async def wait(self):
        while True:
            now = time.monotonic()
            if now < self.pause_until:
                await asyncio.sleep(self.pause_until - now)
                continue
            if now >= self.next_t:
                self.next_t = max(self.next_t, now - 0.5) + 1.0 / self.rate
                return
            await asyncio.sleep(self.next_t - now)

    def ok(self):
        self.ok_streak += 1
        if self.ok_streak >= 400 and self.rate < self.max_rate:
            self.rate = min(self.max_rate, self.rate * 1.1)
            self.ok_streak = 0

    def throttled(self, status):
        self.blocks += 1
        self.ok_streak = 0
        self.rate = max(2.0, self.rate / 2)
        pause = 90 if status == 403 else 20
        self.pause_until = max(self.pause_until, time.monotonic() + pause)
        print(f"throttled {status}: pausing {pause}s, rate -> {self.rate:.1f}/s", flush=True)


async def get(session, lim, url, rng=None, tries=8):
    for _ in range(tries):
        await lim.wait()
        try:
            headers = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
            async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=90)) as r:
                if r.status in (200, 206):
                    data = await r.read()
                    lim.ok()
                    return data
                if r.status in (403, 429, 503):
                    lim.throttled(r.status)
                    continue
                if r.status >= 500:
                    await asyncio.sleep(3)
                    continue
                return None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            await asyncio.sleep(3)
    return None


def parse_job(args):
    rec, data = args
    try:
        html = decode_record(data)
        return rec, (extract_page(html, rec["url"]) if html else [])
    except Exception:  # noqa: BLE001
        return rec, []


class Writer:
    def __init__(self, out_dir, per_shard=5000):
        self.out_dir, self.per_shard = out_dir, per_shard
        self.n_shard = len([f for f in os.listdir(out_dir) if f.startswith("part-")])
        self.f, self.count, self.total = None, 0, 0

    def write(self, row):
        if self.f is None:
            self.path = os.path.join(self.out_dir, f"part-{self.n_shard:04d}.jsonl.gz")
            self.f = gzip.open(self.path + ".tmp", "wt")
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count += 1
        self.total += 1
        if self.count >= self.per_shard:
            self.close()

    def close(self):
        if self.f:
            self.f.close()
            os.rename(self.path + ".tmp", self.path)
            self.f, self.count = None, 0
            self.n_shard += 1


async def main(a):
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    lim = Limiter(a.rate, a.max_rate)
    writer = Writer(a.out)
    pool = ProcessPoolExecutor(a.procs)
    loop = asyncio.get_running_loop()
    queues = {"t1": [], "t2": [], "rand": []}
    per_host = defaultdict(int)
    stats = defaultdict(int)
    t0 = time.time()
    cache = os.path.join(a.out, "..", "cluster.idx")
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=a.conc)) as s:
        if not os.path.exists(cache):
            data = await get(s, lim, IDX + "cluster.idx")
            if not data:
                raise SystemExit("cannot fetch cluster.idx")
            open(cache, "wb").write(data)
        blocks = []
        for line in open(cache):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                blocks.append((p[1], int(p[2]), int(p[3])))
        rnd.shuffle(blocks)
        print(f"{len(blocks)} index blocks", flush=True)
        block_i = 0
        refill_lock = asyncio.Lock()

        async def refill():
            nonlocal block_i
            async with refill_lock:
                if len(queues["t1"]) > 300 or block_i >= len(blocks):
                    return
                shard, off, ln = blocks[block_i]
                block_i += 1
                data = await get(s, lim, IDX + shard, (off, off + ln - 1))
                stats["blocks"] += 1
                if not data:
                    return
                for line in gzip.decompress(data).decode("utf-8", "replace").splitlines():
                    sp = line.find(" {")
                    if sp < 0:
                        continue
                    surt = line[:line.find(" ")]
                    try:
                        j = json.loads(line[sp + 1:])
                    except json.JSONDecodeError:
                        continue
                    if j.get("status") != "200" or j.get("mime-detected", j.get("mime")) not in HTML_MIMES:
                        continue
                    host = surt[:surt.find(")")]
                    path = surt[surt.find(")") + 1:].lower()
                    rec = {"url": j["url"], "filename": j["filename"], "offset": int(j["offset"]),
                           "length": int(j["length"]), "lang": j.get("languages", ""), "host": host}
                    if TIER1.search(path):
                        tier = "t1"
                    elif TIER2.search(path):
                        tier = "t2"
                    elif rnd.random() < 1 / 150:
                        tier = "rand"
                    else:
                        continue
                    cap = 2 if tier == "rand" else 5
                    if per_host[(host, tier)] >= cap:
                        continue
                    per_host[(host, tier)] += 1
                    rec["src"] = tier
                    queues[tier].append(rec)
                for q in queues.values():
                    rnd.shuffle(q)

        async def next_rec():
            while True:
                if len(queues["t1"]) < 200:
                    await refill()
                x = rnd.random()
                order = ["t1", "t2", "rand"] if x < 0.6 else (["t2", "t1", "rand"] if x < 0.85 else ["rand", "t1", "t2"])
                for t in order:
                    if queues[t]:
                        return queues[t].pop()
                if block_i >= len(blocks):
                    return None

        pages = 0

        async def fetcher():
            nonlocal pages
            while pages < a.max_pages:
                rec = await next_rec()
                if rec is None:
                    return
                pages += 1
                data = await get(s, lim, BASE + rec["filename"], (rec["offset"], rec["offset"] + rec["length"] - 1))
                if not data:
                    stats["fail"] += 1
                    continue
                rec2, forms = await loop.run_in_executor(pool, parse_job, (rec, data))
                stats["pages_" + rec["src"]] += 1
                for k, f in enumerate(forms):
                    f.update(url=rec["url"], host=rec["host"], lang=rec["lang"], src=rec["src"], fidx=k)
                    writer.write(f)
                    stats["forms"] += 1
                if pages % 1000 == 0:
                    el = time.time() - t0
                    print(f"{pages} pages {el:.0f}s {pages / el:.1f}/s rate {lim.rate:.1f} throttles {lim.blocks} "
                          f"{dict(stats)} queued {[len(q) for q in queues.values()]}", flush=True)

        await asyncio.gather(*[fetcher() for _ in range(a.conc)])
    writer.close()
    pool.shutdown()
    print(f"DONE {time.time() - t0:.0f}s pages {pages} {dict(stats)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("max_pages", type=int)
    ap.add_argument("--rate", type=float, default=15)
    ap.add_argument("--max-rate", type=float, default=40)
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    asyncio.run(main(ap.parse_args()))
