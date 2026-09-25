"""Stage A: sample CDX index blocks of a Common Crawl crawl and keep form-likely URLs.

Usage: python cc_candidates.py OUT.jsonl NUM_BLOCKS [SEED]
"""
import asyncio
import gzip
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import aiohttp

CRAWL = "CC-MAIN-2026-39"
BASE = "https://data.commoncrawl.org/"
IDX = f"{BASE}cc-index/collections/{CRAWL}/indexes/"

KW = re.compile(
    r"log-?_?in|sign-?_?in|signon|logon|auth|sso|account|register|registration|sign-?_?up|join|create-?_?account|"
    r"passw|passwd|forgot|reset|recover|checkout|cart|basket|billing|payment|subscribe|newsletter|contact|profile|"
    r"member|wp-login|/user|customer|my-?account|anmelden|registrier|konto|passwort|connexion|inscription|compte|"
    r"mot-de-passe|iniciar|sesion|registro|cuenta|contrase|entrar|cadastro|conta|senha|accedi|registrati|accesso|"
    r"inloggen|registreren|wachtwoord|logowanie|rejestracja|zaloguj|haslo|giris|kayit|uye|sifre|dang-nhap|dang-ky|"
    r"masuk|daftar|vhod|voiti|registraci|parol|2fa|verify|verification|otp|mfa|shipping|address|booking|reserv|"
    r"quote|apply|enquiry|inquiry|order|signin|login|kirjaudu|logga|tilmeld|registr|prihlas|belepes|autentic|"
    r"%e7%99%bb|%e6%b3%a8%e5%86%8c|%e3%83%ad%e3%82%b0|%d0%b2%d1%85%d0%be%d0%b4|%eb%a1%9c%ea%b7%b8")
HTML_MIMES = ("text/html", "application/xhtml+xml")


async def fetch(session, sem, shard, off, length, tries=6):
    url = IDX + shard
    for t in range(tries):
        try:
            async with sem:
                async with session.get(url, headers={"Range": f"bytes={off}-{off + length - 1}"},
                                       timeout=aiohttp.ClientTimeout(total=120)) as r:
                    if r.status in (200, 206):
                        return await r.read()
                    if r.status in (429, 503, 500, 502, 504):
                        await asyncio.sleep(2 ** t + random.random())
                        continue
                    return None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            await asyncio.sleep(2 ** t + random.random())
    return None


async def main(out_path, n_blocks, seed):
    rng = random.Random(seed)
    async with aiohttp.ClientSession() as s:
        cache = os.path.join(os.path.dirname(os.path.abspath(out_path)), "cluster.idx")
        for attempt in range(8):
            if os.path.exists(cache):
                break
            async with s.get(IDX + "cluster.idx") as r:
                if r.status == 200:
                    body = await r.read()
                    if len(body) > 10_000_000:
                        open(cache, "wb").write(body)
                        break
                print(f"cluster.idx status {r.status}, retrying", flush=True)
            await asyncio.sleep(5 * (attempt + 1))
        idx = open(cache).read().splitlines()
        blocks = []
        for line in idx:
            parts = line.split("\t")
            if len(parts) >= 4:
                blocks.append((parts[1], int(parts[2]), int(parts[3])))
        print(f"{len(blocks)} blocks in index", flush=True)
        pick = rng.sample(blocks, n_blocks)
        sem = asyncio.Semaphore(48)
        per_host_kw, per_host_rand = defaultdict(int), defaultdict(int)
        stats = Counter()
        t0 = time.time()
        with open(out_path, "w") as out:
            for i in range(0, len(pick), 480):
                chunk = pick[i:i + 480]
                datas = await asyncio.gather(*[fetch(s, sem, *b) for b in chunk])
                for data in datas:
                    if not data:
                        stats["block_fail"] += 1
                        continue
                    try:
                        text = gzip.decompress(data).decode("utf-8", "replace")
                    except OSError:
                        stats["gz_fail"] += 1
                        continue
                    for line in text.splitlines():
                        sp = line.find(" {")
                        if sp < 0:
                            continue
                        surt = line[:line.find(" ")]
                        try:
                            j = json.loads(line[sp + 1:])
                        except json.JSONDecodeError:
                            continue
                        stats["records"] += 1
                        if j.get("status") != "200" or j.get("mime-detected", j.get("mime")) not in HTML_MIMES:
                            continue
                        stats["html"] += 1
                        path = surt[surt.find(")") + 1:].lower()
                        host = surt[:surt.find(")")]
                        rec = {"url": j["url"], "filename": j["filename"], "offset": int(j["offset"]),
                               "length": int(j["length"]), "lang": j.get("languages", ""), "host": host}
                        if KW.search(path):
                            if per_host_kw[host] < 6:
                                per_host_kw[host] += 1
                                rec["src"] = "kw"
                                out.write(json.dumps(rec) + "\n")
                                stats["kw"] += 1
                        elif rng.random() < 1 / 60 and per_host_rand[host] < 2:
                            per_host_rand[host] += 1
                            rec["src"] = "rand"
                            out.write(json.dumps(rec) + "\n")
                            stats["rand"] += 1
                el = time.time() - t0
                print(f"{i + len(chunk)}/{len(pick)} blocks {el:.0f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1234))
