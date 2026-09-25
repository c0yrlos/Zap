"""Teacher labeling: Qwen3.8-Flash-Next labels every field and the form purpose.

Usage: python teacher.py IN.jsonl OUT.jsonl [--conc 128] [--mask-ac] [--port 30020] [--limit N]
IN rows need: uid, url, ctx.title, html (with data-zap indices), fields.
"""
import argparse
import asyncio
import json
import re
import time

import aiohttp

FIELD_LABELS = ["username", "email", "current-password", "new-password", "one-time-code", "tel", "name",
                "given-name", "family-name", "organization", "street-address", "address-line2", "address-level2",
                "address-level1", "postal-code", "country", "cc-name", "cc-number", "cc-exp", "cc-exp-month",
                "cc-exp-year", "cc-csc", "bday", "search", "captcha", "other"]
FORM_LABELS = ["login", "signup", "password-change", "password-recovery", "otp", "payment", "address", "newsletter",
               "contact", "search", "other"]

SYSTEM = """You label HTML form fields for a password manager's autofill engine.

You get one web form: the page URL, the page title, and the cleaned HTML of the form (or of the page region that holds the fields). Every fillable field carries data-zap="N". Give every numbered field exactly one FIELD label, and the whole form one FORM label.

FIELD labels (what data goes INTO the field):
username - account identifier that is not strictly an email address: user name, login name, user ID, member/customer/account number used to sign in, "email or username", "email or phone", "login".
email - an email address, in any context: login "Email", signup email, newsletter, contact, checkout, "confirm email".
current-password - the user's EXISTING password or sign-in PIN/passcode: login password, "current/old password" in a change-password form, password re-entry to confirm identity.
new-password - a password being CREATED or SET: signup password, "new password", "confirm/repeat/retype password" on signup, change or reset forms.
one-time-code - one-time code: 2FA/OTP, SMS or email verification code, authenticator code, backup/recovery code, activation code (a single box or one of several digit boxes).
tel - phone/mobile number or part of one (country dialing code, area code, extension).
name - full name in a single field.
given-name - first name (also middle name).
family-name - last name / surname.
organization - company / organization / business name.
street-address - street address, address line 1, street name, house number.
address-line2 - apartment, suite, unit, floor, building, address line 2 or 3.
address-level2 - city / town / locality.
address-level1 - state / province / region / county.
postal-code - ZIP / postal code / postcode.
country - country or country/region.
cc-name - name on the payment card.
cc-number - payment card number.
cc-exp - card expiry date in one field (MM/YY).
cc-exp-month - card expiry month only.
cc-exp-year - card expiry year only.
cc-csc - card security code (CVV/CVC/CID).
bday - date of birth or one part of it (birth day/month/year).
search - site search / search query box.
captcha - CAPTCHA or anti-spam challenge answer (e.g. "what is 3+4?").
other - anything else: message/comment, subject, quantity, amount, coupon/promo code, booking dates, gender, website URL, security-question answers, IBAN/tax/ID numbers, nickname/display name on a non-login form, honeypot fields meant to stay empty, filters, sorting, etc.

FORM labels (what the whole form is for):
login - signing in to an existing account, including the "enter your email/username" first step of a multi-step sign-in.
signup - creating a new account / registration (may also ask for name, address, phone...).
password-change - setting a new password for an existing account (change-password page, or the reset-link page that asks for the new password).
password-recovery - requesting a password reset / "forgot password" / "forgot username" (asks only for an identifier).
otp - entering a one-time / verification / 2FA code.
payment - entering payment card details (checkout payment, donation by card, billing with card number).
address - shipping/billing/contact details without a card: checkout address, profile/account details, delivery info.
newsletter - subscribing an email (or phone) to a newsletter or updates, possibly with a name.
contact - sending a message: contact form, comment form, feedback, quote/enquiry, support ticket, review.
search - searching the site (search box, optionally with filters).
other - everything else: booking/availability search, calculators, filter-only forms, polls, job applications, settings, age gates, language/currency pickers, etc.

Rules:
- Decide from ALL evidence: type, name, id, autocomplete, placeholder, labels, nearby text, buttons, headings, page title and URL. Text can be in any language.
- autocomplete attributes are strong hints but can be wrong (e.g. "new-password" or "off" set only to block autofill). Follow what the field really asks for.
- A type="password" field is never username or email. Decide current-password vs new-password from the form's purpose. A masked field for a code sent by SMS/email is one-time-code.
- On a login form: a field accepting "email or username" (or "email or phone") is username; a field asking only for an email is email; a phone-only field is tel.
- If a form mixes login and signup, pick the FORM label of the action its submit button performs.
- If the numbered fields are unrelated bits of a page, use FORM "other" unless one clear purpose exists.

Output ONLY this format, no explanations:
FORM: <form label>
1: <field label>
2: <field label>
..."""

AC_RE = re.compile(r'\sautocomplete="[^"]*"')
LINE_RE = re.compile(r"^\s*(\d+)\s*[:.)-]\s*([a-z0-9\-]+)\s*$")
FORM_RE = re.compile(r"^\s*FORM\s*:\s*([a-z\-]+)\s*$", re.I)


def build_user(row, mask_ac=False):
    html = row["html"]
    if mask_ac:
        html = AC_RE.sub("", html)
    return f"URL: {row['url']}\nTitle: {row['ctx'].get('title', '')}\nHTML:\n{html}"


def parse(text, n_fields):
    form, fields = None, {}
    for line in (text or "").splitlines():
        m = FORM_RE.match(line)
        if m:
            form = m.group(1).lower()
            continue
        m = LINE_RE.match(line)
        if m:
            fields[int(m.group(1))] = m.group(2).lower()
    if form not in FORM_LABELS:
        return None
    labels = [fields.get(i) for i in range(1, n_fields + 1)]
    if any(l not in FIELD_LABELS for l in labels):
        return None
    return form, labels


async def label_one(session, url, row, args, stats):
    n = len(row["fields"])
    body = {"model": "qwen", "messages": [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": build_user(row, args.mask_ac)}],
            "temperature": 0.0, "max_tokens": 24 + 10 * n,
            "chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(3):
        try:
            async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=600)) as r:
                j = await r.json()
            msg = j["choices"][0]["message"]
            text = msg.get("content") or ""
            usage = j.get("usage", {})
            stats["prompt"] += usage.get("prompt_tokens", 0)
            stats["completion"] += usage.get("completion_tokens", 0)
            p = parse(text, n)
            if p:
                return {"uid": row["uid"], "form": p[0], "fields": p[1], "raw": text}
            stats["parse_fail"] += 1
            body["temperature"] = 0.3
        except Exception as e:  # noqa: BLE001
            stats["http_fail"] += 1
            await asyncio.sleep(2 + attempt * 3)
    return {"uid": row["uid"], "form": None, "fields": None, "raw": None}


async def main(args):
    rows = [json.loads(l) for l in open(args.inp)]
    if args.limit:
        rows = rows[:args.limit]
    done = set()
    try:
        for l in open(args.out):
            try:
                done.add(json.loads(l)["uid"])
            except json.JSONDecodeError:
                pass
    except FileNotFoundError:
        pass
    rows = [r for r in rows if r["uid"] not in done]
    print(f"{len(rows)} to label ({len(done)} already done)", flush=True)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    stats = {"prompt": 0, "completion": 0, "parse_fail": 0, "http_fail": 0, "ok": 0, "bad": 0}
    q: asyncio.Queue = asyncio.Queue()
    for r in rows:
        q.put_nowait(r)
    t0 = time.time()
    out = open(args.out, "a")

    async def worker(session):
        while True:
            try:
                row = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            res = await label_one(session, url, row, args, stats)
            stats["ok" if res["form"] else "bad"] += 1
            out.write(json.dumps(res, ensure_ascii=False) + "\n")
            n = stats["ok"] + stats["bad"]
            if n % 500 == 0:
                out.flush()
                el = time.time() - t0
                print(f"{n}/{len(rows)} {el:.0f}s {n / el:.1f} forms/s prompt {stats['prompt'] / el:.0f} tok/s "
                      f"gen {stats['completion'] / el:.0f} tok/s {stats}", flush=True)

    conn = aiohttp.TCPConnector(limit=args.conc)
    async with aiohttp.ClientSession(connector=conn) as session:
        await asyncio.gather(*[worker(session) for _ in range(args.conc)])
    out.close()
    el = time.time() - t0
    print(f"DONE {el:.0f}s {stats}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--conc", type=int, default=128)
    ap.add_argument("--mask-ac", action="store_true")
    ap.add_argument("--port", type=int, default=30020)
    ap.add_argument("--limit", type=int, default=0)
    asyncio.run(main(ap.parse_args()))
