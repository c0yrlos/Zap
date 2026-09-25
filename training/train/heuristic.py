"""Keyword/attribute heuristic baseline, representative of rule-based autofill field detection.

Honors a valid autocomplete token first (like browsers/password managers), then type, then keyword regexes
over name/id/placeholder/label/aria/title/nearby text.
"""
import re

from label.common import ac_label

RULES = [
    ("one-time-code", r"\botp\b|one.?time|verification.?code|verify.?code|2fa|totp|auth(entication)?.?code|security.?code.*(sms|email)|sms.?code|passcode"),
    ("captcha", r"captcha|security.?check|anti.?spam|what is \d+ ?[+x*-]"),
    ("cc-number", r"card.?(number|no|num)|cc.?num|credit.?card|kartennummer|numero.?(de.?)?tarjeta|numéro.?de.?carte"),
    ("cc-csc", r"\bcvv|\bcvc|\bcsc\b|\bcid\b|security.?code|card.?code|verification.?value"),
    ("cc-exp-month", r"exp.*month|month.*exp|\bexp.?mm\b"),
    ("cc-exp-year", r"exp.*year|year.*exp|\bexp.?yy"),
    ("cc-exp", r"expir|\bexp\b|mm.?/.?yy|valid.?thru"),
    ("cc-name", r"name.?on.?card|card.?holder|cardholder|cc.?name"),
    ("email", r"e.?mail|courriel|correo|\bmail\b|邮箱|メール|почта"),
    ("tel", r"phone|mobile|\btel\b|telephone|telefon|téléphone|cell|手机|電話|телефон"),
    ("username", r"user|login|log.?in|account|benutzer|usuario|utilisateur|identifiant|nickname|用户|логин"),
    ("given-name", r"first.?name|given.?name|fname|vorname|prénom|prenom|nombre\b|名"),
    ("family-name", r"last.?name|surname|family.?name|lname|nachname|apellido|nom de famille|姓"),
    ("organization", r"company|organi[sz]ation|business|firma|empresa|société"),
    ("address-line2", r"address.?(line)?.?2|apt|apartment|suite|unit\b|floor"),
    ("street-address", r"address|street|addr|straße|strasse|adresse|dirección|direccion"),
    ("address-level2", r"\bcity\b|town|ville|ciudad|stadt|\bort\b|locality"),
    ("address-level1", r"state|province|region|county|bundesland"),
    ("postal-code", r"zip|postal|post.?code|postleitzahl|\bplz\b|code postal|cep\b"),
    ("country", r"country|land\b|pays|país|pais"),
    ("bday", r"birth|\bdob\b|geburt|naissance|nacimiento"),
    ("search", r"search|suche|recherche|buscar|busca|\bq\b|keyword|検索|搜索|поиск"),
    ("name", r"\bname\b|full.?name|your.?name|\bnom\b|nombre|名前|姓名|имя"),
]
NEW_PW = r"new|confirm|repeat|retype|again|re.?enter|create|choose|verify|neu|nouveau|nuevo|wiederhol|confirmer|confirmar"


def heuristic_label(f):
    ac = ac_label(f.get("ac", ""))
    if ac:
        return ac
    t = f["type"]
    s = " ".join(str(f.get(k, "")) for k in ("name", "id", "ph", "lbl", "aria", "tip", "near")).lower()
    if t == "input password":
        return "new-password" if re.search(NEW_PW, s) else "current-password"
    if t == "input email":
        return "email"
    if t == "input search":
        return "search"
    if t == "input tel":
        return "tel"
    for lab, rx in RULES:
        if re.search(rx, s):
            return lab
    return "other"


def heuristic_form(r):
    labs = [heuristic_label(f) for f in r["fields"]]
    btn = (r["ctx"].get("btn", "") + " " + r["ctx"].get("head", "") + " " + r["ctx"].get("title", "")).lower()
    npw = sum(l in ("current-password", "new-password") for l in labs)
    if npw:
        if npw >= 2 or "new-password" in labs or re.search(r"regist|sign.?up|create|join", btn):
            return "signup"
        return "login"
    if "one-time-code" in labs:
        return "otp"
    if any(l.startswith("cc-") for l in labs):
        return "payment"
    if re.search(r"forgot|reset|recover", btn):
        return "password-recovery"
    if any(l in ("street-address", "postal-code", "address-level2") for l in labs):
        return "address"
    if labs == ["search"]:
        return "search"
    if any(f["type"] == "textarea" for f in r["fields"]):
        return "contact"
    if set(labs) <= {"email", "name", "given-name", "family-name"} and "email" in labs:
        return "newsletter"
    return "other"
