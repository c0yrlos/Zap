"""Zap inference helper: classify every fillable field of a web page (and each form's purpose).

    from zap_infer import Zap
    zap = Zap.from_pretrained("ProCreations/Zap")          # or a local directory
    for form in zap.classify_html(html, url):
        print(form["form"], [(f["label"], round(f["score"], 3)) for f in form["fields"]])

In a browser extension, run zap-extract.js on the live DOM and feed each form's `ctx`/`fields` to the model
through the same windowing (see README); `Zap.classify_forms` accepts the same dicts.
"""
from __future__ import annotations

import torch

from zap_extract import extract_page, serialize_ctx, serialize_field

MAX_LEN = 512


def windows(tok, ctx, fields, max_len=MAX_LEN):
    """[CLS] ctx + as many whole fields as fit + [SEP]; returns [(input_ids, field_positions, field_indices)]."""
    ctx_ids = tok(serialize_ctx(ctx), add_special_tokens=False)["input_ids"][:160]
    f_ids = [tok(serialize_field(f), add_special_tokens=False)["input_ids"][:120] for f in fields]
    out, cur, cur_idx, used = [], [], [], 0
    budget = max_len - 2 - len(ctx_ids)
    for i, ids in enumerate(f_ids):
        if cur and used + len(ids) > budget:
            out.append((cur, cur_idx))
            cur, cur_idx, used = [], [], 0
        cur.append(ids)
        cur_idx.append(i)
        used += len(ids)
    if cur or not out:
        out.append((cur, cur_idx))
    res = []
    for chunk, idx in out:
        ids, pos = [tok.cls_token_id] + ctx_ids, []
        for f in chunk:
            pos.append(len(ids))
            ids += f
        ids.append(tok.sep_token_id)
        res.append((ids, pos, idx))
    return res


class Zap:
    def __init__(self, model, tok, device="cpu"):
        self.model, self.tok, self.device = model.eval().to(device), tok, device
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        self.form_ids = [i for i, l in enumerate(labels) if l.startswith("form:")]
        self.field_ids = [i for i, l in enumerate(labels) if l.startswith("field:")]
        self.form_names = [labels[i][5:] for i in self.form_ids]
        self.field_names = [labels[i][6:] for i in self.field_ids]

    @classmethod
    def from_pretrained(cls, path="ProCreations/Zap", device="cpu", dtype=torch.float32):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        model = AutoModelForTokenClassification.from_pretrained(path, dtype=dtype)
        return cls(model, AutoTokenizer.from_pretrained(path), device)

    @torch.no_grad()
    def classify_forms(self, forms):
        """forms: [{"ctx": {...}, "fields": [{...}, ...]}] as produced by zap_extract / zap-extract.js."""
        results = []
        for form in forms:
            wins = windows(self.tok, form["ctx"], form["fields"])
            n = max(len(w[0]) for w in wins)
            ids = torch.tensor([w[0] + [self.tok.pad_token_id] * (n - len(w[0])) for w in wins], device=self.device)
            logits = self.model(input_ids=ids, attention_mask=(ids != self.tok.pad_token_id).long()).logits.float()
            form_p = torch.softmax(logits[:, 0, self.form_ids].mean(0), -1)
            fields = [None] * len(form["fields"])
            for b, (_, pos, idx) in enumerate(wins):
                for p, k in zip(pos, idx):
                    pr = torch.softmax(logits[b, p, self.field_ids], -1)
                    top = int(pr.argmax())
                    fields[k] = {"label": self.field_names[top], "score": float(pr[top]),
                                 "probs": {self.field_names[j]: float(pr[j]) for j in pr.argsort(descending=True)[:3].tolist()}}
            top = int(form_p.argmax())
            results.append({"form": self.form_names[top], "form_score": float(form_p[top]), "fields": fields})
        return results

    def classify_html(self, html, url):
        forms = extract_page(html, url, want_teacher=False)
        out = self.classify_forms(forms)
        for f, r in zip(forms, out):
            r["kind"] = f["kind"]
            for fld, res in zip(f["fields"], r["fields"]):
                res["name"], res["id"], res["type"] = fld["name"], fld["id"], fld["type"]
        return out


if __name__ == "__main__":
    import json
    import sys
    import urllib.request
    zap = Zap.from_pretrained(sys.argv[2] if len(sys.argv) > 2 else "ProCreations/Zap")
    url = sys.argv[1]
    html = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})).read().decode("utf-8", "replace")
    print(json.dumps(zap.classify_html(html, url), indent=1, ensure_ascii=False))
