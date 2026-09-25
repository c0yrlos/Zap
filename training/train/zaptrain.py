"""Zap training: tokenizer -> MLM pretraining -> token-classification fine-tuning -> evaluation.

python train/zaptrain.py tokenizer DATA_DIR OUT_DIR
python train/zaptrain.py mlm DATA_DIR OUT_DIR [--epochs 2]
python train/zaptrain.py ft DATA_DIR OUT_DIR --init MLM_DIR [--epochs 4]
python train/zaptrain.py eval DATA_DIR MODEL_DIR --split test
"""
import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, "/job/work")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.zapdata import (FIELD_LABELS, FORM_LABELS, ID2LABEL, LABEL2ID, MAX_LEN, N_FORM, augment,  # noqa: E402
                           train_tokenizer, windows)

DEV = os.environ.get("ZAP_DEVICE", "cuda")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f]


# ------------------------------------------------------------------ model

def make_model(vocab_size, num_labels=None):
    from transformers import BertConfig, BertForMaskedLM, BertForTokenClassification
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=384, num_hidden_layers=8, num_attention_heads=6,
                     intermediate_size=1536, max_position_embeddings=MAX_LEN, type_vocab_size=1,
                     hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, pad_token_id=0)
    if num_labels is None:
        return BertForMaskedLM(cfg)
    cfg.num_labels = num_labels
    cfg.id2label = dict(enumerate(ID2LABEL))
    cfg.label2id = LABEL2ID
    return BertForTokenClassification(cfg)


class LengthGroupedSampler(Sampler):
    def __init__(self, lengths, batch_size, seed=0, max_tokens=None):
        self.lengths, self.bs, self.seed, self.epoch = lengths, batch_size, seed, 0
        self.max_tokens = max_tokens

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        mega = self.bs * 64
        batches = []
        for i in range(0, len(idx), mega):
            chunk = sorted(idx[i:i + mega], key=lambda j: self.lengths[j])
            b = []
            for j in chunk:
                b.append(j)
                longest = max(self.lengths[k] for k in b)
                if len(b) >= self.bs or (self.max_tokens and longest * len(b) >= self.max_tokens):
                    batches.append(b)
                    b = []
            if b:
                batches.append(b)
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)


def pad(seqs, value):
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs])


# ------------------------------------------------------------------ MLM

class MLMData(Dataset):
    def __init__(self, tok, rows):
        self.items = []
        for r in rows:
            for ids, _, _ in windows(tok, r["ctx"], r["fields"]):
                self.items.append(ids)
        self.lengths = [len(x) for x in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def mlm_collate(tok, special_ids):
    vocab = len(tok)

    def fn(batch):
        ids = pad(batch, tok.pad_token_id)
        labels = ids.clone()
        maskable = ~torch.isin(ids, special_ids)
        prob = torch.full(ids.shape, 0.15)
        sel = (torch.bernoulli(prob).bool()) & maskable
        labels[~sel] = -100
        r = torch.rand(ids.shape)
        ids = ids.clone()
        ids[sel & (r < 0.8)] = tok.mask_token_id
        rnd = sel & (r >= 0.8) & (r < 0.9)
        ids[rnd] = torch.randint(len(special_ids), vocab, (int(rnd.sum()),))
        return ids, (ids != tok.pad_token_id).long(), labels
    return fn


def run_mlm(a):
    from transformers import AutoTokenizer as BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(os.path.join(a.data, "tokenizer"))
    rows = read_jsonl(os.path.join(a.data, "mlm.jsonl.gz"))
    if a.limit:
        rows = rows[:a.limit]
    log(f"MLM rows {len(rows)}")
    ds = MLMData(tok, rows)
    log(f"MLM windows {len(ds)}, tokens {sum(ds.lengths)}")
    from zap.extract import SPECIAL_TOKENS
    special = torch.tensor(sorted(set(tok.all_special_ids) | set(tok.convert_tokens_to_ids(SPECIAL_TOKENS))))
    model = make_model(len(tok)).to(DEV)
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    sampler = LengthGroupedSampler(ds.lengths, a.bs, max_tokens=a.max_tokens)
    dl = DataLoader(ds, batch_sampler=sampler, collate_fn=mlm_collate(tok, special), num_workers=4)
    steps = a.epochs * len(dl)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=DEV == "cuda")
    sched = cosine(opt, int(0.04 * steps), steps)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        tot = 0.0
        for ids, att, labels in dl:
            ids, att, labels = ids.to(DEV), att.to(DEV), labels.to(DEV)
            with torch.autocast("cuda" if DEV == "cuda" else "cpu", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tot += loss.item()
            if a.max_steps and step >= a.max_steps:
                break
            if step % 200 == 0:
                log(f"mlm ep {ep} step {step}/{steps} loss {tot / 200:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
                tot = 0.0
        model.save_pretrained(a.out)
        tok.save_pretrained(a.out)
    log("MLM done")


def cosine(opt, warmup, total):
    def f(s):
        if s < warmup:
            return s / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))) * 0.95 + 0.05
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# ------------------------------------------------------------------ fine-tuning

class FTData(Dataset):
    def __init__(self, tok, rows, train):
        self.tok, self.rows, self.train = tok, rows, train
        self.lengths = [min(MAX_LEN, 40 + 30 * len(r["fields"])) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ctx, fields = r["ctx"], r["fields"]
        if self.train:
            ctx, fields = augment(ctx, fields, random.Random())
        out = []
        for ids, pos, idx in windows(self.tok, ctx, fields):
            lab = [-100] * len(ids)
            lab[0] = LABEL2ID["form:" + r["form_label"]]
            for p, k in zip(pos, idx):
                lab[p] = LABEL2ID["field:" + r["field_labels"][k]]
            out.append((ids, lab))
        return out


def ft_collate(pad_id):
    def fn(batch):
        items = [w for ex in batch for w in ex]
        ids = pad([x[0] for x in items], pad_id)
        lab = pad([x[1] for x in items], -100)
        return ids, (ids != pad_id).long(), lab
    return fn


def split_loss(logits, lab, smooth):
    """Cross-entropy over form classes at [CLS] positions and over field classes at [FLD] positions."""
    fm = (lab >= 0) & (lab < N_FORM)
    dm = lab >= N_FORM
    l1 = F.cross_entropy(logits[fm][:, :N_FORM], lab[fm], reduction="sum", label_smoothing=smooth)
    l2 = F.cross_entropy(logits[dm][:, N_FORM:], lab[dm] - N_FORM, reduction="sum", label_smoothing=smooth)
    return (l1 + l2) / max(1, int(fm.sum() + dm.sum()))


def masked_logits(logits, labels):
    """Restrict [CLS] positions to form labels and [FLD] positions to field labels."""
    is_form = labels < N_FORM
    neg = torch.finfo(logits.dtype).min
    lg = logits.clone()
    lg[..., N_FORM:] = torch.where(is_form.unsqueeze(-1), neg, lg[..., N_FORM:])
    lg[..., :N_FORM] = torch.where(is_form.unsqueeze(-1), lg[..., :N_FORM], neg)
    return lg


def run_ft(a):
    from transformers import AutoTokenizer as BertTokenizerFast, BertForTokenClassification
    tok = BertTokenizerFast.from_pretrained(os.path.join(a.data, "tokenizer"))
    train_rows = read_jsonl(os.path.join(a.data, "train.jsonl"))
    val_rows = read_jsonl(os.path.join(a.data, "val.jsonl"))
    if a.limit:
        train_rows, val_rows = train_rows[:a.limit], val_rows[:a.limit // 5]
    if a.oversample > 1:
        rare_f = {"street-address", "address-line2", "address-level2", "address-level1", "postal-code", "country",
                  "cc-name", "cc-number", "cc-exp", "cc-exp-month", "cc-exp-year", "cc-csc", "one-time-code", "bday"}
        rare_form = {"payment", "otp", "address", "password-change", "password-recovery"}
        extra = [r for r in train_rows if r["form_label"] in rare_form or rare_f & set(r["field_labels"])]
        train_rows = train_rows + extra * (a.oversample - 1)
        log(f"oversampled {len(extra)} rare-class rows x{a.oversample}")
    log(f"train {len(train_rows)} val {len(val_rows)}")
    if a.init:
        model = BertForTokenClassification.from_pretrained(
            a.init, num_labels=len(ID2LABEL), id2label=dict(enumerate(ID2LABEL)), label2id=LABEL2ID)
    else:
        model = make_model(len(tok), len(ID2LABEL))
    model.to(DEV)
    ds = FTData(tok, train_rows, train=True)
    sampler = LengthGroupedSampler(ds.lengths, a.bs)
    dl = DataLoader(ds, batch_sampler=sampler, collate_fn=ft_collate(tok.pad_token_id), num_workers=8,
                    persistent_workers=True)
    steps = a.epochs * len(dl)
    no_decay = ["bias", "LayerNorm.weight"]
    groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.98), fused=DEV == "cuda")
    sched = cosine(opt, int(0.05 * steps), steps)
    step, t0, best = 0, time.time(), -1.0
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for ids, att, lab in dl:
            ids, att, lab = ids.to(DEV), att.to(DEV), lab.to(DEV)
            with torch.autocast("cuda" if DEV == "cuda" else "cpu", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = split_loss(logits.float(), lab, a.smooth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tot += loss.item()
            if a.max_steps and step >= a.max_steps:
                log(f"ft smoke stop at step {step} loss {loss.item():.4f}")
                break
            if step % 200 == 0:
                log(f"ft ep {ep} step {step}/{steps} loss {tot / 200:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
                tot = 0.0
        m = evaluate(model, tok, val_rows)
        score = m["field_macro_f1"] + m["form_acc"]
        log(f"epoch {ep} val: field_acc {m['field_acc']:.4f} field_macro_f1 {m['field_macro_f1']:.4f} "
            f"form_acc {m['form_acc']:.4f} pw_f1 {m['password_f1']:.4f} cur_vs_new {m['cur_vs_new_acc']:.4f}")
        if score > best:
            best = score
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)
            json.dump({"epoch": ep, **m}, open(os.path.join(a.out, "val_metrics.json"), "w"), indent=1)
            log("saved best")
    log("FT done")


# ------------------------------------------------------------------ inference + evaluation

@torch.no_grad()
def predict(model, tok, rows, bs=256, mask_ac=None):
    """rows: [{ctx, fields}] -> [(form_label, [field_labels], field_probs)] ; mask_ac: set of (row_i, field_i) to blank."""
    model.eval()
    items = []
    for i, r in enumerate(rows):
        fields = r["fields"]
        if mask_ac:
            fields = [dict(f, ac="") if (i, k) in mask_ac else f for k, f in enumerate(fields)]
        for ids, pos, idx in windows(tok, r["ctx"], fields):
            items.append((i, ids, pos, idx))
    form_logits = [torch.zeros(N_FORM) for _ in rows]
    field_logits = [[None] * len(r["fields"]) for r in rows]
    order = sorted(range(len(items)), key=lambda j: len(items[j][1]))
    for s in range(0, len(order), bs):
        chunk = [items[j] for j in order[s:s + bs]]
        ids = pad([c[1] for c in chunk], tok.pad_token_id).to(DEV)
        att = (ids != tok.pad_token_id).long()
        with torch.autocast("cuda" if DEV == "cuda" else "cpu", dtype=torch.bfloat16):
            lg = model(input_ids=ids, attention_mask=att).logits.float().cpu()
        for b, (i, _, pos, idx) in enumerate(chunk):
            form_logits[i] += lg[b, 0, :N_FORM]
            for p, k in zip(pos, idx):
                field_logits[i][k] = lg[b, p, N_FORM:]
    out = []
    for i, r in enumerate(rows):
        fp = [torch.softmax(x, -1) for x in field_logits[i]]
        out.append((FORM_LABELS[int(form_logits[i].argmax())], [FIELD_LABELS[int(p.argmax())] for p in fp], fp))
    return out


def prf(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return p, r, 2 * p * r / max(1e-9, p + r)


def evaluate(model, tok, rows, mask_ac=None, preds=None):
    preds = preds or predict(model, tok, rows, mask_ac=mask_ac)
    ok = tot = fok = 0
    conf = Counter()
    for r, (fl, fls, _) in zip(rows, preds):
        fok += fl == r["form_label"]
        for g, p in zip(r["field_labels"], fls):
            ok += g == p
            tot += 1
            conf[(g, p)] += 1
    f1s = {}
    for c in FIELD_LABELS:
        tp = conf[(c, c)]
        fp = sum(v for (g, p), v in conf.items() if p == c and g != c)
        fn = sum(v for (g, p), v in conf.items() if g == c and p != c)
        if tp + fn > 0:
            f1s[c] = prf(tp, fp, fn)
    form_conf = Counter((r["form_label"], p[0]) for r, p in zip(rows, preds))
    form_f1 = {}
    for c in FORM_LABELS:
        tp = form_conf[(c, c)]
        fp = sum(v for (g, p), v in form_conf.items() if p == c and g != c)
        fn = sum(v for (g, p), v in form_conf.items() if g == c and p != c)
        if tp + fn > 0:
            form_f1[c] = prf(tp, fp, fn)
    PW = {"current-password", "new-password"}
    tp = sum(v for (g, p), v in conf.items() if g in PW and p in PW)
    fp = sum(v for (g, p), v in conf.items() if g not in PW and p in PW)
    fn = sum(v for (g, p), v in conf.items() if g in PW and p not in PW)
    pw = prf(tp, fp, fn)
    cvn = sum(v for (g, p), v in conf.items() if g in PW and p == g) / max(1, sum(v for (g, p), v in conf.items() if g in PW))
    ID = {"username", "email"}
    itp = sum(v for (g, p), v in conf.items() if g in ID and p in ID)
    ifp = sum(v for (g, p), v in conf.items() if g not in ID and p in ID)
    ifn = sum(v for (g, p), v in conf.items() if g in ID and p not in ID)
    return {"n_forms": len(rows), "n_fields": tot, "field_acc": ok / max(1, tot),
            "field_macro_f1": sum(v[2] for v in f1s.values()) / max(1, len(f1s)),
            "form_acc": fok / max(1, len(rows)),
            "form_macro_f1": sum(v[2] for v in form_f1.values()) / max(1, len(form_f1)),
            "password_precision": pw[0], "password_recall": pw[1], "password_f1": pw[2], "cur_vs_new_acc": cvn,
            "identifier_f1": prf(itp, ifp, ifn)[2],
            "per_field": {c: {"p": v[0], "r": v[1], "f1": v[2], "n": sum(n for (g, _), n in conf.items() if g == c)}
                          for c, v in f1s.items()},
            "per_form": {c: {"p": v[0], "r": v[1], "f1": v[2], "n": sum(n for (g, _), n in form_conf.items() if g == c)}
                         for c, v in form_f1.items()},
            "top_confusions": [[g, p, n] for (g, p), n in conf.most_common(60) if g != p][:25]}


def run_eval(a):
    from transformers import AutoTokenizer as BertTokenizerFast, BertForTokenClassification
    from label.common import ac_label
    from train.heuristic import heuristic_form, heuristic_label
    tok = BertTokenizerFast.from_pretrained(a.model)
    model = BertForTokenClassification.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(DEV)
    rows = read_jsonl(os.path.join(a.data, f"{a.split}.jsonl"))
    if a.limit:
        rows = rows[:a.limit]
    res = {"split": a.split, "dtype": a.dtype}
    t0 = time.time()
    preds = predict(model, tok, rows)
    res["forms_per_s_gpu"] = len(rows) / (time.time() - t0)
    res["model"] = evaluate(model, tok, rows, preds=preds)
    for name, keep in (("real", lambda r: not r["host"].startswith("synth,")), ("synthetic", lambda r: r["host"].startswith("synth,"))):
        sub = [(r, p) for r, p in zip(rows, preds) if keep(r)]
        if sub:
            res[f"model_{name}"] = evaluate(None, None, [r for r, _ in sub], preds=[p for _, p in sub])
    # Baseline: keyword heuristic of the kind password managers ship.
    real = [r for r in rows if not r["host"].startswith("synth,")]
    hpreds = [(heuristic_form(r), [heuristic_label(f) for f in r["fields"]], None) for r in real]
    res["heuristic_baseline_real"] = evaluate(None, None, real, preds=hpreds)
    # Developer-autocomplete check: fields whose valid autocomplete token agrees with the teacher label.
    # The token is REMOVED from the model input, so the model must infer the class from everything else.
    mask, gold = set(), {}
    for i, r in enumerate(rows):
        if r["host"].startswith("synth,"):
            continue
        for k, (f, g) in enumerate(zip(r["fields"], r["field_labels"])):
            acl = ac_label(f["ac"])
            if acl and acl == g:
                mask.add((i, k))
                gold[(i, k)] = g
    mpreds = predict(model, tok, rows, mask_ac=mask)
    hits = Counter()
    for (i, k), g in gold.items():
        hits[g, mpreds[i][1][k] == g] += 1
    res["autocomplete_masked"] = {
        "n_fields": len(gold), "acc": sum(v for (g, ok), v in hits.items() if ok) / max(1, len(gold)),
        "per_class": {g: f"{hits[g, True]}/{hits[g, True] + hits[g, False]}" for g in sorted({g for g, _ in hits})}}
    # same fields, heuristic without autocomplete
    hh = Counter()
    for (i, k), g in gold.items():
        hh[heuristic_label(dict(rows[i]["fields"][k], ac="")) == g] += 1
    res["autocomplete_masked"]["heuristic_acc"] = hh[True] / max(1, len(gold))
    out = os.path.join(a.model, f"eval_{a.split}_{a.dtype}.json")
    json.dump(res, open(out, "w"), indent=1)
    m = res["model"]
    log(f"{a.split} [{a.dtype}] forms {m['n_forms']} fields {m['n_fields']} field_acc {m['field_acc']:.4f} "
        f"macroF1 {m['field_macro_f1']:.4f} form_acc {m['form_acc']:.4f} pw_f1 {m['password_f1']:.4f} "
        f"cur_vs_new {m['cur_vs_new_acc']:.4f} id_f1 {m['identifier_f1']:.4f} | ac-masked {res['autocomplete_masked']['acc']:.4f} "
        f"(heuristic {res['autocomplete_masked']['heuristic_acc']:.4f}) | heuristic(real) field_acc {res['heuristic_baseline_real']['field_acc']:.4f}")
    brief = ("n_forms", "n_fields", "field_acc", "field_macro_f1", "form_acc", "form_macro_f1", "password_precision",
             "password_recall", "password_f1", "cur_vs_new_acc", "identifier_f1")
    for k in ("model_real", "model_synthetic", "heuristic_baseline_real"):
        if k in res:
            print(k, json.dumps({x: round(res[k][x], 4) for x in brief}))
    print("autocomplete_masked", json.dumps(res["autocomplete_masked"]))
    print(json.dumps({k: m[k] for k in ("per_field", "per_form", "top_confusions")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tokenizer", "mlm", "ft", "eval"])
    ap.add_argument("data")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--init")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--split", default="test")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--oversample", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.mode == "tokenizer":
        rows = read_jsonl(os.path.join(a.data, "mlm.jsonl.gz"))
        from zap.extract import serialize
        texts = (serialize(r["ctx"], r["fields"]) for r in rows)
        tok = train_tokenizer(texts, os.path.join(a.data, "tokenizer"))
        log("vocab", len(tok), tok.tokenize(serialize(rows[0]["ctx"], rows[0]["fields"]))[:60])
    elif a.mode == "mlm":
        run_mlm(a)
    elif a.mode == "ft":
        run_ft(a)
    else:
        a.model = a.model or a.out
        run_eval(a)
