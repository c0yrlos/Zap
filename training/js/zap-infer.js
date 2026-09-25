// Zap inference in JavaScript (browser extension / Node) with transformers.js.
//   import * as transformers from "@huggingface/transformers";
//   const zap = await ZapModel.load(transformers, "ProCreations/Zap");
//   const results = await zap.classify(Zap.zapExtract(document, location.href));
// Mirrors zap_infer.py: [CLS] + form context + as many whole fields as fit in 512 tokens + [SEP] per window;
// form = mean of [CLS] form logits over windows, each field = its [FLD] token restricted to field labels.
(function (global) {
  "use strict";
  const MAX_LEN = 512;
  const extract = () => (global.Zap || require("./zap-extract.js"));

  class ZapModel {
    constructor(tf, tok, model) {
      this.Tensor = tf.Tensor;
      this.tok = tok;
      this.model = model;
      const id2label = model.config.id2label;
      this.labels = Object.keys(id2label).sort((a, b) => a - b).map((k) => id2label[k]);
      this.formIdx = this.labels.map((l, i) => (l.startsWith("form:") ? i : -1)).filter((i) => i >= 0);
      this.fieldIdx = this.labels.map((l, i) => (l.startsWith("field:") ? i : -1)).filter((i) => i >= 0);
    }
    static async load(tf, path = "ProCreations/Zap", opts = {}) {
      return new ZapModel(tf, await tf.AutoTokenizer.from_pretrained(path),
        await tf.AutoModelForTokenClassification.from_pretrained(path, { dtype: "fp32", ...opts }));
    }
    ids(text) {
      return Array.from(this.tok.encode(text, { add_special_tokens: false }));
    }
    windows(form) {
      const { serializeCtx, serializeField } = extract();
      const ctx = this.ids(serializeCtx(form.ctx)).slice(0, 160);
      const fields = form.fields.map((f) => this.ids(serializeField(f)).slice(0, 120));
      const cls = this.tok.cls_token_id ?? this.tok.model.tokens_to_ids.get("[CLS]");
      const sep = this.tok.sep_token_id ?? this.tok.model.tokens_to_ids.get("[SEP]");
      const budget = MAX_LEN - 2 - ctx.length;
      const groups = [];
      let cur = [], used = 0;
      fields.forEach((f, i) => {
        if (cur.length && used + f.length > budget) { groups.push(cur); cur = []; used = 0; }
        cur.push(i); used += f.length;
      });
      if (cur.length || !groups.length) groups.push(cur);
      return groups.map((idx) => {
        const ids = [cls, ...ctx], pos = [];
        for (const i of idx) { pos.push(ids.length); ids.push(...fields[i]); }
        ids.push(sep);
        return { ids, pos, idx };
      });
    }
    softmax(row, idx) {
      const v = idx.map((i) => row[i]);
      const m = Math.max(...v);
      const e = v.map((x) => Math.exp(x - m));
      const s = e.reduce((a, b) => a + b, 0);
      return e.map((x) => x / s);
    }
    async classify(forms) {
      const Tensor = this.Tensor;
      const out = [];
      for (const form of forms) {
        const wins = this.windows(form);
        const n = Math.max(...wins.map((w) => w.ids.length));
        const B = wins.length, L = this.labels.length;
        const ids = new BigInt64Array(B * n), mask = new BigInt64Array(B * n);
        wins.forEach((w, b) => w.ids.forEach((t, j) => { ids[b * n + j] = BigInt(t); mask[b * n + j] = 1n; }));
        const { logits } = await this.model({ input_ids: new Tensor("int64", ids, [B, n]), attention_mask: new Tensor("int64", mask, [B, n]) });
        const data = logits.data;
        const row = (b, p) => data.subarray((b * n + p) * L, (b * n + p + 1) * L);
        const formLogits = new Array(this.formIdx.length).fill(0);
        const fields = new Array(form.fields.length);
        wins.forEach((w, b) => {
          const r0 = row(b, 0);
          this.formIdx.forEach((li, k) => { formLogits[k] += r0[li] / B; });
          w.pos.forEach((p, k) => {
            const pr = this.softmax(row(b, p), this.fieldIdx);
            const top = pr.indexOf(Math.max(...pr));
            fields[w.idx[k]] = { label: this.labels[this.fieldIdx[top]].slice(6), score: pr[top], element: form.elements && form.elements[w.idx[k]] };
          });
        });
        const fp = this.softmax(formLogits, formLogits.map((_, i) => i));
        const ft = fp.indexOf(Math.max(...fp));
        out.push({ form: this.labels[this.formIdx[ft]].slice(5), formScore: fp[ft], fields });
      }
      return out;
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { ZapModel };
  else global.ZapModel = ZapModel;
})(typeof globalThis !== "undefined" ? globalThis : this);
