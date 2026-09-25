// End-to-end JS inference (jsdom + zap-extract.js + zap-infer.js + transformers.js/onnxruntime-node)
// usage: node infer-parity-test.mjs MODEL_DIR PARITY_DIR OUT.json
import fs from "fs";
import path from "path";
import { createRequire } from "module";
const require = createRequire(import.meta.url);
const tf = require("@huggingface/transformers");
const { JSDOM, VirtualConsole } = require("jsdom");
const { zapExtract } = require("./zap-extract.js");
const { ZapModel } = require("./zap-infer.js");
const [modelDir, dir, outFile] = process.argv.slice(2);
tf.env.allowRemoteModels = false;
tf.env.localModelPath = path.dirname(path.resolve(modelDir)) + "/";
const zap = await ZapModel.load(tf, path.basename(modelDir));
const pages = JSON.parse(fs.readFileSync(path.join(dir, "py.json"), "utf8")).slice(0, Number(process.env.N || 150));
const vc = new VirtualConsole();
const out = [];
const t0 = Date.now();
let nf = 0;
for (const p of pages) {
  const dom = new JSDOM(fs.readFileSync(path.join(dir, p.file), "utf8"), { url: p.url, virtualConsole: vc });
  const forms = zapExtract(dom.window.document, p.url);
  const res = await zap.classify(forms);
  nf += forms.length;
  out.push({ file: p.file, forms: res.map((r) => ({ form: r.form, fields: r.fields.map((f) => f.label) })) });
  dom.window.close();
}
console.log(`classified ${nf} forms on ${pages.length} pages in ${Date.now() - t0} ms`);
fs.writeFileSync(outFile, JSON.stringify(out));
