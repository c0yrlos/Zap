// Parity test: JS extractor (jsdom) vs Python extractor on saved real pages.
// usage: NODE_PATH=<dir with jsdom> node parity-test.js PARITY_DIR
const fs = require("fs");
const path = require("path");
const { JSDOM, VirtualConsole } = require("jsdom");
const vc = new VirtualConsole();
const { zapExtract } = require("./zap-extract.js");
const dir = process.argv[2];
const py = JSON.parse(fs.readFileSync(path.join(dir, process.argv[3] || "py.json"), "utf8"));
let pages = 0, samePages = 0, forms = 0, sameForms = 0, pyForms = 0;
const diffs = [];
for (const p of py) {
  const html = fs.readFileSync(path.join(dir, p.file), "utf8");
  const dom = new JSDOM(html, { url: p.url, virtualConsole: vc });
  const js = zapExtract(dom.window.document, p.url).map((f) => f.text);
  pages++; pyForms += p.texts.length; forms += js.length;
  const pySet = new Set(p.texts);
  let same = 0;
  for (const t of js) if (pySet.has(t)) same++;
  sameForms += same;
  if (same === p.texts.length && js.length === p.texts.length) samePages++;
  else if (diffs.length < 12) {
    const a = p.texts.find((t) => !js.includes(t)) || "", b = js.find((t) => !pySet.has(t)) || "";
    let i = 0; while (i < Math.min(a.length, b.length) && a[i] === b[i]) i++;
    diffs.push({ file: p.file, py: p.texts.length, js: js.length, at: i, pyText: a.slice(Math.max(0, i - 60), i + 100), jsText: b.slice(Math.max(0, i - 60), i + 100) });
  }
  dom.window.close();
}
console.log(JSON.stringify({ pages, samePages, pyForms, jsForms: forms, identicalForms: sameForms }, null, 1));
for (const d of diffs) console.log(JSON.stringify(d));
