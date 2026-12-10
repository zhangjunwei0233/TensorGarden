#!/usr/bin/env node
/**
 * Streaming line-delimited JSON TeX -> pure-SVG <path> converter using MathJax (fontCache: "none").
 * Each input line: {"tex": "...", "display": false}
 * Each output line: {"viewBox": [vx, vy, vw, vh], "inner": "..."}
 */
import readline from "node:readline";
import { mathjax } from "mathjax-full/js/mathjax.js";
import { TeX } from "mathjax-full/js/input/tex.js";
import { SVG } from "mathjax-full/js/output/svg.js";
import { liteAdaptor } from "mathjax-full/js/adaptors/liteAdaptor.js";
import { RegisterHTMLHandler } from "mathjax-full/js/handlers/html.js";
import { AllPackages } from "mathjax-full/js/input/tex/AllPackages.js";

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);

const texInput = new TeX({ packages: AllPackages });
const svgOutput = new SVG({ fontCache: "none" });
const doc = mathjax.document("", { InputJax: texInput, OutputJax: svgOutput });

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const { tex, display = false } = JSON.parse(trimmed);
    const node = doc.convert(tex, { display });
    const svgHtml = adaptor.innerHTML(node);
    const vbMatch = svgHtml.match(/viewBox="([^"]+)"/);
    const viewBox = vbMatch ? vbMatch[1].split(/\s+/).map(Number) : [0, -700, 1000, 900];
    const innerMatch = svgHtml.match(/<svg[^>]*>([\s\S]*)<\/svg>/);
    const inner = innerMatch ? innerMatch[1] : "";
    process.stdout.write(JSON.stringify({ viewBox, inner }) + "\n");
  } catch (err) {
    process.stdout.write(JSON.stringify({ error: String(err) }) + "\n");
  }
});
