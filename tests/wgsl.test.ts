import { expect, it } from "vitest";
import { highlightWGSL } from "../demo/wgsl.js";

it("highlights generated shaders without changing their source text", () => {
  const src = "@compute fn main() { let x = vec3f(1e-5, .2f, 3.0); if (i < 4u) { sin(x); } }";
  const html = highlightWGSL(src);
  for (const kind of ["attr", "kw", "type", "num", "fn"]) expect(html).toContain(`class="wg-${kind}"`);
  expect(html.replace(/<[^>]*>/g, "").replaceAll("&lt;", "<")).toBe(src);
});

it("escapes markup and highlights comments as a single token", () => {
  const html = highlightWGSL("// fn <img> & 4u\n/* @binding(2) */");
  expect(html).toBe('<span class="wg-cmt">// fn &lt;img&gt; &amp; 4u</span>\n<span class="wg-cmt">/* @binding(2) */</span>');
});
