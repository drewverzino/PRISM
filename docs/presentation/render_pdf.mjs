/* Render deck.html -> PRISM_alpha_research.pdf at exactly 13.333in x 7.5in per page.
 * Waits for KaTeX auto-render and all images before printing.
 * Run: node render_pdf.mjs
 */
import { chromium } from "playwright";
import { fileURLToPath } from "url";
import path from "path";

const here = path.dirname(fileURLToPath(import.meta.url));
const src = "file://" + path.join(here, "deck.html");
const out = path.join(here, "PRISM_alpha_research.pdf");

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1707, height: 960 } });
await page.goto(src, { waitUntil: "networkidle" });
await page.waitForFunction(() => window.__mathReady === true, { timeout: 30000 });
await page.waitForFunction(() => window.__mermaidReady === true, { timeout: 30000 });
await page.waitForFunction(
  () => Array.from(document.images).every((i) => i.complete && i.naturalWidth > 0),
  { timeout: 30000 }
);
await page.evaluate(() => document.fonts.ready);   // ensure web fonts applied before print
const nSlides = await page.evaluate(() => document.querySelectorAll("section.slide").length);
await page.pdf({
  path: out,
  width: "13.333in",
  height: "7.5in",
  printBackground: true,
  margin: { top: 0, bottom: 0, left: 0, right: 0 },
  pageRanges: `1-${nSlides}`,   // drop Chromium's trailing blank page
});
console.log(`pages: ${nSlides}`);
await browser.close();
console.log("written:", out);
