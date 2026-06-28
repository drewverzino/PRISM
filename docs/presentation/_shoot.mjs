import { chromium } from "playwright";
import path from "path";
(async () => {
  const here = "/Users/amv10802/Desktop/PRISM/docs/presentation";
  const out = process.env.SHOTS;
  const src = "file://" + path.join(here, "deck.html");
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  await page.goto(src, { waitUntil: "networkidle" });
  await page.waitForFunction(() => window.__mathReady === true, { timeout: 30000 });
  await page.waitForFunction(() => window.__mermaidReady === true, { timeout: 30000 });
  await page.waitForFunction(() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0), { timeout: 30000 });
  const slides = await page.$$("section.slide");
  let i = 0;
  for (const s of slides) { i++; const n = String(i).padStart(2, "0"); await s.screenshot({ path: path.join(out, `slide-${n}.png`) }); }
  console.log("shot", i, "slides ->", out);
  await browser.close();
})();
