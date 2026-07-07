import { chromium } from "playwright";
import { fileURLToPath } from "url";
import path from "path";
import { execSync } from "child_process";
const here = path.dirname(fileURLToPath(import.meta.url));
const outDir = "/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/52621173-db20-49f2-8b49-d981cd583005/scratchpad";
const want = process.argv.slice(2).map(Number);
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
await page.goto("file://" + path.join(here, "deck.html"), { waitUntil: "networkidle" });
await page.waitForFunction(() => window.__mathReady === true, { timeout: 30000 });
await page.waitForFunction(() => window.__mermaidReady === true, { timeout: 30000 }).catch(() => {});
await page.evaluate(() => document.fonts.ready);
const slides = await page.$$("section.slide");
for (const n of want) {
  const nn = String(n).padStart(2, "0");
  await slides[n - 1].screenshot({ path: `${outDir}/s${nn}.png` });
  execSync(`sips -Z 1180 ${outDir}/s${nn}.png >/dev/null 2>&1`);
}
await browser.close();
console.log("shot", want.join(","));
