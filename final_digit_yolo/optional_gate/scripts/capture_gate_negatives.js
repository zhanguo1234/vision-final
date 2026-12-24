// 门框检测的背景负样本采集：只收画面里看不到门框的墙面/目标球视角，用于抑制误检。
const { chromium } = require("playwright-core");
const { initGatePage } = require("./gate_page_init");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const OUT = path.join(PROJ, "negative_data");
const URL = "http://127.0.0.1:8765/";
const W = 1280, H = 720;
const TARGETS = [[-1.5, 1.7, 3], [1.62, 1.05, 3.65], [2.0, 1.85, -1], [-3.0, 1.15, -2], [2.4, 1.4, 7]];
const WATERS = ["clear", "training", "overcast"];
const PER_WATER = 24;

let seed = 20261223;
function rnd() { seed = (1664525 * seed + 1013904223) >>> 0; return seed / 4294967296; }
const uni = (a, b) => a + (b - a) * rnd();

function aimAt(x, y, z, gx, gy, gz) {
  let h = Math.atan2(gx - x, z - gz);
  for (let i = 0; i < 6; i++) {
    const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
    h = Math.atan2(gx - ex, ez - gz);
  }
  const p = Math.atan2(gy - y, Math.hypot(gx - x, gz - z));
  return { h, p };
}

function samplePose(water, kind) {
  if (kind === "ball") {
    const t = TARGETS[Math.floor(rnd() * TARGETS.length)];
    const a = rnd() * Math.PI * 2, d = uni(1.8, 4.2);
    const x = Math.max(-4.2, Math.min(4.2, t[0] + d * Math.cos(a)));
    const z = Math.max(-9.0, Math.min(9.0, t[2] + d * Math.sin(a)));
    const y = Math.max(0.9, Math.min(1.65, t[1] + uni(-0.45, 0.35)));
    const ap = aimAt(x, y, z, t[0], t[1] + uni(-0.12, 0.12), t[2]);
    return { x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3), h: +(ap.h + uni(-0.08, 0.08)).toFixed(4), p: +(ap.p + uni(-0.06, 0.06)).toFixed(4), water };
  }
  const x = uni(-4.2, 4.2), y = uni(0.9, 1.65), z = uni(-9.0, 9.0);
  let h;
  if (rnd() < 0.6) {
    h = (x >= 0 ? 1 : -1) * uni(0.7, 2.2) + uni(-0.3, 0.3);
  } else {
    h = rnd() * Math.PI * 2 - Math.PI;
  }
  return { x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3), h: +h.toFixed(4), p: +uni(-0.15, 0.22).toFixed(4), water };
}

(async () => {
  fs.mkdirSync(path.join(OUT, "images"), { recursive: true });
  fs.mkdirSync(path.join(OUT, "labels"), { recursive: true });
  for (const d of ["images", "labels"]) for (const f of fs.readdirSync(path.join(OUT, d))) fs.unlinkSync(path.join(OUT, d, f));
  const browser = await chromium.launch({
    executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", headless: true,
    args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"],
  });
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.log("PAGEERROR", String(e).slice(0, 300)));
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(1500);
  await page.selectOption("#scene", "gates");
  await page.waitForTimeout(300);
  await initGatePage(page);
  const meta = { seed: 20261223, width: W, height: H, rule: "all 3 gates visible_px < 25; no gates labeled", images: [] };
  let idx = 0;
  for (const water of WATERS) {
    let got = 0, tries = 0;
    while (got < PER_WATER && tries < 250) {
      tries++;
      const kind = got < 12 ? "ball" : "wall";
      const pose = samplePose(water, kind);
      await page.evaluate((q) => window.__gate.setPose(q), pose);
      await page.waitForTimeout(20);
      const res = await page.evaluate(() => window.__gate.seg());
      const vis = [0, 1, 2].map((i) => res.vis[i].cnt);
      const tot = [0, 1, 2].map((i) => res.tot[i].cnt);
      if (Math.max(...vis) >= 25) continue;
      const name = `neg_${water}_${String(got).padStart(3, "0")}`;
      fs.writeFileSync(path.join(OUT, "images", name + ".jpg"), Buffer.from(res.img.split(",")[1], "base64"));
      fs.writeFileSync(path.join(OUT, "labels", name + ".txt"), "");
      meta.images.push({ name, water, kind, pose, gate_visible_px: vis, gate_total_px: tot });
      got++; idx++;
    }
    console.log(water, "collected", got, "tries", tries);
  }
  fs.writeFileSync(path.join(OUT, "negative_meta.json"), JSON.stringify(meta, null, 1));
  console.log("total", idx);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
