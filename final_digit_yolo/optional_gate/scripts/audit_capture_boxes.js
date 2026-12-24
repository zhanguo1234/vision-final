// 对照采集时保存的标签与重新渲染后的可见 mask 外接框，检查投影框是否失真。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const URL = "http://127.0.0.1:8765/";
const { initGatePage } = require("./gate_page_init");

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / Math.max(1, ua);
}

(async () => {
  const browser = await chromium.launch({
    executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", headless: true,
    args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"],
  });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(1200);
  await page.selectOption("#scene", "gates");
  await page.waitForTimeout(300);
  await initGatePage(page);
  const rows = [];
  const stats = { labels: 0, clipped: 0, clipped_bad: 0, full: 0, full_bad: 0, vis_bbox_fit: 0 };
  for (const f of fs.readdirSync(path.join(PROJ, "data_v2", "captures")).filter((x) => x.endsWith(".json"))) {
    const m = JSON.parse(fs.readFileSync(path.join(PROJ, "data_v2", "captures", f), "utf8"));
    for (const rec of m.records) {
      if (!rec.labels.length) continue;
      await page.evaluate((q) => window.__gate.setPose(q), rec.pose);
      await page.waitForTimeout(12);
      const res = await page.evaluate(() => window.__gate.seg());
      for (const l of rec.labels) {
        const i = l.gate_index;
        if (!res.vis[i] || !res.vis[i].bbox) { stats.vis_bbox_fit++; continue; }
        const vb = res.vis[i].bbox;
        const iouV = iou(l.bbox_xyxy, vb);
        stats.labels++;
        if (l.clipped) stats.clipped++; else stats.full++;
        if (l.clipped && iouV < 0.7) { stats.clipped_bad++; rows.push({ name: rec.name, gate: l.gate_name, old: l.bbox_xyxy, mask: vb, iou: +iouV.toFixed(3), vis: l.vis_ratio }); }
        if (!l.clipped && iouV < 0.7) { stats.full_bad++; rows.push({ name: rec.name, gate: l.gate_name, old: l.bbox_xyxy, mask: vb, iou: +iouV.toFixed(3), vis: l.vis_ratio }); }
      }
    }
  }
  fs.writeFileSync(path.join(PROJ, "reports", "capture_box_audit.json"), JSON.stringify({ stats, rows }, null, 1), "utf8");
  console.log(JSON.stringify(stats));
  console.log("worst clipped:", rows.filter((r) => r.iou < 0.7).sort((a, b) => a.iou - b.iou).slice(0, 8));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
