// 修正采集标签：贴边门用可见 mask 外接框；少数投影异常的全可见门也一并修正。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const URL = "http://127.0.0.1:8765/";
const W = 1280, H = 720;
const { initGatePage } = require("./gate_page_init");

function normBox(b) {
  return [(b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H];
}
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
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(1200);
  await page.selectOption("#scene", "gates");
  await page.waitForTimeout(300);
  await initGatePage(page);
  const labelsByName = {};
  const corrections = [];
  for (const f of fs.readdirSync(path.join(PROJ, "data_v2", "captures")).filter((x) => x.endsWith(".json"))) {
    const m = JSON.parse(fs.readFileSync(path.join(PROJ, "data_v2", "captures", f), "utf8"));
    for (const rec of m.records) {
      if (!rec.labels.length) { labelsByName[rec.name] = []; continue; }
      await page.evaluate((q) => window.__gate.setPose(q), rec.pose);
      await page.waitForTimeout(12);
      const res = await page.evaluate(() => window.__gate.seg());
      const labels = [];
      for (const l of rec.labels) {
        const i = l.gate_index;
        const vb = res.vis[i] && res.vis[i].bbox;
        const iouV = vb ? iou(l.bbox_xyxy, vb) : 1;
        const useMask = vb && (l.clipped || iouV < 0.7);
        const bbox = useMask ? vb : l.bbox_xyxy;
        labels.push({ gate_index: i, gate_name: l.gate_name, bbox_xyxy: bbox, yolo: normBox(bbox), vis_ratio: l.vis_ratio, clipped: l.clipped });
        if (bbox[0] !== l.bbox_xyxy[0] || bbox[1] !== l.bbox_xyxy[1] || bbox[2] !== l.bbox_xyxy[2] || bbox[3] !== l.bbox_xyxy[3]) {
          corrections.push({ name: rec.name, split: rec.split, gate: l.gate_name, old_xyxy: l.bbox_xyxy, old_iou_mask: +iouV.toFixed(3), new_xyxy: bbox, reason: l.clipped ? "clipped->visible_mask" : "full_projection_anomaly" });
        }
      }
      labelsByName[rec.name] = labels;
    }
  }
  fs.writeFileSync(path.join(PROJ, "reports", "label_corrections_v4.json"), JSON.stringify({ corrected_labels: corrections.length, corrections }, null, 1), "utf8");
  fs.writeFileSync(path.join(PROJ, "reports", "labels_v4_by_name.json"), JSON.stringify(labelsByName), "utf8");
  console.log("corrected labels", corrections.length, "images", Object.keys(labelsByName).length, "by reason", corrections.reduce((a, c) => { a[c.reason] = (a[c.reason] || 0) + 1; return a; }, {}));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
