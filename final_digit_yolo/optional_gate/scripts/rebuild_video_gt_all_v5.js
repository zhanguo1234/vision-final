// Recompute the "all visible gates" GT for the v5 video from recorded poses and the page's visible masks.
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const RAW = path.join(ROOT, "_work", "optional_gate", "video_raw_v5");
const OUT = path.join(PROJ, "reports", "v5", "video_gt_all_v5.jsonl");
const URL = "http://127.0.0.1:8765/";
const W = 1280, H = 720;
const CHAPTERS = ["01_clear", "02_training", "03_overcast"];
const GATE_INFO = ["gate_left", "gate_center", "gate_right"];

function allGateRecords(res) {
  const out = [];
  for (let i = 0; i < 3; i++) {
    const tot = res.tot[i].cnt, vis = res.vis[i].cnt;
    if (tot < 1 || vis < 80) continue;
    const bbox = res.vis[i].bbox;
    const cw = bbox[2] - bbox[0], ch = bbox[3] - bbox[1];
    if (cw < 12 || ch < 20) continue;
    const outOfFrame = bbox[0] <= 1 || bbox[1] <= 1 || bbox[2] >= W - 1 || bbox[3] >= H - 1 || vis / tot < 0.98;
    out.push({ gate_index: i, gate_name: GATE_INFO[i], bbox_xyxy: bbox, full_bbox: res.full[i].map((v) => Math.round(v)), clipped: outOfFrame,
      vis_ratio: +(vis / tot).toFixed(3), total_px: tot, visible_px: vis, depth: res.gt[i].depth, theta: res.gt[i].theta });
  }
  return out;
}

const { initGatePage } = require("./gate_page_init");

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
  const lines = [];
  const stats = { frames: 0, gt_all: 0, gt_old_protocol: 0, added: 0 };
  for (let ci = 0; ci < CHAPTERS.length; ci++) {
    const ch = CHAPTERS[ci];
    const src = fs.readFileSync(path.join(RAW, ch, "gt.jsonl"), "utf8").split("\n").filter((s) => s.trim()).map(JSON.parse);
    for (const rec of src) {
      await page.evaluate((q) => window.__gate.setPose(q), rec.pose);
      await page.waitForTimeout(20);
      const res = await page.evaluate(() => window.__gate.seg());
      const gates = allGateRecords(res);
      const oldN = rec.gates.length;
      stats.frames++; stats.gt_all += gates.length; stats.gt_old_protocol += oldN; stats.added += Math.max(0, gates.length - oldN);
      lines.push(JSON.stringify({ frame: ci * 576 + rec.frame, chapter: rec.chapter, pose: rec.pose, gates }));
      if (rec.frame % 150 === 0) console.log(ch, rec.frame, "gates", gates.length, "old", oldN);
    }
  }
  fs.writeFileSync(OUT, lines.join("\n") + "\n", "utf8");
  fs.writeFileSync(path.join(PROJ, "reports", "v5", "video_gt_all_v5_summary.json"), JSON.stringify(stats, null, 1), "utf8");
  console.log("done", JSON.stringify(stats), OUT);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
