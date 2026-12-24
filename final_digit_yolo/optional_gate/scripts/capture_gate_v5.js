// 门框第五版补采：近距离触边门（只进 train）与 overcast 墙面硬负样本。
const { chromium } = require("playwright-core");
const { initGatePage } = require("./gate_page_init");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const DATA = process.env.GATE_OUT ? path.resolve(process.env.GATE_OUT) : path.join(PROJ, "data_v5_raw");
const URL = "http://127.0.0.1:8765/";
const W = 1280, H = 720;
const VIS_MIN = 0.45;
const GATE_INFO = [
  { gi: 0, name: "gate_left", x: -1.55, z: 2.0, yaw: -0.16 },
  { gi: 1, name: "gate_center", x: 0.09, z: 0.15, yaw: 0.24 },
  { gi: 2, name: "gate_right", x: 2.64, z: -1.65, yaw: -0.33 },
];
const SESSIONS = [
  { split: "train", id: "train_v5_near_edge_a", seed: 8101, count: 100, style: "near_edge", waters: ["clear", "training", "overcast"] },
  { split: "train", id: "train_v5_near_edge_b", seed: 8202, count: 100, style: "near_edge", waters: ["training", "overcast", "clear"] },
  { split: "train", id: "train_v5_overcast_wall_neg", seed: 8303, count: 64, style: "wall_neg", waters: ["overcast"] },
];

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

function aimAt(x, z, y, gx, gz, gy) {
  let h = Math.atan2(gx - x, z - gz);
  for (let i = 0; i < 6; i++) {
    const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
    h = Math.atan2(gx - ex, ez - gz);
  }
  const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
  return { h, p: Math.atan2(gy - y, Math.hypot(gx - ex, gz - ez)) };
}

// 相机贴近目标门（1.0–1.85 m），再向一侧偏航 0.30–0.76 rad，让门框从画面侧边或顶底被截断。
function sampleNearEdge(r, gi, water) {
  const g = GATE_INFO[gi];
  const D = 1.0 + r() * 0.85;
  const az = (r() * 2 - 1) * Math.PI;
  const x = clamp(g.x + Math.sin(az) * D, -4.3, 4.3);
  const z = clamp(g.z + Math.cos(az) * D, -9.2, 9.2);
  const y = clamp(0.95 + r() * 0.62, 0.9, 1.65);
  const a = aimAt(x, z, y, g.x, g.z, 1.2);
  const side = r() < 0.5 ? -1 : 1;
  const off = 0.30 + r() * 0.46;
  const poff = (r() * 2 - 1) * 0.24;
  return {
    x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
    h: +(a.h + side * off).toFixed(4),
    p: +clamp(a.p + poff, -0.55, 0.38).toFixed(4),
    water, target: g.name, target_distance: +D.toFixed(2),
  };
}

// 只拍墙面、角落和池壁，强制 overcast，作为误检抑制的硬负样本。
function sampleWallNeg(r) {
  const water = "overcast";
  const x = -3.8 + r() * 7.9, z = -8.9 + r() * 17.8, y = 0.92 + r() * 0.65;
  const w = r();
  let gx, gz;
  if (w < 0.42) { gx = 4.97; gz = z - 3.2 + r() * 6.4; }
  else if (w < 0.68) { gx = -4.97; gz = z - 3.2 + r() * 6.4; }
  else if (w < 0.84) { gx = x - 2.0 + r() * 4.0; gz = -9.97; }
  else { gx = x - 2.0 + r() * 4.0; gz = 9.97; }
  const gy = 0.32 + r() * 1.75;
  const a = aimAt(x, z, y, gx, gz, gy);
  return {
    x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
    h: +(a.h + (r() * 2 - 1) * 0.16).toFixed(4),
    p: +clamp(a.p + (r() * 2 - 1) * 0.10, -0.5, 0.35).toFixed(4),
    water, target: "overcast_wall",
  };
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / Math.max(1, ua);
}
function normBox(b) {
  return [(b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H];
}

// 可见 mask 外接框用于贴边门；与 v4 的标签修正规则保持一致。
function validLabels(res) {
  const labels = [];
  for (let i = 0; i < 3; i++) {
    const tot = res.tot[i].cnt, vis = res.vis[i].cnt;
    if (tot < 80 || vis < 80) continue;
    const ratio = vis / tot;
    if (ratio < VIS_MIN) continue;
    const full = res.full[i].map((v) => Math.round(v));
    const clipped = [clamp(full[0], 0, W), clamp(full[1], 0, H), clamp(full[2], 0, W), clamp(full[3], 0, H)];
    const outOfFrame = full[0] < 0.5 || full[1] < 0.5 || full[2] > W - 0.5 || full[3] > H - 0.5;
    const cw = clipped[2] - clipped[0], ch = clipped[3] - clipped[1];
    const fullW = Math.max(1, full[2] - full[0]), fullH = Math.max(1, full[3] - full[1]);
    if (cw < 12 || ch < 20) continue;
    if (outOfFrame && (cw * ch) / (fullW * fullH) < 0.18) continue;
    const vb = res.vis[i].bbox;
    const iouV = vb ? iou(clipped, vb) : 1;
    const useMask = vb && (outOfFrame || iouV < 0.7);
    const bbox = useMask ? vb : clipped;
    labels.push({
      gate_index: i, gate_name: GATE_INFO[i].name, bbox_xyxy: bbox, yolo: normBox(bbox), full_projection_xyxy: full,
      vis_ratio: +ratio.toFixed(3), visible_px: vis, total_px: tot,
      clipped: outOfFrame,
      full_bucket: !outOfFrame && full[0] >= 2 && full[1] >= 2 && full[2] <= W - 2 && full[3] <= H - 2 && ratio >= 0.80,
      gt: res.gt[i],
    });
  }
  return labels;
}

function isNearEdge(l) {
  const w = l.bbox_xyxy[2] - l.bbox_xyxy[0], h = l.bbox_xyxy[3] - l.bbox_xyxy[1];
  return l.clipped && l.gt.depth <= 2.2 && l.visible_px >= 2000 && w >= 140 && h >= 140;
}

(async () => {
  fs.mkdirSync(DATA, { recursive: true });
  const browser = await chromium.launch({
    executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    headless: true,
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
  const summary = { created: new Date().toISOString(), width: W, height: H, vis_min: VIS_MIN, sessions: [] };
  for (const sess of SESSIONS) {
    const r = rng(sess.seed);
    const imgDir = path.join(DATA, "images", sess.split), lblDir = path.join(DATA, "labels", sess.split);
    fs.mkdirSync(imgDir, { recursive: true }); fs.mkdirSync(lblDir, { recursive: true });
    fs.mkdirSync(path.join(DATA, "captures"), { recursive: true });
    let attempt = 0, accepted = 0, positives = 0, background = 0, boxes = 0, clippedBoxes = 0, nearBoxes = 0;
    const rejected = {}, records = [], gateCounts = { 0: 0, 1: 0, 2: 0 }, waterCounts = {};
    const maxAttempts = Math.max(sess.count * 70, 1200);
    const t0 = Date.now();
    while (accepted < sess.count && attempt < maxAttempts) {
      attempt++;
      const water = sess.waters[(attempt - 1) % sess.waters.length];
      let pose, labels, kind, res;
      if (sess.style === "near_edge") {
        const gi = accepted % 3;
        pose = sampleNearEdge(r, gi, water);
        await page.evaluate((q) => window.__gate.setPose(q), pose);
        await page.waitForTimeout(28);
        res = await page.evaluate(() => window.__gate.seg());
        labels = validLabels(res);
        if (!labels.some((l) => l.gate_index === gi && isNearEdge(l))) {
          rejected.target_not_near_edge = (rejected.target_not_near_edge || 0) + 1;
          continue;
        }
        kind = "positive";
      } else {
        pose = sampleWallNeg(r);
        await page.evaluate((q) => window.__gate.setPose(q), pose);
        await page.waitForTimeout(22);
        res = await page.evaluate(() => window.__gate.seg());
        const vis = [0, 1, 2].map((i) => res.vis[i].cnt);
        if (Math.max(...vis) >= 25) {
          rejected.gate_visible = (rejected.gate_visible || 0) + 1;
          continue;
        }
        labels = [];
        pose.gate_visible_px = vis;
        kind = "background";
      }
      const name = `${sess.id}_${String(accepted).padStart(5, "0")}`;
      fs.writeFileSync(path.join(imgDir, name + ".jpg"), Buffer.from(res.img.split(",")[1], "base64"));
      fs.writeFileSync(path.join(lblDir, name + ".txt"), labels.map((l) => "0 " + l.yolo.map((v) => v.toFixed(6)).join(" ")).join("\n") + (labels.length ? "\n" : ""));
      records.push({ name, split: sess.split, session: sess.id, attempt, kind, branch: sess.style, pose, labels, image_size: [W, H] });
      accepted++;
      waterCounts[water] = (waterCounts[water] || 0) + 1;
      if (kind === "positive") {
        positives++; boxes += labels.length;
        for (const l of labels) { gateCounts[l.gate_index]++; if (l.clipped) clippedBoxes++; if (isNearEdge(l)) nearBoxes++; }
      } else background++;
      if (accepted % 25 === 0) console.log(`  ${sess.id}: ${accepted}/${sess.count}, attempts=${attempt}, rejected=${JSON.stringify(rejected)}, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    }
    const meta = {
      session: sess.id, split: sess.split, style: sess.style, seed: sess.seed, requested: sess.count, accepted, positives, background,
      attempts: attempt, rejected, boxes, clipped_boxes: clippedBoxes, near_edge_boxes: nearBoxes, gate_counts: gateCounts, water_counts: waterCounts,
      images: records.map((x) => x.name + ".jpg"), records,
    };
    fs.writeFileSync(path.join(DATA, "captures", sess.id + ".json"), JSON.stringify(meta, null, 1));
    summary.sessions.push({ session: sess.id, seed: sess.seed, accepted, positives, background, attempts: attempt, rejected, boxes, clipped_boxes: clippedBoxes, near_edge_boxes: nearBoxes, gate_counts: gateCounts, water_counts: waterCounts });
    console.log(`[${sess.id}] accepted ${accepted}/${sess.count}, attempts ${attempt}, pos ${positives}, bg ${background}, boxes ${boxes}, clipped ${clippedBoxes}, near ${nearBoxes}, rejected ${JSON.stringify(rejected)}, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    if (accepted < sess.count) throw new Error(`session ${sess.id} only accepted ${accepted}/${sess.count}`);
  }
  fs.writeFileSync(path.join(DATA, "capture_summary.json"), JSON.stringify(summary, null, 1));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
