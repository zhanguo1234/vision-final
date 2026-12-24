// 从本地存档的 AquaVision 站点采集数字画面与投影边界框。
// 画面来自 cam canvas 原始渲染；框由卡片印刷平面（数字+下划线）的四角投影得到。
// 运行前需在 127.0.0.1:8765 提供 downloads/aquavision_site 的静态服务。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");

const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const URL = process.env.SITE_URL || "http://127.0.0.1:8765/";
const OUT = path.join(ROOT, "final_digit_yolo", "data", "final_digit");
const WORK = path.join(ROOT, "_work", "capture");
const W = 1280, H = 720;
const args = process.argv.slice(2);
const DRY = args.includes("--dry");
const ONLY = args.includes("--only") ? args[args.indexOf("--only") + 1].split(",") : null;

const SESSIONS = [
  { id: "tr_a", split: "train", water: "training", order: [3, 7, 1, 6, 0, 8, 4, 9, 2, 5], seed: 11 },
  { id: "tr_b", split: "train", water: "clear", order: [0, 4, 8, 2, 6, 1, 9, 5, 3, 7], seed: 23 },
  { id: "tr_c", split: "train", water: "green", order: [9, 2, 5, 0, 7, 3, 6, 1, 8, 4], seed: 37 },
  { id: "tr_d", split: "train", water: "overcast", order: [6, 1, 9, 3, 5, 8, 0, 4, 7, 2], seed: 41 },
  { id: "val_a", split: "val", water: "training", order: [4, 9, 2, 7, 1, 5, 8, 0, 6, 3], seed: 53 },
  { id: "val_b", split: "val", water: "green", order: [1, 6, 3, 9, 0, 7, 2, 5, 4, 8], seed: 67 },
  { id: "test_a", split: "test", water: "clear", order: [8, 3, 6, 0, 9, 4, 1, 7, 2, 5], seed: 79 },
  { id: "test_b", split: "test", water: "overcast", order: [5, 0, 8, 2, 4, 9, 7, 3, 6, 1], seed: 97 }
];

// 印刷纹理中数字（6/9 含下划线）的暗像素归一化包围框 [x0,y0,x1,y1]，由实测得到。
const DIGIT_UV = [
  [0.328125, 0.233073, 0.666667, 0.764323], [0.352865, 0.233073, 0.585938, 0.766927],
  [0.312500, 0.233073, 0.669271, 0.766927], [0.325521, 0.233073, 0.670573, 0.764323],
  [0.307292, 0.233073, 0.688802, 0.766927], [0.330729, 0.242188, 0.679688, 0.764323],
  [0.329427, 0.233073, 0.675781, 0.835938], [0.325521, 0.242188, 0.673177, 0.766927],
  [0.328125, 0.233073, 0.669271, 0.764323], [0.321615, 0.233073, 0.667969, 0.835938]
];
const PAD_M = 0.0015; // 印刷外缘向四周留一点余量
const MIN_W = 10, MIN_H = 15, EDGE_MARGIN = 4; // 数字 1 较窄，宽度下限单独放宽

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const rnd = (r, a, b) => a + (b - a) * r();
const pick = (r, arr) => arr[Math.floor(r() * arr.length) % arr.length];
const cc = (v, a, b) => Math.max(a, Math.min(b, v));

function makeShots(cardCenters, order, r) {
  const shots = [];
  for (const d of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) {
    const i = order.indexOf(d), c = cardCenters[i];
    // 直下大目标：画面中心、偏左上、偏右下；偏右上、偏左下各一张。
    shots.push({ kind: "large_center", target: d, x: c[0] + rnd(r, -0.035, 0.035), z: c[2] + rnd(r, -0.03, 0.03), y: rnd(r, 0.68, 0.76), heading: rnd(r, -0.10, 0.10), pitch: rnd(r, 0.0, 0.05) });
    shots.push({ kind: "large_left", target: d, x: c[0] + rnd(r, 0.15, 0.21), z: c[2] + rnd(r, 0.07, 0.12), y: rnd(r, 0.72, 0.82), heading: rnd(r, -0.18, -0.04), pitch: rnd(r, 0.0, 0.06) });
    shots.push({ kind: "large_right", target: d, x: c[0] - rnd(r, 0.15, 0.21), z: c[2] - rnd(r, 0.07, 0.12), y: rnd(r, 0.72, 0.82), heading: rnd(r, 0.04, 0.18), pitch: rnd(r, 0.0, 0.06) });
    shots.push({ kind: "medium_center", target: d, x: c[0] + rnd(r, -0.04, 0.04), z: c[2] + rnd(r, -0.04, 0.04), y: rnd(r, 1.02, 1.18), heading: rnd(r, -0.12, 0.12), pitch: rnd(r, 0.0, 0.08) });
    shots.push({ kind: "medium_left", target: d, x: c[0] + rnd(r, 0.16, 0.23), z: c[2] + rnd(r, 0.08, 0.14), y: rnd(r, 1.0, 1.2), heading: rnd(r, -0.22, -0.06), pitch: rnd(r, 0.02, 0.12) });
    shots.push({ kind: "medium_right", target: d, x: c[0] - rnd(r, 0.16, 0.23), z: c[2] - rnd(r, 0.08, 0.14), y: rnd(r, 1.0, 1.2), heading: rnd(r, 0.06, 0.22), pitch: rnd(r, 0.02, 0.12) });
    // 后上方斜看目标：目标在画面下部，前方相邻牌同时入镜。
    shots.push({ kind: "angled_near", target: d, x: c[0] + rnd(r, -0.10, 0.10), z: c[2] + rnd(r, 0.32, 0.52), y: rnd(r, 1.25, 1.55), heading: rnd(r, -0.12, 0.12), pitch: rnd(r, 0.38, 0.58) });
  }
  // 相邻两牌中点直下：一帧同时容纳两个较大的数字，其余牌在视场外。
  // 两个变体：基本正对，以及带一点偏航/横向偏移的斜视。
  for (let i = 0; i < 9; i++) {
    const a = cardCenters[i], b = cardCenters[i + 1];
    shots.push({ kind: "pair_mid", target: null, x: (a[0] + b[0]) / 2 + rnd(r, -0.02, 0.02), y: rnd(r, 1.27, 1.36), z: (a[2] + b[2]) / 2 + rnd(r, -0.012, 0.012), heading: rnd(r, -0.06, 0.06), pitch: rnd(r, 0.0, 0.03) });
    shots.push({ kind: "pair_angled", target: null, x: (a[0] + b[0]) / 2 + pick(r, [-1, 1]) * rnd(r, 0.03, 0.06), y: rnd(r, 1.28, 1.38), z: (a[2] + b[2]) / 2 + rnd(r, -0.015, 0.015), heading: pick(r, [-1, 1]) * rnd(r, 0.09, 0.15), pitch: rnd(r, 0.01, 0.05) });
  }
  // 单张牌正上方较高处直下：中心牌与前后相邻牌三数字同框（小目标）。
  for (let i = 0; i < 10; i++) {
    const c = cardCenters[i];
    shots.push({ kind: "triple_center", target: null, x: c[0] + rnd(r, -0.02, 0.02), y: rnd(r, 2.18, 2.3), z: c[2] + rnd(r, -0.015, 0.015), heading: rnd(r, -0.04, 0.04), pitch: rnd(r, 0.0, 0.03) });
  }
  // 稍低高度的斜视多数字画面，主要作为困难角度样本。
  for (let k = 0; k < 6; k++) {
    const i = 1 + k;
    const c = cardCenters[i];
    shots.push({ kind: "overview_oblique", target: null, x: c[0] + rnd(r, -0.07, 0.07), y: rnd(r, 1.45, 1.7), z: c[2] + rnd(r, 0.5, 0.7), heading: rnd(r, -0.10, 0.10), pitch: rnd(r, 0.34, 0.5) });
  }
  return shots;
}

function checkFrame(boxes) {
  // 规则：只要某张卡的任何一部分在画面内，就必须完整入镜、尺寸够大且不被别的框明显重叠；否则整帧弃用，避免漏标。
  const inter = (a, b) => Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const labels = [];
  for (const b of boxes) {
    const ix = Math.min(W, b.x2) - Math.max(0, b.x1), iy = Math.min(H, b.y2) - Math.max(0, b.y1);
    if (ix <= 0.5 || iy <= 0.5) continue;
    if (b.x1 < EDGE_MARGIN || b.y1 < EDGE_MARGIN || b.x2 > W - EDGE_MARGIN || b.y2 > H - EDGE_MARGIN) return { ok: false, reason: "partial_or_edge" };
    if (b.x2 - b.x1 < MIN_W || b.y2 - b.y1 < MIN_H) return { ok: false, reason: "too_small" };
    labels.push(b);
  }
  if (!labels.length) return { ok: false, reason: "no_label" };
  for (let a = 0; a < labels.length; a++) for (let b = a + 1; b < labels.length; b++) {
    const ov = inter(labels[a], labels[b]);
    const small = Math.min((labels[a].x2 - labels[a].x1) * (labels[a].y2 - labels[a].y1), (labels[b].x2 - labels[b].x1) * (labels[b].y2 - labels[b].y1));
    if (ov / small > 0.12) return { ok: false, reason: "overlap" };
  }
  return { ok: true, labels };
}

(async () => {
  fs.mkdirSync(WORK, { recursive: true });
  if (!DRY) { for (const s of ["train", "val", "test"]) { fs.mkdirSync(path.join(OUT, "images", s), { recursive: true }); fs.mkdirSync(path.join(OUT, "labels", s), { recursive: true }); } }
  const browser = await chromium.launch({ executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", headless: true, args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"] });
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on("pageerror", e => console.log("PAGEERROR", String(e).slice(0, 300)));
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(1800);
  const glInfo = await page.evaluate(() => { const gl = renderer.getContext(); const e = gl.getExtension("WEBGL_debug_renderer_info"); return { gl: e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : "?", order: [...order], view, pos: body.position.toArray() }; });
  console.log("GL", JSON.stringify(glInfo));
  if (!glInfo.gl.includes("NVIDIA")) throw new Error("WebGL is not on NVIDIA GPU");
  const report = { startedAt: new Date().toISOString(), url: URL, gl: glInfo.gl, width: W, height: H, policy: { MIN_W, MIN_H, EDGE_MARGIN, PAD_M }, sessions: [] };
  for (const sess of SESSIONS) {
    if (ONLY && !ONLY.includes(sess.id)) continue;
    const r = rng(sess.seed);
    await page.evaluate(({ order: ord, waterName }) => { order = ord; setDigits(order); water.value = waterName; updateConditions(); }, { order: sess.order, waterName: sess.water });
    await page.waitForTimeout(450);
    const cardCenters = await page.evaluate(() => cards.map(c => { const p = c.getWorldPosition(new THREE.Vector3()); return [p.x, p.y, p.z]; }));
    const shots = makeShots(cardCenters, sess.order, r);
    const stat = { id: sess.id, split: sess.split, water: sess.water, order: sess.order, candidates: shots.length, accepted: 0, rejected: {}, perClassAccepted: Array(10).fill(0), perClassInstances: Array(10).fill(0), byKind: {} };
    let n = 0;
    for (const shot of shots) {
      const pose = { x: shot.x, y: shot.y, z: shot.z, heading: shot.heading, pitch: shot.pitch };
      const raw = await page.evaluate(({ pose, uvTable, pad }) => new Promise(resolve => {
        // 参数不能与页面的全局 heading/pitch 重名，否则赋值只会改到局部变量。
        const { x, y, z } = pose;
        body.position.set(x, y, z); heading = pose.heading; pitch = pose.pitch; body.rotation.set(pitch, -heading, 0);
        setTimeout(() => {
          sea.updateMatrixWorld(true); eye.updateMatrixWorld(true);
          const all = [];
          for (let i = 0; i < cards.length; i++) {
            const d = order[i];
            const uv = uvTable[d];
            const face = cards[i].children[1];
            const x0 = (uv[0] - 0.5) * 0.112 - pad, x1 = (uv[2] - 0.5) * 0.112 + pad;
            const yTop = (0.5 - uv[1]) * 0.095 + pad, yBot = (0.5 - uv[3]) * 0.095 - pad;
            const pts = [[x0, yTop], [x1, yTop], [x1, yBot], [x0, yBot]].map(([lx, ly]) => {
              const v = new THREE.Vector3(lx, ly, 0).applyMatrix4(face.matrixWorld).project(eye);
              return [(v.x + 1) / 2 * 1280, (1 - v.y) / 2 * 720, v.z];
            });
            const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
            all.push({ i, digit: d, x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) });
          }
          resolve({ jpg: cam.toDataURL("image/jpeg", 0.95), boxes: all });
        }, 380);
      }), { pose, uvTable: DIGIT_UV, pad: PAD_M });
      const check = checkFrame(raw.boxes);
      if (!check.ok) { stat.rejected[check.reason] = (stat.rejected[check.reason] || 0) + 1; (stat.byKind[shot.kind] || (stat.byKind[shot.kind] = { ok: 0, rej: 0, reasons: {} })).rej++; stat.byKind[shot.kind].reasons[check.reason] = (stat.byKind[shot.kind].reasons[check.reason] || 0) + 1; continue; }
      (stat.byKind[shot.kind] || (stat.byKind[shot.kind] = { ok: 0, rej: 0, reasons: {} })).ok++;
      if (DRY) {
        stat.accepted++;
        for (const l of check.labels) { stat.perClassInstances[l.digit]++; if (shot.target !== null && l.digit === shot.target) stat.perClassAccepted[l.digit]++; }
        continue;
      }
      const id = `${sess.id}_${String(++n).padStart(4, "0")}`;
      fs.writeFileSync(path.join(OUT, "images", sess.split, id + ".jpg"), Buffer.from(raw.jpg.split(",")[1], "base64"));
      const lines = check.labels.map(l => { const cx = (l.x1 + l.x2) / 2 / W, cy = (l.y1 + l.y2) / 2 / H, w = (l.x2 - l.x1) / W, h = (l.y2 - l.y1) / H; return `${l.digit} ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}`; });
      fs.writeFileSync(path.join(OUT, "labels", sess.split, id + ".txt"), lines.join("\n") + "\n");
      const entry = { id, split: sess.split, session: sess.id, water: sess.water, order: sess.order, shot: shot.kind, target: shot.target, pose, boxes: check.labels.map(l => ({ cls: l.digit, x1: +l.x1.toFixed(1), y1: +l.y1.toFixed(1), x2: +l.x2.toFixed(1), y2: +l.y2.toFixed(1) })) };
      (report.frames || (report.frames = [])).push(entry);
      stat.accepted++;
      for (const l of check.labels) { stat.perClassInstances[l.digit]++; if (shot.target !== null && l.digit === shot.target) stat.perClassAccepted[l.digit]++; }
    }
    stat.rejectedTotal = Object.values(stat.rejected).reduce((a, b) => a + b, 0);
    report.sessions.push(stat);
    console.log(JSON.stringify({ id: stat.id, accepted: stat.accepted, rejected: stat.rejected, byKind: stat.byKind, perClassAccepted: stat.perClassAccepted, perClassInstances: stat.perClassInstances }));
    if (!DRY) fs.writeFileSync(path.join(OUT, "caption_manifest.json"), JSON.stringify(report, null, 1));
  }
  report.finishedAt = new Date().toISOString();
  fs.writeFileSync(path.join(WORK, DRY ? "dry_report.json" : "capture_report.json"), JSON.stringify(report, null, 1));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
