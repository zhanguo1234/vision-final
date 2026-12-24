// 第三轮难例采集：7/9 的小目标、斜视、细下划线，以及高倾角数字；训练与新增留出集使用不同会话和随机种子。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");

const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const URL = process.env.SITE_URL || "http://127.0.0.1:8765/";
const OUT = path.join(ROOT, "final_digit_yolo", "data", "hard_round3");
const WORK = path.join(ROOT, "_work", "improve");
const W = 1280, H = 720;
const args = process.argv.slice(2);
const DRY = args.includes("--dry");
const HELDOUT = args.includes("--heldout");
const ONLY = args.includes("--only") ? args[args.indexOf("--only") + 1].split(",") : null;

const TRAIN_SESSIONS = [
  { id: "htr_a", split: "train", water: "clear", order: [0, 4, 8, 2, 6, 1, 9, 5, 7, 3], seed: 1103 },
  { id: "htr_b", split: "train", water: "overcast", order: [1, 5, 8, 9, 2, 6, 0, 3, 7, 4], seed: 1207 },
  { id: "htr_c", split: "train", water: "training", order: [3, 6, 0, 7, 2, 4, 9, 1, 5, 8], seed: 1319 },
  { id: "htr_d", split: "train", water: "green", order: [2, 5, 0, 9, 4, 8, 7, 1, 6, 3], seed: 1423 },
  { id: "htr_e", split: "train", water: "overcast", order: [4, 8, 1, 7, 5, 0, 9, 3, 6, 2], seed: 1543 },
  { id: "htr_f", split: "train", water: "clear", order: [5, 2, 6, 9, 1, 8, 4, 0, 7, 3], seed: 1657 },
];
const HELDOUT_SESSIONS = [
  { id: "hld_a", split: "heldout", water: "training", order: [6, 3, 8, 7, 0, 4, 9, 2, 5, 1], seed: 2111 },
  { id: "hld_b", split: "heldout", water: "overcast", order: [0, 9, 5, 6, 2, 7, 1, 8, 3, 4], seed: 2237 },
  { id: "hld_c", split: "heldout", water: "green", order: [3, 8, 4, 9, 2, 5, 7, 0, 1, 6], seed: 2347 },
  { id: "hld_d", split: "heldout", water: "clear", order: [3, 6, 4, 9, 7, 5, 2, 0, 1, 8], seed: 2411 },
];

// 印刷纹理中数字（6/9 含下划线）的暗像素归一化包围框 [x0,y0,x1,y1]。
const DIGIT_UV = [
  [0.328125, 0.233073, 0.666667, 0.764323], [0.352865, 0.233073, 0.585938, 0.766927],
  [0.312500, 0.233073, 0.669271, 0.766927], [0.325521, 0.233073, 0.670573, 0.764323],
  [0.307292, 0.233073, 0.688802, 0.766927], [0.330729, 0.242188, 0.679688, 0.764323],
  [0.329427, 0.233073, 0.675781, 0.835938], [0.325521, 0.242188, 0.673177, 0.766927],
  [0.328125, 0.233073, 0.669271, 0.764323], [0.321615, 0.233073, 0.667969, 0.835938]
];
const PAD_M = 0.0015;
const MIN_W = 10, MIN_H = 15, EDGE_MARGIN = 2;

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const rnd = (r, a, b) => a + (b - a) * r();

function makeShots(centers, order, r, heldout) {
  const shots = [];
  for (const d of [7, 9, 6, 8, 0, 1, 3, 4, 5, 2]) {
    const i = order.indexOf(d), c = centers[i];
    for (let rep = 0; rep < 2; rep++) {
      // 大/中目标：加大偏航和俯仰，覆盖高倾角、偏心与斜视。
      shots.push({ kind: "tilt_large", target: d, x: c[0] + rnd(r, -0.24, 0.24), y: rnd(r, 0.56, 0.88), z: c[2] + rnd(r, -0.12, 0.14), heading: rnd(r, -0.34, 0.34), pitch: rnd(r, 0.02, 0.28) });
      shots.push({ kind: "tilt_medium", target: d, x: c[0] + rnd(r, -0.22, 0.22), y: rnd(r, 0.98, 1.38), z: c[2] + rnd(r, -0.14, 0.15), heading: rnd(r, -0.38, 0.38), pitch: rnd(r, 0.06, 0.32) });
    }
    if (d === 7 || d === 9) {
      for (let rep = 0; rep < 3; rep++) {
        // 远处小目标：数字框约 20–35 px，9 的下划线被压到 1–2 px。
        shots.push({ kind: "tiny_far", target: d, x: c[0] + rnd(r, -0.035, 0.035), y: rnd(r, 2.22, 2.68), z: c[2] + rnd(r, -0.04, 0.04), heading: rnd(r, -0.12, 0.12), pitch: rnd(r, 0.0, 0.12) });
        // 后上方斜视：俯角大、目标在画面下部，细下划线接近 1–2 px。
        shots.push({ kind: "oblique_far", target: d, x: c[0] + rnd(r, -0.12, 0.12), y: rnd(r, 2.25, 2.65), z: c[2] + rnd(r, 0.55, 0.85), heading: rnd(r, -0.26, 0.26), pitch: rnd(r, 0.40, 0.56) });
        // 中距斜视：比上一组略大，验证斜视外观而不是只靠极小尺寸。
        shots.push({ kind: "oblique_mid", target: d, x: c[0] + rnd(r, -0.18, 0.18), y: rnd(r, 1.28, 1.62), z: c[2] + rnd(r, 0.52, 0.86), heading: rnd(r, -0.30, 0.30), pitch: rnd(r, 0.38, 0.58) });
      }
    }
  }
  for (const d of [7, 9]) {
    const i = order.indexOf(d), c = centers[i];
    for (const nb of [i - 1, i + 1]) {
      if (nb < 0 || nb > 9) continue;
      const a = centers[Math.min(i, nb)], b = centers[Math.max(i, nb)];
      for (let rep = 0; rep < 2; rep++) {
        shots.push({ kind: "pair_small", target: d, x: (a[0] + b[0]) / 2 + rnd(r, -0.04, 0.04), y: rnd(r, 2.18, 2.62), z: (a[2] + b[2]) / 2 + rnd(r, -0.035, 0.035), heading: rnd(r, -0.16, 0.16), pitch: rnd(r, 0.0, 0.12) });
      }
    }
  }
  if (heldout) {
    // 新增留出集额外保留全组远景，避免只拍 7/9 近景让 3/6/8 等类别样本过少。
    for (let rep = 0; rep < 4; rep++) {
      shots.push({ kind: "overview", target: null, x: rnd(r, -0.08, 0.08), y: rnd(r, 1.9, 2.3), z: rnd(r, 0.0, 0.22), heading: rnd(r, -0.14, 0.14), pitch: rnd(r, 0.06, 0.22) });
    }
  }
  return shots;
}

function checkFrame(boxes) {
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
  const sessions = HELDOUT ? HELDOUT_SESSIONS : TRAIN_SESSIONS;
  if (!DRY) for (const s of new Set(sessions.map((x) => x.split))) {
    fs.mkdirSync(path.join(OUT, "images", s), { recursive: true });
    fs.mkdirSync(path.join(OUT, "labels", s), { recursive: true });
  }
  const browser = await chromium.launch({ executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", headless: true, args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"] });
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.log("PAGEERROR", String(e).slice(0, 300)));
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(1800);
  const glInfo = await page.evaluate(() => { const gl = renderer.getContext(); const e = gl.getExtension("WEBGL_debug_renderer_info"); return { gl: e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : "?" }; });
  console.log("GL", glInfo.gl);
  if (!glInfo.gl.includes("NVIDIA")) throw new Error("WebGL is not on NVIDIA GPU");
  const report = { startedAt: new Date().toISOString(), gl: glInfo.gl, heldout: HELDOUT, policy: { MIN_W, MIN_H, EDGE_MARGIN, PAD_M }, sessions: [], frames: [] };
  for (const sess of sessions) {
    if (ONLY && !ONLY.includes(sess.id)) continue;
    const r = rng(sess.seed);
    await page.evaluate(({ order: ord, waterName }) => { order = ord; setDigits(order); water.value = waterName; updateConditions(); }, { order: sess.order, waterName: sess.water });
    await page.waitForTimeout(450);
    const centers = await page.evaluate(() => cards.map((c) => { const p = c.getWorldPosition(new THREE.Vector3()); return [p.x, p.y, p.z]; }));
    const shots = makeShots(centers, sess.order, r, HELDOUT);
    const stat = { id: sess.id, split: sess.split, water: sess.water, order: sess.order, candidates: shots.length, accepted: 0, rejected: {}, perClass: Array(10).fill(0), byKind: {} };
    let n = 0;
    for (const shot of shots) {
      const pose = { x: shot.x, y: shot.y, z: shot.z, heading: shot.heading, pitch: shot.pitch };
      const raw = await page.evaluate(({ pose, uvTable, pad }) => new Promise((resolve) => {
        const { x, y, z } = pose;
        body.position.set(x, y, z); heading = pose.heading; pitch = pose.pitch; body.rotation.order = "YXZ"; body.rotation.set(pitch, -heading, 0);
        setTimeout(() => {
          sea.updateMatrixWorld(true); eye.updateMatrixWorld(true);
          const all = [];
          for (let i = 0; i < cards.length; i++) {
            const d = order[i], uv = uvTable[d], face = cards[i].children[1];
            const x0 = (uv[0] - 0.5) * 0.112 - pad, x1 = (uv[2] - 0.5) * 0.112 + pad;
            const yTop = (0.5 - uv[1]) * 0.095 + pad, yBot = (0.5 - uv[3]) * 0.095 - pad;
            const pts = [[x0, yTop], [x1, yTop], [x1, yBot], [x0, yBot]].map(([lx, ly]) => {
              const v = new THREE.Vector3(lx, ly, 0).applyMatrix4(face.matrixWorld).project(eye);
              return [(v.x + 1) / 2 * 1280, (1 - v.y) / 2 * 720, v.z];
            });
            const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
            all.push({ i, digit: d, x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) });
          }
          resolve({ jpg: cam.toDataURL("image/jpeg", 0.95), boxes: all });
        }, 340);
      }), { pose, uvTable: DIGIT_UV, pad: PAD_M });
      const check = checkFrame(raw.boxes);
      const bk = stat.byKind[shot.kind] || (stat.byKind[shot.kind] = { ok: 0, rej: 0 });
      if (!check.ok) { stat.rejected[check.reason] = (stat.rejected[check.reason] || 0) + 1; bk.rej++; continue; }
      bk.ok++;
      const id = `${sess.id}_${String(++n).padStart(4, "0")}`;
      const lines = check.labels.map((l) => { const cx = (l.x1 + l.x2) / 2 / W, cy = (l.y1 + l.y2) / 2 / H, w = (l.x2 - l.x1) / W, h = (l.y2 - l.y1) / H; return `${l.digit} ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}`; });
      const target = check.labels.find((l) => l.digit === shot.target);
      if (!DRY) {
        fs.writeFileSync(path.join(OUT, "images", sess.split, id + ".jpg"), Buffer.from(raw.jpg.split(",")[1], "base64"));
        fs.writeFileSync(path.join(OUT, "labels", sess.split, id + ".txt"), lines.join("\n") + "\n");
      }
      report.frames.push({ id, split: sess.split, session: sess.id, water: sess.water, shot: shot.kind, target: shot.target, pose, boxes: check.labels.map((l) => ({ cls: l.digit, x1: +l.x1.toFixed(1), y1: +l.y1.toFixed(1), x2: +l.x2.toFixed(1), y2: +l.y2.toFixed(1) })), target_box: target ? { w: +(target.x2 - target.x1).toFixed(1), h: +(target.y2 - target.y1).toFixed(1) } : null });
      stat.accepted++;
      for (const l of check.labels) stat.perClass[l.digit]++;
    }
    stat.rejectedTotal = Object.values(stat.rejected).reduce((a, b) => a + b, 0);
    report.sessions.push(stat);
    console.log(JSON.stringify({ id: stat.id, accepted: stat.accepted, rejected: stat.rejected, byKind: stat.byKind, perClass: stat.perClass }));
  }
  report.finishedAt = new Date().toISOString();
  const tag = (DRY ? "dry_" : "") + (HELDOUT ? "heldout" : "train");
  fs.writeFileSync(path.join(WORK, `hard_round3_${tag}.json`), JSON.stringify(report, null, 1));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
