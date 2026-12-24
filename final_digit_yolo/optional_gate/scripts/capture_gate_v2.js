// 门框第二版采集：覆盖偏心/斜视/贴边/遮挡门框，并补入右墙等困难背景；每个会话只进一个集合。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const DATA = process.env.GATE_OUT ? path.resolve(process.env.GATE_OUT) : path.join(PROJ, "data");
const URL = "http://127.0.0.1:8765/";
const W = 1280, H = 720, CX = 640, CY = 360;
const VIS_MIN = 0.50;
const GATE_INFO = [
  { gi: 0, name: "gate_left", x: -1.55, z: 2.0, yaw: -0.16 },
  { gi: 1, name: "gate_center", x: 0.09, z: 0.15, yaw: 0.24 },
  { gi: 2, name: "gate_right", x: 2.64, z: -1.65, yaw: -0.33 },
];
// train/val/test 使用不同随机种子与独立会话；mix 会话按 5:3:2 混合 aimed/roam/hard。
const SESSIONS = [
  { split: "train", id: "train_aimed_a", seed: 5101, count: 260, style: "aimed", waters: ["clear", "training", "overcast"] },
  { split: "train", id: "train_aimed_b", seed: 5202, count: 240, style: "aimed", waters: ["training", "overcast", "clear"] },
  { split: "train", id: "train_roam", seed: 5303, count: 180, style: "roam", waters: ["clear", "training", "overcast"] },
  { split: "train", id: "train_hard_bg", seed: 5404, count: 150, style: "hard", waters: ["overcast", "overcast", "training", "clear"] },
  { split: "val", id: "val_mix", seed: 6101, count: 130, style: "mix", waters: ["clear", "training", "overcast"] },
  { split: "test", id: "test_mix", seed: 7101, count: 130, style: "mix", waters: ["training", "overcast", "clear"] },
];
const OVERRIDE = process.env.GATE_PER_SESSION ? Number(process.env.GATE_PER_SESSION) : 0;

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// 前视相机位于机体局部 (0,0,-0.32)，机身绕 Y 旋转 -heading；forward=(sin h, 0, -cos h)。
function aimAt(x, z, y, gx, gz, gy) {
  let h = Math.atan2(gx - x, z - gz);
  for (let i = 0; i < 6; i++) {
    const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
    h = Math.atan2(gx - ex, ez - gz);
  }
  const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
  return { h, p: Math.atan2(gy - y, Math.hypot(gx - ex, gz - ez)) };
}

function sampleAimed(r, gi, water) {
  const g = GATE_INFO[gi];
  const u = r();
  const D = u < 0.22 ? 2.15 + r() * 1.05 : u < 0.68 ? 3.20 + r() * 2.10 : 5.30 + r() * 3.65;
  const az = (r() * 2 - 1) * 0.95;
  const x = clamp(g.x + Math.sin(az) * D, -4.35, 4.35);
  const z = clamp(g.z + Math.cos(az) * D, -9.3, 9.3);
  const y = 0.86 + r() * 0.74;
  const a = aimAt(x, z, y, g.x, g.z, 1.2);
  return {
    x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
    h: +(a.h + (r() * 2 - 1) * 0.26).toFixed(4),
    p: +clamp(a.p + (r() * 2 - 1) * 0.11, -0.45, 0.35).toFixed(4),
    water, target: g.name, target_distance: +D.toFixed(2),
  };
}

function sampleRoam(r, water) {
  const x = -4.05 + r() * 8.10, z = -9.05 + r() * 18.10, y = 0.86 + r() * 0.74;
  let gx, gy, gz;
  if (r() < 0.58) {
    const g = GATE_INFO[Math.floor(r() * 3)];
    gx = g.x; gy = 1.2; gz = g.z;
  } else {
    gx = -3.0 + r() * 6.0; gy = 0.25 + r() * 2.0; gz = -7.5 + r() * 14.5;
  }
  const a = aimAt(x, z, y, gx, gz, gy);
  return {
    x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
    h: +(a.h + (r() * 2 - 1) * 0.20).toFixed(4),
    p: +clamp(a.p + (r() * 2 - 1) * 0.09, -0.50, 0.35).toFixed(4),
    water, target: "roam", target_distance: +Math.hypot(x - gx, z - gz).toFixed(2),
  };
}

function sampleHard(r, water) {
  let x, y, z, gx, gy, gz;
  const u = r();
  if (u < 0.58) {
    // 水池右壁；相机在左/中部朝右看，右墙占据画面右侧或全部。
    x = -3.4 + r() * 4.4; z = -0.2 + r() * 8.6; y = 0.98 + r() * 0.58;
    gx = 4.97; gz = z - 2.8 + r() * 5.2; gy = 0.35 + r() * 1.75;
  } else if (u < 0.82) {
    // 前/后池壁。
    x = -3.6 + r() * 7.2; z = r() < 0.5 ? -8.9 + r() * 1.5 : 8.9 - r() * 1.5; y = 0.98 + r() * 0.58;
    gx = x - 2.2 + r() * 4.4; gy = 0.30 + r() * 1.80; gz = z < 0 ? -9.97 : 9.97;
  } else {
    // 左壁或角落。
    x = -3.8 + r() * 7.2; z = -8.8 + r() * 17.6; y = 0.98 + r() * 0.58;
    gx = -4.97; gz = z - 2.5 + r() * 5.0; gy = 0.30 + r() * 1.80;
  }
  const a = aimAt(x, z, y, gx, gz, gy);
  return {
    x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
    h: +(a.h + (r() * 2 - 1) * 0.11).toFixed(4),
    p: +clamp(a.p + (r() * 2 - 1) * 0.07, -0.60, 0.40).toFixed(4),
    water, target: "wall_bg", target_distance: +Math.hypot(x - gx, z - gz).toFixed(2),
  };
}

function normBox(b) {
  return [(b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H];
}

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
    const bbox = outOfFrame ? clipped : full;
    labels.push({
      gate_index: i, gate_name: GATE_INFO[i].name, bbox_xyxy: bbox, yolo: normBox(bbox),
      vis_ratio: +ratio.toFixed(3), visible_px: vis, total_px: tot,
      clipped: outOfFrame,
      full_bucket: !outOfFrame && full[0] >= 2 && full[1] >= 2 && full[2] <= W - 2 && full[3] <= H - 2 && ratio >= 0.80,
      gt: res.gt[i],
    });
  }
  return labels;
}

async function captureSession(page, sess, count) {
  const r = rng(sess.seed);
  const imgDir = path.join(DATA, "images", sess.split), lblDir = path.join(DATA, "labels", sess.split);
  fs.mkdirSync(imgDir, { recursive: true }); fs.mkdirSync(lblDir, { recursive: true });
  fs.mkdirSync(path.join(DATA, "captures"), { recursive: true });
  let attempt = 0, accepted = 0, positives = 0, background = 0, partialBoxes = 0, fullBoxes = 0;
  const rejected = {}, records = [];
  const maxAttempts = Math.max(count * 45, 900);
  const t0 = Date.now();
  while (accepted < count && attempt < maxAttempts) {
    attempt++;
    const water = sess.waters[(attempt - 1) % sess.waters.length];
    let branch = sess.style;
    if (sess.style === "mix") {
      const m = (attempt - 1) % 10;
      branch = m < 5 ? "aimed" : m < 8 ? "roam" : "hard";
    }
    let pose;
    if (branch === "aimed") pose = sampleAimed(r, accepted % 3, water);
    else if (branch === "roam") pose = sampleRoam(r, water);
    else pose = sampleHard(r, water);
    await page.evaluate((q) => window.__gate.setPose(q), pose);
    await page.waitForTimeout(35);
    const res = await page.evaluate(() => window.__gate.seg());
    const labels = validLabels(res);
    if (branch === "hard" && labels.length) { rejected.has_gate = (rejected.has_gate || 0) + 1; continue; }
    if (branch === "aimed" && !labels.length) { rejected.no_gate = (rejected.no_gate || 0) + 1; continue; }
    const name = `${sess.id}_${String(accepted).padStart(5, "0")}`;
    const kind = labels.length ? "positive" : "background";
    fs.writeFileSync(path.join(imgDir, name + ".jpg"), Buffer.from(res.img.split(",")[1], "base64"));
    fs.writeFileSync(path.join(lblDir, name + ".txt"), labels.map((l) => "0 " + l.yolo.map((v) => v.toFixed(6)).join(" ")).join("\n") + (labels.length ? "\n" : ""));
    records.push({ name, split: sess.split, session: sess.id, attempt, kind, branch, pose, labels, image_size: [W, H] });
    accepted++;
    if (kind === "positive") positives++; else background++;
    for (const l of labels) { if (l.full_bucket) fullBoxes++; if (l.clipped) partialBoxes++; }
    if (accepted % 40 === 0) console.log(`  ${sess.id}: ${accepted}/${count} accepted, attempts=${attempt}, rejected=${JSON.stringify(rejected)}, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  const meta = {
    session: sess.id, split: sess.split, style: sess.style, seed: sess.seed, requested: count, accepted, positives, background,
    attempts: attempt, rejected, boxes: fullBoxes + partialBoxes, full_boxes: fullBoxes, clipped_boxes: partialBoxes,
    images: records.map((x) => x.name + ".jpg"), records,
  };
  fs.writeFileSync(path.join(DATA, "captures", sess.id + ".json"), JSON.stringify(meta, null, 1));
  console.log(`[${sess.id}] accepted ${accepted}/${count}, attempts ${attempt}, pos ${positives}, bg ${background}, rejected ${JSON.stringify(rejected)}, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  if (accepted < count) throw new Error(`session ${sess.id} only accepted ${accepted}/${count} in ${attempt} attempts`);
  return meta;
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
  await page.evaluate(() => {
    window.__gate = {
      fx: 640 / Math.tan(40 * Math.PI / 180),
      frame: { hx: 0.778, y0: 0.572, y1: 1.828, hz: 0.028 },
      frameColors: [0xd33115, 0x182225, 0xe3e6d9],
      setPose(p) {
        halt(); water.value = p.water; updateConditions(); view = "front";
        body.position.set(p.x, p.y, p.z); heading = p.h; pitch = p.p;
        body.rotation.order = "YXZ"; body.rotation.set(p.p, -p.h, 0);
      },
      seg() {
        const gates = [gate, gate2, gate3];
        const W = 1280, H = 720;
        const saved = [];
        sea.traverse((o) => saved.push([o, o.visible, o.material]));
        const oldBg = sea.background;
        for (const s of saved) s[0].visible = false;
        sea.visible = true; course.visible = true;
        sea.background = new THREE.Color(0x000000);
        const cols = [0xff0000, 0x00ff00, 0x0000ff];
        const mats = cols.map((c) => new THREE.MeshBasicMaterial({ color: c }));
        const black = new THREE.MeshBasicMaterial({ color: 0x000000 });
        const F = window.__gate.frame, FC = window.__gate.frameColors;
        gates.forEach((g, gi) => {
          g.visible = true;
          g.traverse((o) => {
            if (!o.isMesh || o.geometry.type === "PlaneGeometry") return;
            const hex = o.material && o.material.color ? o.material.color.getHex() : -1;
            if (!FC.includes(hex)) return;
            const c = new THREE.Vector3(); o.getWorldPosition(c);
            if (c.y < 0.55) return;
            o.visible = true; o.material = mats[gi];
          });
        });
        extras.visible = true;
        extras.traverse((o) => { o.visible = true; if (o.isMesh) o.material = black; });
        sea.updateMatrixWorld(true); eye.updateMatrixWorld(true);
        const gl = renderer.getContext();
        const px = new Uint8Array(W * H * 4);
        function readStats() {
          renderer.setRenderTarget(null);
          renderer.render(sea, eye);
          gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
          const st = [0, 1, 2].map(() => ({ cnt: 0, minx: W, miny: H, maxx: -1, maxy: -1 }));
          for (let y = 0; y < H; y++) {
            const base = y * W * 4, py = H - 1 - y;
            for (let x = 0; x < W; x++) {
              const i = base + x * 4, r = px[i], g = px[i + 1], b = px[i + 2];
              let gi = -1;
              if (r > 40 && r > g * 1.6 && r > b * 1.6) gi = 0;
              else if (g > 40 && g > r * 1.6 && g > b * 1.6) gi = 1;
              else if (b > 40 && b > r * 1.6 && b > g * 1.6) gi = 2;
              if (gi >= 0) { const s = st[gi]; s.cnt++; if (x < s.minx) s.minx = x; if (x > s.maxx) s.maxx = x; if (py < s.miny) s.miny = py; if (py > s.maxy) s.maxy = py; }
            }
          }
          return st.map((s) => ({ cnt: s.cnt, bbox: s.cnt ? [s.minx, s.miny, s.maxx + 1, s.maxy + 1] : null }));
        }
        const vis = readStats();
        extras.visible = false;
        const tot = readStats();
        const full = [], gt = [];
        for (const g of gates) {
          const xs = [], ys = [];
          for (const lx of [-F.hx, F.hx]) for (const ly of [F.y0, F.y1]) for (const lz of [-F.hz, F.hz]) {
            const v = new THREE.Vector3(lx, ly, lz).applyMatrix4(g.matrixWorld).project(eye);
            xs.push((v.x + 1) / 2 * W); ys.push((1 - v.y) / 2 * H);
          }
          full.push([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)].map((v) => +v.toFixed(1)));
          const c = new THREE.Vector3(0, 1.2, 0).applyMatrix4(g.matrixWorld);
          const cc = c.clone(); eye.worldToLocal(cc);
          gt.push({ depth: +(-cc.z).toFixed(4), theta: +(Math.atan2(cc.x, -cc.z) * 180 / Math.PI).toFixed(3) });
        }
        for (const [o, v, m] of saved) { o.visible = v; if (m !== undefined) o.material = m; }
        sea.background = oldBg;
        updateConditions(); viewpoint(); time.value = performance.now() / 1000; renderWater();
        const img = cam.toDataURL("image/jpeg", 0.93);
        return { img, vis, tot, full, gt };
      },
    };
  });
  const summary = { version: 2, createdAt: new Date().toISOString(), site: URL, width: W, height: H, fx: +(CX / Math.tan(40 * Math.PI / 180)).toFixed(3), cx: CX, cy: CY, vis_min: VIS_MIN, sessions: [] };
  for (const sess of SESSIONS) {
    const count = OVERRIDE || sess.count;
    const meta = await captureSession(page, sess, count);
    summary.sessions.push({ id: meta.session, split: meta.split, style: meta.style, seed: meta.seed, accepted: meta.accepted, positives: meta.positives, background: meta.background, boxes: meta.boxes, full_boxes: meta.full_boxes, clipped_boxes: meta.clipped_boxes, attempts: meta.attempts, rejected: meta.rejected });
  }
  fs.writeFileSync(path.join(DATA, "capture_summary.json"), JSON.stringify(summary, null, 1));
  console.log("wrote", path.join(DATA, "capture_summary.json"));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
