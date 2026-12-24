// 可选门框：独立于 train/val/test 的推理视频采集（3 段连续录像，各 24s，逐帧保存原图与几何真值）。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const RAW = path.join(ROOT, "_work", "optional_gate", "video_raw_v5");
const URL = "http://127.0.0.1:8765/";
const FPS = 24;

  const W = 1280, H = 720;
  const GATE_INFO = [
    { gi: 0, name: "gate_left", x: -1.55, z: 2.0, yaw: -0.16 },
    { gi: 1, name: "gate_center", x: 0.09, z: 0.15, yaw: 0.24 },
    { gi: 2, name: "gate_right", x: 2.64, z: -1.65, yaw: -0.33 },
  ];
  const CHAPTERS = [
    { id: "01_clear", water: "clear", seconds: 24, keys: [
      [0.00, [0.55, 1.32, 7.10], [0.24, 1.20, 0.45]],
      [0.16, [-0.75, 1.30, 5.70], [0.50, 1.22, -0.20]],
      [0.30, [0.95, 1.28, 3.55], [0.09, 1.22, 0.05]],
      [0.44, [1.72, 1.23, 2.35], [2.62, 1.20, -1.55]],
      [0.58, [1.55, 1.22, 1.55], [2.64, 1.20, -1.65]],
      [0.70, [1.05, 1.30, 4.20], [0.35, 1.22, 0.10]],
      [0.84, [-1.75, 1.25, 4.85], [-1.55, 1.20, 2.00]],
      [1.00, [-0.95, 1.34, 6.20], [-0.35, 1.22, 0.85]],
    ]},
    { id: "02_training", water: "training", seconds: 24, keys: [
      [0.00, [-0.25, 1.36, 6.85], [0.25, 1.22, 0.20]],
      [0.15, [1.25, 1.30, 4.95], [1.35, 1.20, -0.35]],
      [0.29, [1.68, 1.25, 2.55], [2.64, 1.20, -1.65]],
      [0.43, [1.55, 1.21, 1.40], [2.64, 1.20, -1.65]],
      [0.56, [0.75, 1.29, 3.10], [0.09, 1.20, 0.15]],
      [0.70, [-1.95, 1.24, 5.35], [-1.55, 1.20, 2.00]],
      [0.84, [-0.95, 1.31, 3.60], [-0.65, 1.20, 1.15]],
      [1.00, [0.40, 1.36, 6.60], [0.05, 1.22, 0.15]],
    ]},
    { id: "03_overcast", water: "overcast", seconds: 24, keys: [
      [0.00, [0.10, 1.35, 7.25], [0.15, 1.20, 0.20]],
      [0.16, [-1.55, 1.27, 4.40], [-1.55, 1.20, 2.00]],
      [0.31, [-2.00, 1.23, 5.40], [-1.55, 1.20, 2.00]],
      [0.45, [-0.40, 1.30, 3.05], [0.09, 1.20, 0.15]],
      [0.59, [0.80, 1.27, 3.35], [0.09, 1.20, 0.15]],
      [0.73, [1.62, 1.24, 2.15], [2.64, 1.20, -1.65]],
      [0.87, [1.55, 1.22, 1.36], [2.64, 1.20, -1.65]],
      [1.00, [0.65, 1.37, 6.75], [0.05, 1.22, 0.15]],
    ]},
  ];
  const DRY = process.env.VIDEO_DRY === "1";

  function cr(p0, p1, p2, p3, u) {
    const u2 = u * u, u3 = u2 * u;
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3);
  }
  function sampleKey(keys, t) {
    let k = 0;
    while (k < keys.length - 2 && t > keys[k + 1][0]) k++;
    const t1 = keys[k][0], t2 = keys[k + 1][0], u = Math.max(0, Math.min(1, (t - t1) / (t2 - t1)));
    const p0 = keys[Math.max(0, k - 1)][1], p1 = keys[k][1], p2 = keys[k + 1][1], p3 = keys[Math.min(keys.length - 1, k + 2)][1];
    const look0 = keys[Math.max(0, k - 1)][2], look1 = keys[k][2], look2 = keys[k + 1][2], look3 = keys[Math.min(keys.length - 1, k + 2)][2];
    return {
      pos: p1.map((_, j) => cr(p0[j], p1[j], p2[j], p3[j], u)),
      look: look1.map((_, j) => cr(look0[j], look1[j], look2[j], look3[j], u)),
    };
  }
  function aim(x, z, y, gx, gz, gy) {
    let h = Math.atan2(gx - x, z - gz);
    for (let i = 0; i < 6; i++) {
      const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
      h = Math.atan2(gx - ex, ez - gz);
    }
    return { h, p: Math.atan2(gy - y, Math.hypot(gx - x, gz - z)) };
  }
  function poseAt(ch, t) {
    const { pos, look } = sampleKey(ch.keys, t);
    const x = Math.max(-4.3, Math.min(4.3, pos[0])), y = Math.max(0.85, Math.min(1.7, pos[1])), z = Math.max(-9.2, Math.min(9.2, pos[2]));
    const { h, p } = aim(x, z, y, look[0], look[2], look[1]);
    return { x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3), h: +h.toFixed(4), p: +p.toFixed(4), water: ch.water };
  }
  function gateRecords(res) {
    const out = [];
    const W = 1280, H = 720;
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    for (let i = 0; i < 3; i++) {
      const tot = res.tot[i].cnt, vis = res.vis[i].cnt;
      if (tot < 80 || vis < 80) continue;
      const ratio = vis / tot;
      if (ratio < 0.50) continue;
      const full = res.full[i].map((v) => Math.round(v));
      const clipped = [clamp(full[0], 0, W), clamp(full[1], 0, H), clamp(full[2], 0, W), clamp(full[3], 0, H)];
      const outOfFrame = full[0] < 0.5 || full[1] < 0.5 || full[2] > W - 0.5 || full[3] > H - 0.5;
      const cw = clipped[2] - clipped[0], ch = clipped[3] - clipped[1];
      const fullW = Math.max(1, full[2] - full[0]), fullH = Math.max(1, full[3] - full[1]);
      if (cw < 12 || ch < 20) continue;
      if (outOfFrame && (cw * ch) / (fullW * fullH) < 0.18) continue;
      out.push({ gate_index: i, gate_name: GATE_INFO[i].name, bbox_xyxy: outOfFrame ? clipped : full, clipped: outOfFrame, vis_ratio: +ratio.toFixed(3), total_px: tot, visible_px: vis, depth: res.gt[i].depth, theta: res.gt[i].theta });
    }
    return out;
  }

  (async () => {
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
﻿  await page.evaluate(() => {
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
        // 恢复
        for (const [o, v, m] of saved) { o.visible = v; if (m !== undefined) o.material = m; }
        sea.background = oldBg;
        updateConditions(); viewpoint(); time.value = performance.now() / 1000; renderWater();
        const img = cam.toDataURL("image/jpeg", 0.93);
        return { img, vis, tot, full, gt };
      },
    };
  });
    const summary = { createdAt: new Date().toISOString(), fps: FPS, width: W, height: H, fx: +(640 / Math.tan(40 * Math.PI / 180)).toFixed(3), dry: DRY, chapters: [] };
    for (const ch of CHAPTERS) {
      const n = ch.seconds * FPS;
      const framesDir = path.join(RAW, ch.id, "frames");
      if (!DRY) { fs.mkdirSync(framesDir, { recursive: true }); for (const f of fs.readdirSync(framesDir)) if (f.endsWith(".jpg")) fs.unlinkSync(path.join(framesDir, f)); }
      const gtFile = DRY ? null : path.join(RAW, ch.id, "gt.jsonl");
      if (gtFile && fs.existsSync(gtFile)) fs.unlinkSync(gtFile);
      let fully = 0, partially = 0, totalGates = 0, minGates = 9, maxGates = 0;
      const perGate = [0, 0, 0], perGateFull = [0, 0, 0];
      const t0 = Date.now();
      for (let i = 0; i < n; i++) {
        if (DRY && i % 12 !== 0 && i !== n - 1) continue;
        const t = i / (n - 1);
        const pose = poseAt(ch, t);
        await page.evaluate((q) => window.__gate.setPose(q), pose);
        await page.waitForTimeout(20);
        const res = await page.evaluate(() => window.__gate.seg());
        const gates = gateRecords(res);
        if (DRY && gates.length === 0) console.log("ZERO", ch.id, i, t.toFixed(3), JSON.stringify(pose));
        if (DRY && gates.length > 0 && gates.every((g) => !(g.bbox_xyxy[0] >= 2 && g.bbox_xyxy[1] >= 2 && g.bbox_xyxy[2] <= W - 2 && g.bbox_xyxy[3] <= H - 2))) console.log("NOPARTIAL", ch.id, i, t.toFixed(3), JSON.stringify(pose));
        totalGates += gates.length; minGates = Math.min(minGates, gates.length); maxGates = Math.max(maxGates, gates.length);
        for (const g of gates) {
          perGate[g.gate_index]++;
          const inside = g.bbox_xyxy[0] >= 2 && g.bbox_xyxy[1] >= 2 && g.bbox_xyxy[2] <= W - 2 && g.bbox_xyxy[3] <= H - 2;
          const full = inside && g.vis_ratio >= 0.80;
          if (full) { fully++; perGateFull[g.gate_index]++; } else partially++;
        }
        if (!DRY) {
          fs.writeFileSync(path.join(framesDir, String(i).padStart(6, "0") + ".jpg"), Buffer.from(res.img.split(",")[1], "base64"));
          fs.appendFileSync(gtFile, JSON.stringify({ frame: i, time_s: +(i / FPS).toFixed(4), chapter: ch.id, water: ch.water, pose, gates }) + "\n");
        }
        if (i % 120 === 0) console.log(`  ${ch.id} frame ${i}/${n}`);
      }
      const stat = { id: ch.id, water: ch.water, seconds: ch.seconds, frames: n, sampled: DRY ? Math.ceil(n / 12) + 1 : n, totalGates, minGates, maxGates, fullyVisible: fully, partialOrOccluded: partially, perGate, perGateFullyVisible: perGateFull, secondsElapsed: +((Date.now() - t0) / 1000).toFixed(1) };
      console.log("chapter", JSON.stringify(stat));
      summary.chapters.push(stat);
    }
    if (!DRY) fs.writeFileSync(path.join(RAW, "video_summary.json"), JSON.stringify(summary, null, 1));
    await browser.close();
  })().catch((e) => { console.error(e); process.exit(1); });
