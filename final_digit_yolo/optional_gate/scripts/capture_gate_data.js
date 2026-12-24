// 可选门框：从站点 gates 场景按独立采集会话采样；几何外沿投影作框，分割掩膜检查遮挡与截断。
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const PROJ = path.join(ROOT, "final_digit_yolo", "optional_gate");
const DATA = path.join(PROJ, "data");
const URL = "http://127.0.0.1:8765/";

  const W = 1280, H = 720, CX = 640, CY = 360;
  const GATE_INFO = [
    { gi: 0, name: "gate_left", x: -1.55, z: 2.0, yaw: -0.16 },
    { gi: 1, name: "gate_center", x: 0.09, z: 0.15, yaw: 0.24 },
    { gi: 2, name: "gate_right", x: 2.64, z: -1.65, yaw: -0.33 },
  ];
  // 独立采集会话；同一会话只进一个集合。train_a/train_b 是两段训练采集，val_a/test_a 各自独立。
  const SESSIONS = [
    { split: "train", id: "train_a", seed: 1101, count: 230, waters: ["clear", "training", "clear", "overcast", "training"] },
    { split: "train", id: "train_b", seed: 1202, count: 230, waters: ["training", "overcast", "clear", "training", "overcast"] },
    { split: "val", id: "val_a", seed: 2101, count: 85, waters: ["training", "clear", "overcast"] },
    { split: "test", id: "test_a", seed: 3101, count: 80, waters: ["clear", "overcast", "training"] },
  ];
  const OVERRIDE = process.env.GATE_PER_SESSION ? Number(process.env.GATE_PER_SESSION) : 0;

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  // 前视相机位于机体局部 (0,0,-0.32)，机身绕 Y 旋转 -heading；forward=(sin h, 0, -cos h)。
  function aim(x, z, y, gx, gz, ty) {
    let h = Math.atan2(gx - x, z - gz);
    for (let i = 0; i < 5; i++) {
      const ex = x + 0.32 * Math.sin(h), ez = z - 0.32 * Math.cos(h);
      h = Math.atan2(gx - ex, ez - gz);
    }
    return { h, p: Math.atan2(ty - y, Math.hypot(gx - x, gz - z)) };
  }

  function samplePose(r, gi, water) {
    const g = GATE_INFO[gi];
    const u = r();
    const D = u < 0.30 ? 2.7 + r() * 0.9 : u < 0.72 ? 3.6 + r() * 1.4 : 5.0 + r() * 1.7;
    const az = (r() * 2 - 1) * 0.62;
    const x = Math.max(-4.2, Math.min(4.2, g.x + Math.sin(az) * D));
    const z = Math.max(-9.2, Math.min(9.2, g.z + Math.cos(az) * D));
    const y = 0.92 + r() * 0.62;
    const { h, p } = aim(x, z, y, g.x, g.z, 1.2);
    return {
      x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
      h: +(h + (r() - 0.5) * 0.13).toFixed(4), p: +(p + (r() - 0.5) * 0.09).toFixed(4),
      water, target: g.name, target_distance: +D.toFixed(2),
    };
  }

  function sampleWide(r, water) {
    const x = -0.8 + r() * 2.0, z = 4.7 + r() * 1.9, y = 1.15 + r() * 0.35;
    const gx = 0.25, gz = -0.3;
    const h = Math.atan2(gx - x, z - gz);
    return {
      x: +x.toFixed(3), y: +y.toFixed(3), z: +z.toFixed(3),
      h: +(h + (r() - 0.5) * 0.10).toFixed(4), p: +(Math.atan2(1.2 - y, Math.hypot(gx - x, z - gz)) + (r() - 0.5) * 0.04).toFixed(4),
      water, target: "wide_multi", target_distance: +Math.hypot(x - gx, z - gz).toFixed(2),
    };
  }

  function normBox(b) {
    const x1 = Math.max(0, Math.min(W - 1, b[0])), y1 = Math.max(0, Math.min(H - 1, b[1]));
    const x2 = Math.max(0, Math.min(W - 1, b[2])), y2 = Math.max(0, Math.min(H - 1, b[3]));
    return [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H];
  }

  async function captureSession(page, sess, count) {
    const r = rng(sess.seed);
    const imgDir = path.join(DATA, "images", sess.split), lblDir = path.join(DATA, "labels", sess.split);
    fs.mkdirSync(imgDir, { recursive: true }); fs.mkdirSync(lblDir, { recursive: true });
    fs.mkdirSync(path.join(DATA, "captures"), { recursive: true });
    let attempt = 0, accepted = 0;
    const rejected = {}, records = [];
    const maxAttempts = Math.max(count * 20, 400);
    const t0 = Date.now();
    while (accepted < count && attempt < maxAttempts) {
      attempt++;
      const gi = accepted % 3;
      const water = sess.waters[(attempt - 1) % sess.waters.length];
      const pose = ((attempt - 1) % 7 === 6) ? sampleWide(r, water) : samplePose(r, gi, water);
      await page.evaluate((q) => window.__gate.setPose(q), pose);
      await page.waitForTimeout(45);
      const res = await page.evaluate(() => window.__gate.seg());
      const labels = [], reasons = [];
      for (let i = 0; i < 3; i++) {
        const tot = res.tot[i].cnt, vis = res.vis[i].cnt;
        if (tot === 0) continue; // 分割掩膜完全不可见，视为不在画面内
        if (tot < 80) { reasons.push(i + ":sliver"); continue; }
        const ratio = vis / tot;
        const b = res.full[i].map((v) => Math.round(v));
        if (ratio < 0.80) reasons.push(i + ":occluded");
        else if (b[0] < 2 || b[1] < 2 || b[2] > W - 2 || b[3] > H - 2) reasons.push(i + ":clipped");
        else if (b[2] - b[0] < 10 || b[3] - b[1] < 10) reasons.push(i + ":tiny");
        else labels.push({ gate_index: i, gate_name: GATE_INFO[i].name, bbox_xyxy: b, yolo: normBox(b), vis_ratio: +ratio.toFixed(3), gt: res.gt[i] });
      }
      if (reasons.length || !labels.length) {
        const key = reasons.length ? [...new Set(reasons.map((s) => s.split(":")[1]))].sort().join("+") : "nogate";
        rejected[key] = (rejected[key] || 0) + 1;
        continue;
      }
      const name = `${sess.id}_${String(accepted).padStart(5, "0")}`;
      fs.writeFileSync(path.join(imgDir, name + ".jpg"), Buffer.from(res.img.split(",")[1], "base64"));
      fs.writeFileSync(path.join(lblDir, name + ".txt"), labels.map((l) => "0 " + l.yolo.map((v) => v.toFixed(6)).join(" ")).join("\n") + "\n");
      records.push({ name, split: sess.split, session: sess.id, attempt, pose, labels, image_size: [W, H] });
      accepted++;
      if (accepted % 40 === 0) console.log(`  ${sess.id}: ${accepted}/${count} accepted, attempts=${attempt}, rejected=${JSON.stringify(rejected)}, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    }
    const meta = {
      session: sess.id, split: sess.split, seed: sess.seed, requested: count, accepted, attempts: attempt,
      rejected, images: records.map((x) => x.name + ".jpg"), records,
    };
    fs.writeFileSync(path.join(DATA, "captures", sess.id + ".json"), JSON.stringify(meta, null, 1));
    console.log(`[${sess.id}] accepted ${accepted}/${count}, attempts ${attempt}, rejected ${JSON.stringify(rejected)}, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    if (accepted < count) throw new Error(`session ${sess.id} only accepted ${accepted}/${count} in ${attempt} attempts`);
    return meta;
  }

  (async () => {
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


    const summary = { createdAt: new Date().toISOString(), site: URL, width: W, height: H, fx: +(CX / Math.tan(40 * Math.PI / 180)).toFixed(3), cx: CX, cy: CY, sessions: [] };
    for (const sess of SESSIONS) {
      const count = OVERRIDE || sess.count;
      const meta = await captureSession(page, sess, count);
      summary.sessions.push({ id: meta.session, split: meta.split, seed: meta.seed, accepted: meta.accepted, attempts: meta.attempts, rejected: meta.rejected });
    }
    fs.writeFileSync(path.join(DATA, "capture_summary.json"), JSON.stringify(summary, null, 1));
    console.log("wrote", path.join(DATA, "capture_summary.json"));
    await browser.close();
  })().catch((e) => { console.error(e); process.exit(1); });
