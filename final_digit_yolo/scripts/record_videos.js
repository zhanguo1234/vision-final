// 录制最终推理用的 5 段完整原始视频（1280x720@30fps），并逐帧保存投影 GT 框供覆盖统计。
// 用法：node record_videos.js --plan   （只算覆盖，不出帧）
//       node record_videos.js --capture [--only vid_01,vid_02]
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const { spawnSync } = require("child_process");

const ROOT = "C:\\Users\\fgz\\Desktop\\rbwokd";
const URL = process.env.SITE_URL || "http://127.0.0.1:8765/";
const OUT = path.join(ROOT, "final_digit_yolo", "videos");
const WORK = path.join(ROOT, "_work", "videos");
const FFMPEG = "D:\\ffmpeg\\bin\\ffmpeg.exe";
const W = 1280, H = 720, FPS = 30;
const ARGS = process.argv.slice(2);
const PLAN_ONLY = ARGS.includes("--plan");
const CAPTURE = ARGS.includes("--capture");
const ONLY = ARGS.includes("--only") ? ARGS[ARGS.indexOf("--only") + 1].split(",") : null;

// 与采集脚本一致的数字印刷 UV（6/9 含下划线）
const DIGIT_UV = [
  [0.328125, 0.233073, 0.666667, 0.764323], [0.352865, 0.233073, 0.585938, 0.766927],
  [0.312500, 0.233073, 0.669271, 0.766927], [0.325521, 0.233073, 0.670573, 0.764323],
  [0.307292, 0.233073, 0.688802, 0.766927], [0.330729, 0.242188, 0.679688, 0.764323],
  [0.329427, 0.233073, 0.675781, 0.835938], [0.325521, 0.242188, 0.673177, 0.766927],
  [0.328125, 0.233073, 0.669271, 0.764323], [0.321615, 0.233073, 0.667969, 0.835938]
];
const PAD = 0.0015;

// 5 段新录制素材：顺序、随机倾角种子、水况与轨迹参数都与训练/验证/测试集不同。
const VIDEOS = [
  { id: "vid_01", name: "clear", water: "clear", order: [2, 8, 0, 5, 9, 3, 7, 1, 6, 4], seed: 101, k: 0,
    largeDx: [-0.16, 0.0, 0.15, -0.11, 0.10], largePitch: [0.05, 0.10, 0.02, 0.08, 0.04],
    medDx: [0.19, 0.0, -0.19, 0.12, -0.12], medPitch: [0.07, 0.11, 0.04, 0.09], obDx: [0.06, -0.05, 0.04], obYaw: [0.10, -0.08, 0.05], obPitchAdd: [0.0, 0.03, -0.02], obliqueIdx: [7, 6, 5, 4, 3, 2, 1] },
  { id: "vid_02", name: "green", water: "green", order: [6, 9, 1, 4, 0, 7, 2, 8, 5, 3], seed: 202, k: 1,
    largeDx: [0.17, -0.14, 0.0, 0.10, -0.11], largePitch: [0.03, 0.09, 0.05, 0.01, 0.07],
    medDx: [-0.18, 0.12, 0.0, 0.20, -0.11], medPitch: [0.05, 0.08, 0.12, 0.03], obDx: [-0.05, 0.06, -0.03], obYaw: [-0.09, 0.11, -0.04], obPitchAdd: [0.02, -0.01, 0.03], obliqueIdx: [8, 7, 6, 5, 4, 3, 2] },
  { id: "vid_03", name: "overcast", water: "overcast", order: [9, 6, 3, 0, 8, 5, 2, 7, 4, 1], seed: 303, k: 2,
    largeDx: [-0.11, 0.15, -0.16, 0.0, 0.11], largePitch: [0.07, 0.02, 0.10, 0.05, 0.0],
    medDx: [0.13, -0.20, 0.19, 0.0, -0.12], medPitch: [0.10, 0.04, 0.07, 0.12], obDx: [0.05, 0.02, -0.06], obYaw: [0.07, -0.11, 0.09], obPitchAdd: [-0.01, 0.02, 0.0], obliqueIdx: [7, 6, 5, 4, 3, 2, 1] },
  { id: "vid_04", name: "training", water: "training", order: [4, 1, 7, 3, 9, 2, 6, 0, 8, 5], seed: 404, k: 3,
    largeDx: [0.0, -0.16, 0.12, -0.15, 0.16], largePitch: [0.09, 0.04, 0.07, 0.01, 0.06],
    medDx: [-0.12, 0.18, 0.0, -0.20, 0.11], medPitch: [0.06, 0.12, 0.03, 0.08], obDx: [-0.06, 0.04, 0.05], obYaw: [-0.10, 0.06, 0.09], obPitchAdd: [0.01, 0.03, -0.02], obliqueIdx: [8, 7, 6, 5, 4, 3, 2] },
  { id: "vid_05", name: "green_b", water: "green", order: [8, 5, 2, 9, 6, 0, 3, 7, 1, 4], seed: 505, k: 4,
    largeDx: [0.15, 0.02, -0.15, 0.11, -0.10], largePitch: [0.04, 0.08, 0.03, 0.10, 0.05],
    medDx: [0.20, -0.16, 0.0, 0.12, -0.20], medPitch: [0.08, 0.03, 0.11, 0.06], obDx: [0.05, -0.06, 0.03], obYaw: [0.09, -0.07, -0.10], obPitchAdd: [0.02, 0.0, 0.03], obliqueIdx: [7, 6, 5, 4, 3, 2, 1] }
];

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const ease = t => t * t * (3 - 2 * t);
const lerp = (a, b, t) => a + (b - a) * t;
const round = (v, n = 4) => +v.toFixed(n);

function buildStops(centers, cfg) {
  const stops = [];
  const c = i => centers[i];
  for (let i = 0; i < 10; i++) {
    const offx = cfg.largeDx[i % cfg.largeDx.length];
    const Hh = 0.56 + 0.045 * ((i * 3 + cfg.k) % 5);
    const offz = 0.07 + 0.02 * ((i + cfg.k) % 3);
    const p = cfg.largePitch[(i + cfg.k) % cfg.largePitch.length];
    stops.push({ phase: "L", i, digit: cfg.order[i], pose: { x: c(i)[0] + offx, y: Hh + 0.199, z: c(i)[2] + offz, h: 0, p }, hold: 13, kind: "large" });
  }
  for (let j = 0; j < 10; j++) {
    const i = 9 - j;
    const offx = cfg.medDx[j % cfg.medDx.length];
    const Hh = 0.94 + 0.04 * ((j * 2 + cfg.k) % 4);
    const offz = 0.06 + 0.02 * ((j + 1) % 3);
    const p = cfg.medPitch[j % cfg.medPitch.length];
    stops.push({ phase: "M", i, digit: cfg.order[i], pose: { x: c(i)[0] + offx, y: Hh + 0.199, z: c(i)[2] + offz, h: 0, p }, hold: 12, kind: "medium" });
  }
  for (let i = 0; i < 10; i++) {
    const Hh = 2.02 + 0.04 * ((i + cfg.k) % 3);
    const offz = 0.02 + 0.015 * (i % 2);
    stops.push({ phase: "H", i, digit: cfg.order[i], pose: { x: c(i)[0], y: Hh + 0.199, z: c(i)[2] + offz, h: 0, p: 0.02 + 0.008 * ((i + cfg.k) % 3) }, hold: 10, kind: "high" });
  }
  cfg.obliqueIdx.forEach((i, j) => {
    const offx = cfg.obDx[j % cfg.obDx.length];
    const offz = 0.62 + 0.05 * ((j + cfg.k) % 3);
    const Hh = 1.42 + 0.04 * (j % 3);
    const p = Math.atan2(offz, Hh) + cfg.obPitchAdd[j % cfg.obPitchAdd.length];
    const h = Math.atan2(-offx, offz) + cfg.obYaw[j % cfg.obYaw.length];
    stops.push({ phase: "O", i, digit: cfg.order[i], pose: { x: c(i)[0] + offx, y: Hh + 0.199, z: c(i)[2] + offz, h, p }, hold: 11, kind: "oblique" });
  });
  return stops;
}

function buildFrames(stops) {
  const frames = [];
  const keys = ["x", "y", "z", "h", "p"];
  const push = (pose, meta) => frames.push({ pose: { x: round(pose.x), y: round(pose.y), z: round(pose.z), h: round(pose.h), p: round(pose.p) }, ...meta });
  for (let s = 0; s < stops.length; s++) {
    const st = stops[s];
    // 停留段：加很小的匀速前移+正弦横漂，画面不会完全冻结
    for (let k = 0; k < st.hold; k++) {
      const t = st.hold > 1 ? k / (st.hold - 1) : 0;
      const pose = { ...st.pose };
      pose.z -= 0.025 * t;
      pose.x += 0.006 * Math.sin(Math.PI * 2 * t + s * 0.7);
      push(pose, { phase: st.phase, stop: s, digit: st.digit, i: st.i, kind: st.kind, local: k, hold: st.hold, transition: false });
    }
    if (s === stops.length - 1) break;
    const nx = stops[s + 1];
    let n;
    if (st.phase !== nx.phase) n = st.phase === "H" ? 24 : 18;
    else n = st.phase === "L" ? 11 : st.phase === "M" ? 12 : st.phase === "H" ? 11 : 11;
    for (let k = 1; k <= n; k++) {
      const t = ease(k / (n + 1));
      const pose = {};
      for (const key of keys) pose[key] = lerp(st.pose[key], nx.pose[key], t);
      push(pose, { phase: st.phase + ">" + nx.phase, stop: s, digit: null, i: null, kind: "transition", local: k, hold: n, transition: true });
    }
  }
  return frames;
}

function statsForVideo(vid, frames) {
  const byClass = Array.from({ length: 10 }, () => ({ frames: 0, complete: 0, sizes: {}, pos: {}, keys: new Set(), heights: [], widths: [], detFrames: 0 }));
  let multi = 0, completeFrames = 0, anyFrames = 0;
  for (const f of frames) {
    const comp = f.boxes.filter(b => b.full);
    if (comp.length) anyFrames++;
    if (comp.length >= 2) multi++;
    if (comp.length >= 1) completeFrames++;
    for (const b of comp) {
      const c = byClass[b.digit];
      c.frames++; c.complete++;
      const hgt = b.y2 - b.y1, wid = b.x2 - b.x1;
      const sz = hgt >= 55 ? "L" : hgt >= 30 ? "M" : "S";
      const cx = (b.x1 + b.x2) / 2 / W, cy = (b.y1 + b.y2) / 2 / H;
      const px = cx < 0.4 ? "left" : cx > 0.6 ? "right" : "center";
      const py = cy < 0.35 ? "top" : cy > 0.65 ? "bottom" : "mid";
      c.sizes[sz] = (c.sizes[sz] || 0) + 1;
      c.pos[px] = (c.pos[px] || 0) + 1;
      c.keys.add(sz + "/" + px);
      c.heights.push(Math.round(hgt)); c.widths.push(Math.round(wid));
    }
  }
  return { byClass, multi, completeFrames, anyFrames };
}

(async () => {
  const browser = await chromium.launch({ executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", headless: true, args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"] });
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on("pageerror", e => console.log("PAGEERROR", String(e).slice(0, 300)));
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(1800);
  const gl = await page.evaluate(() => { const g = renderer.getContext(); const e = g.getExtension("WEBGL_debug_renderer_info"); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : "?"; });
  console.log("GL:", gl);
  if (!gl.includes("NVIDIA")) throw new Error("WebGL is not on NVIDIA GPU");
  await page.evaluate(({ uv, pad }) => {
    window.__DIGIT_UV = uv; window.__PAD = pad;
    window.__project = (pose) => {
      body.position.set(pose.x, pose.y, pose.z); heading = pose.h; pitch = pose.p;
      body.rotation.order = "YXZ"; body.rotation.set(pitch, -heading, 0);
      viewpoint(); // 把下视相机挂点同步到新的 body 位姿
      sea.updateMatrixWorld(true); eye.updateMatrixWorld(true);
      const all = [];
      for (let i = 0; i < cards.length; i++) {
        const d = order[i], u = window.__DIGIT_UV[d], face = cards[i].children[1];
        const x0 = (u[0] - 0.5) * 0.112 - window.__PAD, x1 = (u[2] - 0.5) * 0.112 + window.__PAD;
        const yTop = (0.5 - u[1]) * 0.095 + window.__PAD, yBot = (0.5 - u[3]) * 0.095 - window.__PAD;
        const pts = [[x0, yTop], [x1, yTop], [x1, yBot], [x0, yBot]].map(([lx, ly]) => {
          const v = new THREE.Vector3(lx, ly, 0).applyMatrix4(face.matrixWorld).project(eye);
          return [(v.x + 1) / 2 * 1280, (1 - v.y) / 2 * 720];
        });
        const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
        all.push({ digit: d, i, x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) });
      }
      return all.map(b => {
        const x1 = Math.max(0, b.x1), y1 = Math.max(0, b.y1), x2 = Math.min(1280, b.x2), y2 = Math.min(720, b.y2);
        const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1), area = (b.x2 - b.x1) * (b.y2 - b.y1);
        const vis = area > 0 ? iw * ih / area : 0;
        return { digit: b.digit, x1: +b.x1.toFixed(1), y1: +b.y1.toFixed(1), x2: +b.x2.toFixed(1), y2: +b.y2.toFixed(1),
          clipped: [+x1.toFixed(1), +y1.toFixed(1), +x2.toFixed(1), +y2.toFixed(1)], vis: +vis.toFixed(2),
          full: b.x1 >= 1 && b.y1 >= 1 && b.x2 <= 1279 && b.y2 <= 719 && (b.x2 - b.x1) >= 8 && (b.y2 - b.y1) >= 12 };
      });
    };
    window.__snap = () => {
      sea.updateMatrixWorld(true); eye.updateMatrixWorld(true);
      return { jpg: cam.toDataURL("image/jpeg", 0.95), boxes: window.__project({ x: body.position.x, y: body.position.y, z: body.position.z, h: heading, p: pitch }) };
    };
  }, { uv: DIGIT_UV, pad: PAD });

  fs.mkdirSync(WORK, { recursive: true });
  if (CAPTURE) for (const d of ["raw", "inferred"]) fs.mkdirSync(path.join(OUT, d), { recursive: true });
  const summary = { createdBy: "scripts/record_videos.js", width: W, height: H, fps: FPS, videos: [] };
  for (const cfg of VIDEOS) {
    if (ONLY && !ONLY.includes(cfg.id)) continue;
    const r = rng(cfg.seed);
    await page.evaluate(({ ord, waterName, seed }) => {
      halt(); order = ord; water.value = waterName; updateConditions();
      const orig = Math.random; let a = seed >>> 0;
      Math.random = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
      try { setDigits(ord); } finally { Math.random = orig; }
    }, { ord: cfg.order, waterName: cfg.water, seed: cfg.seed + 7 });
    await page.waitForTimeout(500);
    const centers = await page.evaluate(() => cards.map(c => { const p = c.getWorldPosition(new THREE.Vector3()); return [p.x, p.y, p.z]; }));
    const stops = buildStops(centers, cfg);
    const frames = buildFrames(stops);
    // 逐帧投影
    for (const f of frames) {
      const boxes = await page.evaluate(pose => window.__project(pose), f.pose);
      f.boxes = boxes.filter(b => b.vis >= 0.2 && (b.clipped[2] - b.clipped[0]) >= 6 && (b.clipped[3] - b.clipped[1]) >= 6);
    }
    const st = statsForVideo(cfg, frames);
    const cov = st.byClass.map((c, d) => ({ digit: d, frames: c.frames, sizes: c.sizes, keys: [...c.keys].sort(), hMin: Math.min(...c.heights), hMax: Math.max(...c.heights), wMin: Math.min(...c.widths), wMax: Math.max(...c.widths) }));
    console.log(`\n=== ${cfg.id} ${cfg.name} | frames=${frames.length} (${(frames.length / FPS).toFixed(1)}s) | framesWithFull>=1: ${st.completeFrames} | multi-digit frames: ${st.multi} | order=${cfg.order.join("")}`);
    for (const c of cov) console.log(`  ${c.digit}: frames=${c.frames} heights=${c.hMin}-${c.hMax} widths=${c.wMin}-${c.wMax} keys=${c.keys.join(",")}`);
    // 检查每个目标停留帧中目标是否完整入镜
    const miss = [];
    for (let s = 0; s < stops.length; s++) {
      const stp = stops[s];
      const holdFrames = frames.filter(f => f.stop === s && !f.transition);
      for (const f of holdFrames) {
        const hit = f.boxes.find(b => b.digit === stp.digit && b.full);
        if (!hit) { miss.push(`${stp.phase}#${s}(digit ${stp.digit})`); break; }
      }
    }
    console.log("  stops missing target full box:", miss.length ? miss.join(" ") : "none");
    summary.videos.push({ id: cfg.id, name: cfg.name, water: cfg.water, order: cfg.order, seed: cfg.seed, frameCount: frames.length, duration: +(frames.length / FPS).toFixed(2), multiDigitFrames: st.multi, framesWithFull: st.completeFrames, coverage: cov, stops: stops.length, missingTargetStops: miss });
    if (PLAN_ONLY) continue;
    if (!CAPTURE) continue;
    // 采集
    const vdir = path.join(WORK, cfg.id);
    fs.mkdirSync(vdir, { recursive: true });
    const t0 = Date.now();
    for (let k = 0; k < frames.length; k++) {
      const f = frames[k];
      const snap = await page.evaluate(pose => new Promise(resolve => {
        window.__project(pose);
        requestAnimationFrame(() => requestAnimationFrame(() => resolve(window.__snap())));
      }), f.pose);
      fs.writeFileSync(path.join(vdir, String(k).padStart(5, "0") + ".jpg"), Buffer.from(snap.jpg.split(",")[1], "base64"));
      // 保存渲染时刻重新投影的框（含截断信息）
      f.boxes = snap.boxes.filter(b => b.vis >= 0.2 && (b.clipped[2] - b.clipped[0]) >= 6 && (b.clipped[3] - b.clipped[1]) >= 6);
      if ((k + 1) % 100 === 0) console.log(`  ${cfg.id} ${k + 1}/${frames.length} frames, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    }
    const rawMp4 = path.join(OUT, "raw", `${cfg.id}_${cfg.name}.mp4`);
    const rEnc = spawnSync(FFMPEG, ["-y", "-hide_banner", "-loglevel", "error", "-framerate", String(FPS), "-i", path.join(vdir, "%05d.jpg"), "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-r", String(FPS), rawMp4], { encoding: "utf8" });
    if (rEnc.status !== 0) throw new Error("ffmpeg raw failed: " + rEnc.stderr);
    fs.writeFileSync(path.join(vdir, "frames.json"), JSON.stringify(frames));
    fs.writeFileSync(path.join(vdir, "meta.json"), JSON.stringify({ ...cfg, frameCount: frames.length, fps: FPS, rawMp4, centers }, null, 1));
    console.log(`  raw encoded: ${rawMp4} (${(fs.statSync(rawMp4).size / 1e6).toFixed(1)} MB) in ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  fs.writeFileSync(path.join(WORK, PLAN_ONLY ? "coverage_plan.json" : "recording_summary.json"), JSON.stringify(summary, null, 1));
  await browser.close();
  console.log("\nwrote", path.join(WORK, PLAN_ONLY ? "coverage_plan.json" : "recording_summary.json"));
})().catch(e => { console.error(e); process.exit(1); });
