// 门框几何/渲染接口的页面内初始化，采集、负样本与视频脚本共用。
async function initGatePage(page) {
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
        // 恢复
        for (const [o, v, m] of saved) { o.visible = v; if (m !== undefined) o.material = m; }
        sea.background = oldBg;
        updateConditions(); viewpoint(); time.value = performance.now() / 1000; renderWater();
        const img = cam.toDataURL("image/jpeg", 0.93);
        return { img, vis, tot, full, gt };
      },
    };
  });
}

module.exports = { initGatePage };
