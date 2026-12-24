const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");
const OUT = "C:\\Users\\fgz\\Desktop\\rbwokd\\_work\\probe_project";
fs.mkdirSync(OUT, { recursive: true });
const URL = "https://green-leaf-55cb.ovo-wxy07.workers.dev/";
(async () => {
  const browser = await chromium.launch({
    executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    headless: true,
    args: ["--proxy-server=http://127.0.0.1:17897", "--ignore-certificate-errors", "--enable-gpu", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required"]
  });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on("pageerror", e => console.log("PAGEERROR", String(e).slice(0, 300)));
  await page.goto(URL, { waitUntil: "load", timeout: 60000 });
  await page.waitForTimeout(3000);
  console.log("ORDER", await page.evaluate(() => [...order]));
  const snap = async (tag) => {
    const r = await page.evaluate(() => {
      sea.updateMatrixWorld(true);
      const info = [];
      for (let i = 0; i < cards.length; i++) {
        const c = cards[i];
        const pts = [[-.056, 0, -.0475], [.056, 0, -.0475], [.056, 0, .0475], [-.056, 0, .0475]].map(([x, y, z]) => new THREE.Vector3(x, y, z).applyMatrix4(c.matrixWorld));
        const q = pts.map(p => { const v = p.clone().project(eye); return [(v.x + 1) / 2 * 1280, (1 - v.y) / 2 * 720, v.z]; });
        const xs = q.map(p => p[0]), ys = q.map(p => p[1]);
        info.push({ i, digit: order[i], x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys), z: +q[0][2].toFixed(4), center: c.getWorldPosition(new THREE.Vector3()).toArray().map(v => +v.toFixed(3)) });
      }
      // overlay
      const o = document.createElement("canvas"); o.width = 1280; o.height = 720; const g = o.getContext("2d");
      g.drawImage(cam, 0, 0);
      for (const b of info) {
        if (b.x2 < 0 || b.x1 > 1280 || b.y2 < 0 || b.y1 > 720) continue;
        g.strokeStyle = "#ff3030"; g.lineWidth = 3; g.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
        g.fillStyle = "#ffff00"; g.font = "bold 26px Arial"; g.fillText(String(b.digit), b.x1 + 4, Math.max(24, b.y1 - 6));
      }
      g.fillStyle = "#ffffff"; g.font = "18px Consolas"; g.fillText("pos=" + body.position.toArray().map(v => v.toFixed(2)).join(",") + " order=" + order.join(","), 10, 710);
      return { jpg: cam.toDataURL("image/jpeg", 0.95), over: o.toDataURL("image/jpeg", 0.92), info, pos: body.position.toArray(), order: [...order] };
    });
    fs.writeFileSync(path.join(OUT, tag + ".jpg"), Buffer.from(r.jpg.split(",")[1], "base64"));
    fs.writeFileSync(path.join(OUT, tag + "_overlay.jpg"), Buffer.from(r.over.split(",")[1], "base64"));
    const vis = r.info.filter(b => b.x2 > 0 && b.x1 < 1280 && b.y2 > 0 && b.y1 < 720);
    console.log(tag, "pos", r.pos.map(v => +v.toFixed(2)), "visible", vis.map(b => `${b.digit}:[${b.x1.toFixed(0)},${b.y1.toFixed(0)},${b.x2.toFixed(0)},${b.y2.toFixed(0)}]`).join(" "));
  };
  await snap("t0");
  await page.keyboard.down("w"); await page.waitForTimeout(1500); await page.keyboard.up("w");
  await page.waitForTimeout(200); await snap("t1");
  // ascend and move
  await page.keyboard.down("r"); await page.waitForTimeout(600); await page.keyboard.up("r");
  await page.keyboard.down("w"); await page.waitForTimeout(2500); await page.keyboard.up("w");
  await page.waitForTimeout(300); await snap("t2");
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
