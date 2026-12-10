import http from "node:http";
import { spawn } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

function parseArgs(argv) {
  const opts = {
    fps: 60,
    scene: "scene.html",
    timeline: "output/zack_timeline.json",
    audio: "output/zack_audio.wav",
    out: "output/zack_gears_short.mp4",
    preview: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--fps") opts.fps = Number(argv[++i]);
    else if (a === "--scene") opts.scene = argv[++i];
    else if (a === "--timeline") opts.timeline = argv[++i];
    else if (a === "--audio") opts.audio = argv[++i];
    else if (a === "--out") opts.out = argv[++i];
    else if (a === "--preview") opts.preview = true;
    else if (/^\d+$/.test(a)) opts.fps = Number(a);
  }
  return opts;
}

const ROOT = dirname(fileURLToPath(import.meta.url));
const opts = parseArgs(process.argv.slice(2));
const FPS = opts.fps;
const OUT_MP4 = resolve(ROOT, opts.out);
const WAV_PATH = resolve(ROOT, opts.audio);
const timeline = JSON.parse(readFileSync(resolve(ROOT, opts.timeline), "utf8"));
const totalFrames = Math.round(timeline.duration * FPS);
const times = Array.from({ length: totalFrames }, (_, i) => i / FPS);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
};

const ff = opts.preview
  ? null
  : spawn(
      "ffmpeg",
      [
        "-y",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-framerate", String(FPS),
        "-i", "-",
        "-i", WAV_PATH,
        "-c:v", "h264_mf",
        "-b:v", "10M",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        OUT_MP4,
      ],
      { stdio: ["pipe", "ignore", "pipe"] }
    );

let ffErr = "";
const ffExit = ff
  ? new Promise((res, rej) => {
      ff.stderr.on("data", (chunk) => { ffErr += chunk.toString(); });
      ff.on("close", (code) => (code === 0 ? res() : rej(new Error(`ffmpeg exited ${code}:\n${ffErr}`))));
    })
  : Promise.resolve();

let frameCount = 0;
const tStart = performance.now();
const previewDir = join(ROOT, "frames", "preview");
if (opts.preview) mkdirSync(previewDir, { recursive: true });

const server = http.createServer((req, res) => {
  if (req.method === "POST" && req.url === "/frame") {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const buf = Buffer.concat(chunks);
      if (opts.preview) {
        writeFileSync(join(previewDir, `p_${frameCount}.jpg`), buf);
        frameCount++;
        res.writeHead(200);
        res.end("ok");
        return;
      }
      const ok = ff.stdin.write(buf);
      frameCount++;
      if (frameCount % 200 === 0 || frameCount === totalFrames) {
        const dt = ((performance.now() - tStart) / 1000).toFixed(1);
        console.log(`  streamed ${frameCount}/${totalFrames} (${dt}s)`);
      }
      if (ok) {
        res.writeHead(200);
        res.end("ok");
      } else {
        ff.stdin.once("drain", () => {
          res.writeHead(200);
          res.end("ok");
        });
      }
    });
    return;
  }

  const urlPath = (req.url || "/").split("?")[0];
  const rel = urlPath === "/" ? `/${opts.scene}` : urlPath;
  const fullPath = resolve(ROOT, "." + rel);
  if (!fullPath.startsWith(ROOT)) {
    res.writeHead(403);
    res.end();
    return;
  }
  try {
    const data = readFileSync(fullPath);
    res.writeHead(200, { "Content-Type": MIME[extname(fullPath)] || "application/octet-stream" });
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end();
  }
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const chromeCandidates = [
  process.env.CHROME_PATH,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].filter(Boolean);
const executablePath = chromeCandidates.find((p) => existsSync(p));

const browser = await puppeteer.launch({
  ...(executablePath ? { executablePath } : {}),
  headless: "new",
  args: [
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--use-gl=angle",
    "--use-angle=d3d11",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--window-size=1080,1920",
  ],
});

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1080, height: 1920, deviceScaleFactor: 1 });
  page.on("pageerror", (err) => console.error("[PAGE EXCEPTION]", err));
  await page.goto(`http://127.0.0.1:${port}/${opts.scene}`, { waitUntil: "networkidle0" });
  await page.waitForFunction(() => window.__READY === true, { timeout: 20000 });
  const runTimes = opts.preview
    ? timeline.scenes.map((s) => s.start + s.dur * 0.65)
    : times;
  console.log(`Streaming ${runTimes.length} frames @ ${FPS}fps (${opts.scene}) -> ${opts.preview ? previewDir : OUT_MP4}`);

  await page.evaluate((tArr) => window.renderBatchAndStream(tArr), runTimes);
  if (ff) ff.stdin.end();
  await ffExit;
} finally {
  await browser.close();
  server.close();
}

const totalSec = ((performance.now() - tStart) / 1000).toFixed(2);
console.log(`DONE in ${totalSec}s -> ${OUT_MP4}`);
