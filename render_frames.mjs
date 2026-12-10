import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { loadSculta } from "file:///B:/sculta/lib/index.mjs";

const manifestPath = process.argv[2];
if (!manifestPath) {
  console.error("Usage: node render_frames.mjs <manifest.json>");
  process.exit(2);
}

const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
const engine = await loadSculta();

let rendered = 0;
const t0 = performance.now();

for (const job of manifest.jobs) {
  const session = engine.createSession();
  try {
    const obs = session.eval(job.code, { strict: true });
    if (!obs.ok) {
      throw new Error(`Sculta eval failed for ${job.out}: ${obs.text}`);
    }
    const pngBytes = session.exportViewPngBytes({
      size: job.size ?? 960,
      view: job.view ?? "iso",
      scene: job.scene ?? true,
    });
    mkdirSync(dirname(job.out), { recursive: true });
    writeFileSync(job.out, pngBytes);
    rendered++;
  } finally {
    session.free();
  }
}

const dt = ((performance.now() - t0) / 1000).toFixed(2);
console.log(`Rendered ${rendered} Sculta PNG frames in ${dt}s`);
