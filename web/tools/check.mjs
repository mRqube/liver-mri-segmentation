// Check the browser port (web/liverseg.js) against the Python package's reference outputs.
//   python web/tools/make_reference.py /tmp/webref && node web/tools/check.mjs /tmp/webref
// Needs: npm install onnxruntime-web@1.31.1 pngjs@7 (in web/tools, see package.json).
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import * as ort from 'onnxruntime-web';
import { PNG } from 'pngjs';
import * as L from '../liverseg.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');
const refDir = process.argv[2] || '/tmp/webref';
const ref = JSON.parse(fs.readFileSync(path.join(refDir, 'reference.json')));
ort.env.wasm.numThreads = 1;
{ const b = fs.readFileSync(path.join(root, 'web', 'tta_noise.bin')); L.setNoise(new Float32Array(b.buffer, b.byteOffset, b.length / 4)); }
const session = async (m) => ort.InferenceSession.create(fs.readFileSync(path.join(root, 'weights/onnx', `${m}.onnx`)));
const runner = (s) => async (data, n) => (await s.run({ image: new ort.Tensor('float32', data, [n, 1, L.IMG, L.IMG]) })).logits.data;
const nets = { ours: runner(await session('ours')), baseline: runner(await session('baseline')) };
const readBin = (f) => { const b = fs.readFileSync(path.join(refDir, f)); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const png = (f) => PNG.sync.read(fs.readFileSync(path.join(root, 'examples', f)));
let failures = 0;
const check = (ok, msg) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failures++; };

for (const e of ref.examples) {
  const im = png(e.image), gt = png(e.mask);
  const gray = L.toGray(im.data, im.width, im.height);
  const x = L.preprocess(gray, im.width, im.height);
  const stem = e.image.slice(0, -4);
  const dx = maxDiff(x, readBin(`${stem}_x.bin`));
  const r = L.toInputSize(await L.ttaPredict(nets.ours, x), im.width, im.height);
  const dProb = maxDiff(r.prob, readBin(`${stem}_prob.bin`));
  const dMean = maxDiff(r.mean, readBin(`${stem}_mean.bin`));
  const dStd = maxDiff(r.vari.map(Math.sqrt), readBin(`${stem}_var.bin`).map(Math.sqrt));
  const g = L.toGray(gt.data, gt.width, gt.height).map((v) => (v > 127 ? 1 : 0));
  const dOurs = L.dice(r.prob.map((v) => (v > 0.5 ? 1 : 0)), g);
  const bp = L.toInputSize({ prob: await L.forwardProbs(nets.baseline, x, 1), mean: x, vari: x }, im.width, im.height).prob;
  const dBase = L.dice(bp.map((v) => (v > 0.5 ? 1 : 0)), g);
  const u = L.uncertainFraction(r);
  const flags = [...L.checkInput(gray, im.width, im.height), ...L.checkPrediction(r)].map((f) => f.code);
  console.log(`\n${e.image}: preprocess ${dx.toExponential(1)}, prob ${dProb.toExponential(1)}, TTA mean ${dMean.toFixed(3)}, TTA std ${dStd.toFixed(3)}`);
  check(dx < 1e-4, 'preprocessing matches');
  check(dProb < 2e-3, 'single-pass probability matches (same model, different runtime build)');
  check(Math.abs(dOurs - e.dice_ours) < 0.002 && Math.abs(dBase - e.dice_baseline) < 0.002,
    `Dice ours ${dOurs.toFixed(3)} (python ${e.dice_ours.toFixed(3)}), baseline ${dBase.toFixed(3)} (python ${e.dice_baseline.toFixed(3)})`);
  check(Math.abs(u - e.uncertain_fraction) < 0.05, `uncertain fraction ${u.toFixed(3)} (python ${e.uncertain_fraction.toFixed(3)})`);
  check(JSON.stringify(flags) === JSON.stringify(e.flags), `flags [${flags}] (python [${e.flags}])`);
  const s = L.imageStats(gray, im.width, im.height);
  check(Object.keys(e.stats).every((k) => Math.abs(s[k] - e.stats[k]) < 1e-3), 'image statistics match');
}
console.log('');
for (const b of ref.bad_inputs) {
  const a = readBin(`bad_${b.name}.bin`);
  const flags = L.checkInput(Float32Array.from(a), b.w, b.h).map((f) => f.code);
  check(JSON.stringify(flags) === JSON.stringify(b.flags), `bad input "${b.name}": [${flags}] (python [${b.flags}])`);
}
console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed');
process.exit(failures ? 1 : 0);
