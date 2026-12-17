// Page logic for the in-browser demo. All computation happens here, on the visitor's device.
import * as L from './liverseg.js';
import { INFERNO, VIRIDIS } from './colormaps.js';

const ORT_VERSION = '1.31.1';
const TEAL = [46, 196, 182], AMBER = [244, 162, 97], WHITE = [255, 255, 255], BAND = [120, 200, 255];
const SIZE = 448; // display size of the longer side, as in the Gradio app
const $ = (id) => document.getElementById(id);

ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const models = {};
let current = null; // the slice currently shown

// ------------------------------------------------------------------------------------------ loading

async function fetchWithProgress(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    status(`Downloading ${label}: ${(got / 1e6).toFixed(1)}${total ? ` / ${(total / 1e6).toFixed(1)}` : ''} MB`);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

async function loadModel(name, label) {
  if (!models[name]) {
    models[name] = (async () => {
      const bytes = await fetchWithProgress(`models/${name}.onnx`, label);
      status(`Starting ${label}…`);
      const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
      return async (data, n) => (await s.run({ image: new ort.Tensor('float32', data, [n, 1, L.IMG, L.IMG]) })).logits.data;
    })();
  }
  return models[name];
}

async function loadNoise() {
  const b = await (await fetch('tta_noise.bin')).arrayBuffer();
  L.setNoise(new Float32Array(b));
}

function status(text, busy = true) {
  $('status').textContent = text;
  $('status').classList.toggle('busy', busy);
}

// ------------------------------------------------------------------------------------------ images

async function decode(blob) {
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = document.createElement('canvas');
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const { data } = ctx.getImageData(0, 0, bmp.width, bmp.height);
  return { rgba: data, w: bmp.width, h: bmp.height, gray: L.toGray(data, bmp.width, bmp.height) };
}

/** Greyscale slice -> RGB float array at display size, windowed at the 0.5th / 99.5th percentiles. */
function base(img) {
  const s = SIZE / Math.max(img.w, img.h);
  const W = Math.round(img.w * s), H = Math.round(img.h * s);
  const sorted = Float32Array.from(img.gray).sort();
  const q = (p) => sorted[Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1)))];
  const lo = q(0.005), hi = q(0.995);
  const g = L.resizeBilinear(img.gray, img.w, img.h, W, H);
  const rgb = new Float32Array(W * H * 3);
  for (let i = 0; i < W * H; i++) {
    const v = Math.min(Math.max((g[i] - lo) / (hi - lo + 1e-8), 0), 1) * 255;
    rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = v;
  }
  return { rgb, W, H };
}

const up = (map, img, b) => L.resizeBilinear(map, img.w, img.h, b.W, b.H);

function outline(mask, W, H) {
  const o = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!mask[i]) continue;
      if (x === 0 || y === 0 || x === W - 1 || y === H - 1 || !mask[i - 1] || !mask[i + 1] || !mask[i - W] || !mask[i + W]) o[i] = 1;
    }
  }
  return o;
}

function thick(o, W, H) { // 2-3 px outline at display size
  const t = new Uint8Array(o);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) if (o[y * W + x]) { t[y * W + x + 1] = 1; t[(y + 1) * W + x] = 1; }
  return t;
}

function maskLayer(img, prob, colour, gt) {
  const b = base(img), { rgb, W, H } = b;
  const m = up(prob, img, b).map((v) => (v > 0.5 ? 1 : 0));
  const o = thick(outline(m, W, H), W, H);
  for (let i = 0; i < W * H; i++) {
    for (let c = 0; c < 3; c++) {
      if (o[i]) rgb[3 * i + c] = colour[c];
      else if (m[i]) rgb[3 * i + c] = rgb[3 * i + c] * 0.55 + colour[c] * 0.45;
    }
  }
  if (gt) { // dashed white outline of the ground truth
    const g = up(gt, img, b).map((v) => (v > 0.5 ? 1 : 0));
    const go = outline(g, W, H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (go[i] && ((Math.floor(y / 6) + Math.floor(x / 6)) % 2 === 0)) for (let c = 0; c < 3; c++) rgb[3 * i + c] = WHITE[c];
    }
  }
  return b;
}

function heatLayer(img, map, lut, alphaGain, scale, band) {
  const b = base(img), { rgb, W, H } = b;
  const p = up(map, img, b);
  const inBand = band ? p.map((v) => (v > 0.2 && v < 0.8 ? 1 : 0)) : null;
  const edge = band ? outline(inBand, W, H) : null;
  for (let i = 0; i < W * H; i++) {
    const s = Math.min(Math.max(p[i] / scale, 0), 1), k = Math.round(s * 255), a = Math.min(s * alphaGain, 0.85);
    for (let c = 0; c < 3; c++) rgb[3 * i + c] = rgb[3 * i + c] * (1 - a) + lut[3 * k + c] * a;
    if (edge && edge[i]) for (let c = 0; c < 3; c++) rgb[3 * i + c] = BAND[c];
  }
  return b;
}

function draw(canvasId, layer) {
  const c = $(canvasId);
  c.width = layer.W; c.height = layer.H;
  const ctx = c.getContext('2d');
  const out = ctx.createImageData(layer.W, layer.H);
  for (let i = 0; i < layer.W * layer.H; i++) {
    out.data[4 * i] = layer.rgb[3 * i]; out.data[4 * i + 1] = layer.rgb[3 * i + 1];
    out.data[4 * i + 2] = layer.rgb[3 * i + 2]; out.data[4 * i + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  c.closest('figure').classList.remove('empty');
}

// ------------------------------------------------------------------------------------------ run

function banners(flags) {
  const box = $('flags');
  box.innerHTML = '';
  const items = flags.length ? flags : [{ level: 'ok', message: 'No quality issues detected.' }];
  for (const f of items) {
    const d = document.createElement('div');
    d.className = `flag ${f.level}`;
    d.textContent = (f.level === 'error' ? 'Input looks out of range: ' : '') + f.message;
    box.appendChild(d);
  }
}

async function run(img, gt = null, note = '') {
  const token = Symbol('run');
  current = token;
  $('results').hidden = false;
  document.querySelectorAll('#results figure').forEach((f) => f.classList.add('empty'));
  $('stats').textContent = '';
  banners([]);
  $('flags').innerHTML = '';
  const inputFlags = L.checkInput(img.gray, img.w, img.h, img.rgba);
  const x = L.preprocess(img.gray, img.w, img.h);

  const ours = await loadModel('ours', 'model (19.6 MB, once)');
  if (current !== token) return;
  status('Segmenting (8 passes for the uncertainty estimate)…');
  const t0 = performance.now();
  const r = L.toInputSize(await L.ttaPredict(ours, x), img.w, img.h);
  const ms = performance.now() - t0;
  if (current !== token) return;
  const mask = r.prob.map((v) => (v > 0.5 ? 1 : 0));
  const std = r.vari.map(Math.sqrt);
  draw('c-ours', maskLayer(img, r.prob, TEAL, gt));
  draw('c-conf', heatLayer(img, r.prob, INFERNO, 1.6, 1, true));
  draw('c-unc', heatLayer(img, std, VIRIDIS, 1.5, 0.35, false));
  banners([...inputFlags, ...L.checkPrediction(r)]);

  let area = 0, conf = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) { area++; conf += r.prob[i]; }
  const lines = [
    `<b>Ours:</b> liver covers <b>${(100 * area / mask.length).toFixed(1)}%</b> of the slice · mean confidence inside the mask <b>${area ? (conf / area).toFixed(2) : '–'}</b> · TTA-unstable region <b>${Math.round(100 * L.uncertainFraction(r))}%</b> of the liver`,
  ];
  const gtMask = gt ? gt.map((v) => (v > 0.5 ? 1 : 0)) : null;
  $('stats').innerHTML = lines.join('<br>') + `<br><span class="muted">${ms.toFixed(0)} ms in your browser${note ? ` · ${note}` : ''}</span>`;

  status('Loading the baseline for comparison…');
  const baseline = await loadModel('baseline', 'baseline model (19.6 MB, once)');
  if (current !== token) return;
  const bp = L.toInputSize({ prob: await L.forwardProbs(baseline, x, 1), mean: x, vari: x }, img.w, img.h).prob;
  draw('c-base', maskLayer(img, bp, AMBER, gt));
  const bm = bp.map((v) => (v > 0.5 ? 1 : 0));
  let bArea = 0;
  for (const v of bm) bArea += v;
  lines.push(`<b>Baseline:</b> liver covers <b>${(100 * bArea / bm.length).toFixed(1)}%</b> of the slice`);
  if (gtMask) lines.push(`Ground truth available. Dice: <b>ours ${L.dice(mask, gtMask).toFixed(3)}</b> · baseline ${L.dice(bm, gtMask).toFixed(3)}. The dashed white line is the ground truth.`);
  $('stats').innerHTML = lines.join('<br>') + `<br><span class="muted">${ms.toFixed(0)} ms in your browser for the 8-pass prediction${note ? ` · ${note}` : ''}</span>`;
  status('Done. Nothing was uploaded: the model ran on this device.', false);
}

async function runFile(file) {
  try {
    const img = await decode(file);
    if (Math.min(img.w, img.h) < 32) { banners([{ level: 'error', message: 'The image must be at least 32 x 32 pixels.' }]); return; }
    await run(img, null, file.name);
  } catch (e) {
    status(`Could not read that file (${e.message}). Use a PNG or JPG slice.`, false);
  }
}

async function runExample(e) {
  const [img, gt] = await Promise.all([
    fetch(`examples/${e.image}`).then((r) => r.blob()).then(decode),
    fetch(`examples/${e.mask}`).then((r) => r.blob()).then(decode),
  ]);
  await run(img, gt.gray.map((v) => (v > 127 ? 1 : 0)), `AMOS example: ${e.note}`);
}

// ------------------------------------------------------------------------------------------ page

async function init() {
  status('Loading…');
  await loadNoise();
  const examples = await (await fetch('examples/examples.json')).json();
  for (const e of examples) {
    const b = document.createElement('button');
    b.className = 'example';
    b.innerHTML = `<img src="examples/${e.image}" alt="${e.note}" loading="lazy"><span>${e.label}</span>`;
    b.addEventListener('click', () => runExample(e));
    $('examples').appendChild(b);
  }
  $('file').addEventListener('change', (ev) => ev.target.files[0] && runFile(ev.target.files[0]));
  const drop = $('drop');
  drop.addEventListener('dragover', (ev) => { ev.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (ev) => { ev.preventDefault(); drop.classList.remove('over'); if (ev.dataTransfer.files[0]) runFile(ev.dataTransfer.files[0]); });
  status('Ready. Pick an example or upload a slice. The model (19.6 MB) downloads on first use.', false);
}

init().catch((e) => status(`Could not start: ${e.message}`, false));
