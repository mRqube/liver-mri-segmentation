// Liver segmentation in the browser: a JavaScript port of liverseg's preprocessing, test-time augmentation
// and quality flags. Pure functions on typed arrays, no DOM, so the same file runs in the page and in the
// Node check against the Python package (web/check_against_python.mjs).
//
// Research and portfolio software. Not a medical device; not for diagnosis or treatment.

export const IMG = 128;
export const UNCERTAIN_FRACTION_THR = 0.75; // liverseg.quality.UNCERTAIN_FRACTION_THR
export const COLOURFUL_THR = 15.0;
// (gamma, zoom, noise std); the first is the identity. Same as liverseg.uncertainty.TTA_TRANSFORMS.
export const TTA_TRANSFORMS = [
  [1.0, 1.0, 0.0], [0.8, 1.0, 0.0], [1.25, 1.0, 0.0], [1.0, 0.92, 0.0],
  [1.0, 1.08, 0.0], [0.8, 1.08, 0.0], [1.25, 0.92, 0.0], [1.0, 1.0, 0.03],
];

// ------------------------------------------------------------------------------------------ images

/** RGBA bytes -> greyscale Float32Array, with PIL's convert("L") weights and rounding. */
export function toGray(rgba, w, h) {
  const out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
    out[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }
  return out;
}

/** Hasler & Susstrunk colourfulness of RGBA bytes (about 0 for greyscale). */
export function colourfulness(rgba, n) {
  let sRg = 0, sYb = 0, qRg = 0, qYb = 0;
  for (let i = 0; i < n; i++) {
    const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
    const rg = r - g, yb = 0.5 * (r + g) - b;
    sRg += rg; sYb += yb; qRg += rg * rg; qYb += yb * yb;
  }
  const mRg = sRg / n, mYb = sYb / n;
  const sdRg = Math.sqrt(Math.max(qRg / n - mRg * mRg, 0)), sdYb = Math.sqrt(Math.max(qYb / n - mYb * mYb, 0));
  return Math.hypot(sdRg, sdYb) + 0.3 * Math.hypot(mRg, mYb);
}

/** Bilinear resize with OpenCV's INTER_LINEAR pixel-centre convention (float data). */
export function resizeBilinear(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  const xs = axis(sw, dw), ys = axis(sh, dh);
  for (let y = 0; y < dh; y++) {
    const [y0, y1, fy] = ys[y];
    for (let x = 0; x < dw; x++) {
      const [x0, x1, fx] = xs[x];
      const a = src[y0 * sw + x0] * (1 - fx) + src[y0 * sw + x1] * fx;
      const b = src[y1 * sw + x0] * (1 - fx) + src[y1 * sw + x1] * fx;
      out[y * dw + x] = a * (1 - fy) + b * fy;
    }
  }
  return out;
}

function axis(sn, dn) {
  const scale = sn / dn, res = [];
  for (let d = 0; d < dn; d++) {
    let f = (d + 0.5) * scale - 0.5;
    let i = Math.floor(f);
    f -= i;
    if (i < 0) { i = 0; f = 0; }
    if (i >= sn - 1) { i = sn - 1; f = 0; }
    res.push([i, Math.min(i + 1, sn - 1), f]);
  }
  return res;
}

/** Resize to 128 x 128 and min-max scale to [-1, 1]: liverseg.inference.preprocess. */
export function preprocess(gray, w, h) {
  const x = resizeBilinear(gray, w, h, IMG, IMG);
  let lo = Infinity, hi = -Infinity;
  for (const v of x) { if (v < lo) lo = v; if (v > hi) hi = v; }
  for (let i = 0; i < x.length; i++) x[i] = ((x[i] - lo) / (hi - lo + 1e-8)) * 2 - 1;
  return x;
}

// ------------------------------------------------------------------------------------------ TTA

const C = (IMG - 1) / 2;

/** Affine warp with OpenCV semantics: bilinear, 1/32-pixel coordinate grid, constant 0 border.
 *  inverse=false: dst(p) = src(M^-1 p) (cv2.warpAffine); inverse=true: dst(p) = src(M p) (WARP_INVERSE_MAP). */
function warp(src, zoom, inverse) {
  // M = getRotationMatrix2D(C, 0, zoom) = [[z, 0, (1 - z) C], [0, z, (1 - z) C]]
  const s = inverse ? zoom : 1 / zoom;
  const t = inverse ? (1 - zoom) * C : -(1 - zoom) * C / zoom;
  const out = new Float32Array(IMG * IMG);
  for (let y = 0; y < IMG; y++) {
    const Y = Math.round((s * y + t) * 32), y0 = Y >> 5, fy = (Y & 31) / 32;
    for (let x = 0; x < IMG; x++) {
      const X = Math.round((s * x + t) * 32), x0 = X >> 5, fx = (X & 31) / 32;
      const v = (yy, xx) => (yy >= 0 && yy < IMG && xx >= 0 && xx < IMG ? src[yy * IMG + xx] : 0);
      out[y * IMG + x] = (v(y0, x0) * (1 - fx) + v(y0, x0 + 1) * fx) * (1 - fy)
        + (v(y0 + 1, x0) * (1 - fx) + v(y0 + 1, x0 + 1) * fx) * fy;
    }
  }
  return out;
}

/** The noise of the noisy TTA variant. It must be the exact field the Python package draws
 *  (numpy default_rng(7).normal(0, 0.03, (128, 128)), see web/tta_noise.bin), so results match. */
let NOISE = null;
export function setNoise(field) { NOISE = field; }

/** One TTA variant of a preprocessed slice: liverseg.uncertainty._augment. */
export function augment(x, gamma, zoom, noise) {
  let u = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) u[i] = (x[i] + 1) / 2;
  if (gamma !== 1) for (let i = 0; i < u.length; i++) u[i] = Math.pow(Math.min(Math.max(u[i], 0), 1), gamma);
  if (zoom !== 1) u = warp(u, zoom, false);
  if (noise) {
    if (!NOISE) throw new Error('call setNoise() with web/tta_noise.bin before TTA');
    for (let i = 0; i < u.length; i++) u[i] = Math.min(Math.max(u[i] + NOISE[i], 0), 1);
  }
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) out[i] = u[i] * 2 - 1;
  return out;
}

/** Map a probability map back to the original geometry, with a validity mask. */
function unwarp(p, zoom) {
  if (zoom === 1) return [p, null];
  const ones = new Float32Array(p.length).fill(1);
  return [warp(p, zoom, true), warp(ones, zoom, true).map((v) => (v > 0.999 ? 1 : 0))];
}

/** Probabilities for a batch of preprocessed slices. `run(Float32Array, n)` returns logits (n*128*128). */
export async function forwardProbs(run, batch, n) {
  const z = await run(batch, n);
  const p = new Float32Array(z.length);
  for (let i = 0; i < z.length; i++) p[i] = 1 / (1 + Math.exp(-z[i]));
  return p;
}

/** Single pass + TTA for one slice. Returns 128 x 128 maps: prob (single pass), mean, variance. */
export async function ttaPredict(run, x) {
  const t = TTA_TRANSFORMS.length, S = IMG * IMG;
  const batch = new Float32Array(t * S);
  TTA_TRANSFORMS.forEach(([g, z, nz], j) => batch.set(augment(x, g, z, nz), j * S));
  const probs = await forwardProbs(run, batch, t);
  const ps = [], ws = [];
  TTA_TRANSFORMS.forEach(([, z], j) => {
    const [p, w] = unwarp(probs.subarray(j * S, (j + 1) * S), z);
    ps.push(p); ws.push(w);
  });
  const mean = new Float32Array(S), vari = new Float32Array(S);
  for (let i = 0; i < S; i++) {
    let sw = 0, sp = 0;
    for (let j = 0; j < t; j++) { const w = ws[j] ? ws[j][i] : 1; sw += w; sp += w * ps[j][i]; }
    const m = sp / Math.max(sw, 1e-6);
    let sv = 0;
    for (let j = 0; j < t; j++) { const w = ws[j] ? ws[j][i] : 1; sv += w * (ps[j][i] - m) ** 2; }
    mean[i] = m; vari[i] = sv / Math.max(sw, 1e-6);
  }
  return { prob: Float32Array.from(ps[0]), mean, vari };
}

/** Upsample 128 x 128 maps to the input size (bilinear), as the Python package does. */
export function toInputSize(r, w, h) {
  const up = (a) => resizeBilinear(a, IMG, IMG, w, h);
  const mean = up(r.mean).map((v) => Math.min(Math.max(v, 0), 1));
  const vari = up(r.vari).map((v) => Math.max(v, 0));
  return { prob: up(r.prob), mean, vari, w, h };
}

/** Share of the liver region that is unstable under TTA: TTAResult.uncertain_fraction. */
export function uncertainFraction(r, stdThr = 0.1) {
  let mask = 0, unstable = 0;
  for (let i = 0; i < r.prob.length; i++) {
    if (r.prob[i] > 0.5) mask++;
    if (Math.sqrt(r.vari[i]) > stdThr || (r.mean[i] > 0.2 && r.mean[i] < 0.8)) unstable++;
  }
  return unstable / Math.max(mask, unstable, 1);
}

// ------------------------------------------------------------------------------------------ quality

function sobelGradientMean(u) {
  const n = IMG, r = (i) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i); // BORDER_REFLECT_101
  let s = 0;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const p = (dy, dx) => u[r(y + dy) * n + r(x + dx)];
      const gx = p(-1, 1) + 2 * p(0, 1) + p(1, 1) - p(-1, -1) - 2 * p(0, -1) - p(1, -1);
      const gy = p(1, -1) + 2 * p(1, 0) + p(1, 1) - p(-1, -1) - 2 * p(-1, 0) - p(-1, 1);
      s += Math.sqrt(gx * gx + gy * gy);
    }
  }
  return s / (n * n);
}

/** liverseg.quality.image_stats */
export function imageStats(gray, w, h) {
  const u = preprocess(gray, w, h).map((v) => (v + 1) / 2);
  const n = u.length;
  let dark = 0, bright = 0, sum = 0, sq = 0;
  for (const v of u) { if (v < 0.1) dark++; if (v > 0.9) bright++; sum += v; sq += v * v; }
  const sorted = Float32Array.from(u).sort();
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const mean = sum / n;
  return { dark_fraction: dark / n, bright_fraction: bright / n, mean, median,
    std: Math.sqrt(Math.max(sq / n - mean * mean, 0)), gradient: sobelGradientMean(u) };
}

/** liverseg.quality.check_input. `rgba` is given for colour uploads. */
export function checkInput(gray, w, h, rgba = null) {
  const flags = [];
  const err = (code, message) => flags.push({ code, level: 'error', message });
  if (rgba && colourfulness(rgba, w * h) > COLOURFUL_THR) {
    err('colour_image', 'This looks like a colour photo or screenshot, not a greyscale MRI slice.');
  }
  if (Math.min(w, h) < 32) { err('too_small', 'The image must be a single 2D slice of at least 32 x 32 pixels.'); return flags; }
  let lo = Infinity, hi = -Infinity;
  for (const v of gray) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo === hi) { err('blank', 'The image is blank (all pixels have the same value).'); return flags; }
  if (new Set(gray).size <= 8) {
    err('few_values', 'The image has very few grey levels; it looks like a mask or a drawing, not a scan.');
    return flags;
  }
  const s = imageStats(gray, w, h);
  if (s.dark_fraction < 0.1) err('no_background', 'Almost no dark background around the body; this does not look like an MRI slice.');
  else if (s.dark_fraction > 0.92) err('mostly_empty', 'The image is almost entirely dark; there is little or no anatomy to segment.');
  if (s.mean > 0.5 || s.median > 0.6 || s.bright_fraction > 0.2) {
    err('too_bright', 'Most pixels are bright; the contrast may be inverted or this is not an MRI slice.');
  }
  if (s.gradient < 0.07 || s.std < 0.06) err('no_structure', 'The image has almost no structure or contrast.');
  else if (s.gradient > 0.75) err('noisy', 'The image is dominated by noise or fine texture.');
  return flags;
}

/** liverseg.quality.check_prediction */
export function checkPrediction(r) {
  if (!r.prob.some((v) => v > 0.5)) {
    return [{ code: 'empty_mask', level: 'warning', message: 'No liver found. Check that this is an axial slice at liver level.' }];
  }
  const u = uncertainFraction(r);
  if (u > UNCERTAIN_FRACTION_THR) {
    return [{ code: 'high_uncertainty', level: 'warning', message: `High uncertainty: ${Math.round(100 * u)}% of the liver region changes under small intensity and scale perturbations. Treat this mask with caution.` }];
  }
  return [];
}

export function dice(a, b) {
  let inter = 0, sa = 0, sb = 0;
  for (let i = 0; i < a.length; i++) { if (a[i]) sa++; if (b[i]) sb++; if (a[i] && b[i]) inter++; }
  return sa + sb ? (2 * inter) / (sa + sb) : 1;
}
