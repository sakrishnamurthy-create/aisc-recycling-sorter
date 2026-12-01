// Core logic shared by the live camera and photo upload modes.
// Mirrors src/infer.py so the website behaves the same as the Python demo.

// Default input size (MobileNetV2 from train.py). A model can declare a
// different one in model-info.json ("input_size"); the resize step is always
// floor(size * 1.14) then a centered size x size crop, as in training.
export const IMG_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

export const BIN_MAP = {
  plastic: "Bin 1 - Plastic",
  paper: "Bin 2 - Paper",
  glass: "Bin 3 - Glass",
  metal: "Bin 4 - Metal",
};
export const UNCERTAIN_BIN = "Uncertain";

// torchvision Resize(floor(size*1.14)) + CenterCrop(size) geometry for a
// w x h source: shorter side scaled, longer side floored, then a centered
// crop (offset rounded half to even, like Python's round()).
export function resizeCropGeometry(w, h, size = IMG_SIZE) {
  const resizeTo = Math.floor(size * 1.14);
  const short = Math.min(w, h);
  const long = Math.max(w, h);
  const longScaled = Math.floor((resizeTo * long) / short);
  const rw = w <= h ? resizeTo : longScaled;
  const rh = w <= h ? longScaled : resizeTo;
  return { rw, rh, ox: roundHalfEven((rw - size) / 2), oy: roundHalfEven((rh - size) / 2) };
}

function roundHalfEven(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// ---- Exact port of Pillow's BILINEAR resize (what torchvision's Resize uses
// on training images). The browser's canvas scaling filters differently, and
// that alone shifted predicted probabilities by a few points on average. ----
const PRECISION_BITS = 22; // 32 - 8 - 2, as in Pillow's Resample.c
const ONE = 2 ** PRECISION_BITS;
const HALF = 2 ** (PRECISION_BITS - 1);

function bilinearCoeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1.0 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    const w = new Float64Array(xmax);
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) / filterscale);
      w[x] = t < 1 ? 1 - t : 0;
      ww += w[x];
    }
    for (let x = 0; x < xmax; x++) {
      const k = ww ? w[x] / ww : 0;
      // fixed-point rounding exactly like normalize_coeffs_8bpc
      kk[xx * ksize + x] = k < 0 ? Math.trunc(-0.5 + k * ONE) : Math.trunc(0.5 + k * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}

function clip8(ss) {
  const v = Math.floor(ss / ONE);
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

// RGBA (sw x sh) -> RGB (dw x dh), horizontal pass then vertical pass with
// 8-bit rounding in between, matching Pillow pixel for pixel.
export function resizeBilinearPIL(src, sw, sh, dw, dh) {
  const H = bilinearCoeffs(sw, dw);
  const tmp = new Uint8Array(dw * sh * 3);
  for (let y = 0; y < sh; y++) {
    for (let xx = 0; xx < dw; xx++) {
      const xmin = H.bounds[xx * 2], n = H.bounds[xx * 2 + 1], o = xx * H.ksize;
      let r = HALF, g = HALF, b = HALF;
      for (let x = 0; x < n; x++) {
        const k = H.kk[o + x], p = (y * sw + xmin + x) * 4;
        r += src[p] * k; g += src[p + 1] * k; b += src[p + 2] * k;
      }
      const q = (y * dw + xx) * 3;
      tmp[q] = clip8(r); tmp[q + 1] = clip8(g); tmp[q + 2] = clip8(b);
    }
  }
  const V = bilinearCoeffs(sh, dh);
  const out = new Uint8Array(dw * dh * 3);
  for (let yy = 0; yy < dh; yy++) {
    const ymin = V.bounds[yy * 2], n = V.bounds[yy * 2 + 1], o = yy * V.ksize;
    for (let x = 0; x < dw; x++) {
      let r = HALF, g = HALF, b = HALF;
      for (let y = 0; y < n; y++) {
        const k = V.kk[o + y], p = ((ymin + y) * dw + x) * 3;
        r += tmp[p] * k; g += tmp[p + 1] * k; b += tmp[p + 2] * k;
      }
      const q = (yy * dw + x) * 3;
      out[q] = clip8(r); out[q + 1] = clip8(g); out[q + 2] = clip8(b);
    }
  }
  return out;
}

// Full training eval transform on raw RGBA pixels: Resize + CenterCrop,
// returned as RGB bytes ready for rgbToBatch.
export function preprocessRGBA(rgba, w, h, size = IMG_SIZE) {
  const g = resizeCropGeometry(w, h, size);
  const resized = resizeBilinearPIL(rgba, w, h, g.rw, g.rh);
  const crop = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const s = ((g.oy + y) * g.rw + g.ox) * 3;
    crop.set(resized.subarray(s, s + size * 3), y * size * 3);
  }
  return crop;
}

// RGB bytes of a 224x224 crop -> Float32 NCHW batch of 2: the image and
// its horizontal mirror (flip test-time augmentation, as in infer.py).
export function rgbToBatch(rgb, size = IMG_SIZE) {
  const plane = size * size;
  const out = new Float32Array(2 * 3 * plane);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = (y * size + x) * 3;
      const i = y * size + x;
      const iFlip = y * size + (size - 1 - x);
      for (let c = 0; c < 3; c++) {
        const v = (rgb[p + c] / 255 - MEAN[c]) / STD[c];
        out[c * plane + i] = v;
        out[3 * plane + c * plane + iFlip] = v;
      }
    }
  }
  return out;
}

// Logits for the 2-image batch -> class probabilities averaged over both.
export function averagedProbs(logits, numClasses) {
  const probs = new Array(numClasses).fill(0);
  for (let b = 0; b < 2; b++) {
    const row = Array.from(logits.slice(b * numClasses, (b + 1) * numClasses));
    const m = Math.max(...row);
    const ex = row.map((v) => Math.exp(v - m));
    const s = ex.reduce((a, v) => a + v, 0);
    ex.forEach((v, k) => (probs[k] += v / s / 2));
  }
  return probs;
}

export function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

// Turns a stream of per-frame probabilities into stable, one-per-item sort
// decisions. Same rules as LiveClassifier in src/infer.py.
export class LiveClassifier {
  constructor(classes, { confThreshold = 0.6, window = 6, stableNeeded = 5 } = {}) {
    this.classes = classes;
    this.confThreshold = confThreshold;
    this.window = window;
    this.stableNeeded = stableNeeded;
    this.reset();
  }

  reset() {
    this.history = [];
    this.streakLabel = null;
    this.streak = 0;
    this.armed = true;
    this.sortedLabel = null;
    this.label = "-";
    this.conf = 0;
    this.smoothed = null;
  }

  // Returns { label, conf } if an item was sorted on this frame, else null.
  update(probs) {
    this.history.push(probs);
    if (this.history.length > this.window) this.history.shift();
    const n = this.history.length;
    this.smoothed = probs.map((_, k) => this.history.reduce((a, h) => a + h[k], 0) / n);
    const idx = argmax(this.smoothed);
    this.label = this.classes[idx];
    this.conf = this.smoothed[idx];

    if (this.conf < this.confThreshold) {
      // Item removed or unclear: reset, ready for the next one.
      this.streakLabel = null;
      this.streak = 0;
      this.armed = true;
      this.sortedLabel = null;
      return null;
    }
    if (this.label === this.streakLabel) this.streak += 1;
    else {
      this.streakLabel = this.label;
      this.streak = 1;
    }
    if (this.label !== this.sortedLabel) this.armed = true;

    if (this.armed && this.streak >= this.stableNeeded) {
      this.armed = false;
      this.sortedLabel = this.label;
      return { label: this.label, conf: this.conf };
    }
    return null;
  }
}

export function binFor(label, conf, threshold) {
  return conf < threshold ? UNCERTAIN_BIN : BIN_MAP[label] || label;
}
