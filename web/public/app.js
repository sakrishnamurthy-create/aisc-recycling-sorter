import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import {
  IMG_SIZE, BIN_MAP, UNCERTAIN_BIN, LiveClassifier,
  preprocessRGBA, rgbToBatch, averagedProbs, argmax, binFor,
} from "./logic.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const COLORS = { glass: "#2f855a", metal: "#71717a", paper: "#b7791f", plastic: "#2563eb", [UNCERTAIN_BIN]: "#dc2626" };
const INFER_EVERY_MS = 150; // same throttle as infer.py's webcam path

const $ = (id) => document.getElementById(id);
const el = {
  status: $("modelStatus"), startCam: $("startCam"), stopBtn: $("stopBtn"), cameraSelect: $("cameraSelect"),
  video: $("video"), overlay: $("overlay"), stageEmpty: $("stageEmpty"), toasts: $("toasts"), fps: $("fps"),
  videoFile: $("videoFile"), photoFile: $("photoFile"), photo: $("photo"), dropzone: $("dropzone"),
  dropEmpty: $("dropEmpty"), predLabel: $("predLabel"), predStatus: $("predStatus"), bars: $("bars"),
  bins: $("bins"), log: $("log"), clearLog: $("clearLog"), threshold: $("threshold"), thrVal: $("thrVal"),
  boxSize: $("boxSize"), boxVal: $("boxVal"), modelMissing: $("modelMissing"), segmented: $("segmented"),
};

let session = null;
let classes = [];
let inputSize = IMG_SIZE;
let live = null;
let stream = null;
let running = false;
let busy = false;
let lastInfer = 0;
const inferTimes = [];
const counts = {};
let threshold = parseFloat(el.threshold.value);
let boxFrac = parseFloat(el.boxSize.value);

// ---------- Model ----------
async function loadModel() {
  try {
    // Optional model-info.json (written at export): label, input size, and,
    // if the file was split for upload limits, the list of parts.
    let info = { label: "model ready", demo: false };
    try {
      const r = await fetch("model-info.json", { cache: "no-store" });
      if (r.ok) info = { ...info, ...(await r.json()) };
    } catch {}
    inputSize = Number(info.input_size) || IMG_SIZE;
    const parts = Array.isArray(info.parts) && info.parts.length ? info.parts : null;

    const head = await fetch(parts ? parts[0] : "model.onnx", { method: "HEAD", cache: "no-store" });
    if (!head.ok) throw Object.assign(new Error("model not found"), { missing: true });
    classes = await (await fetch("classes.json", { cache: "no-store" })).json();

    let source = "model.onnx";
    if (parts) { // reassemble the split file byte for byte
      const bufs = await Promise.all(parts.map(async (p) => {
        const r = await fetch(p);
        if (!r.ok) throw new Error(`missing model part ${p}`);
        return new Uint8Array(await r.arrayBuffer());
      }));
      source = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
      let offset = 0;
      for (const b of bufs) { source.set(b, offset); offset += b.length; }
    }
    session = await ort.InferenceSession.create(source, { executionProviders: ["wasm"] });
    live = new LiveClassifier(classes, { confThreshold: threshold });
    buildBars();
    buildBins();
    setStatus(String(info.label).toLowerCase(), info.demo ? "demo" : "ready");
    if (info.demo) el.status.title = "placeholder model, the real one is still training";
    el.startCam.disabled = false;
  } catch (err) {
    console.error(err);
    setStatus(err.missing ? "no model yet" : "model didn't load, try refreshing", "error");
    if (err.missing) el.modelMissing.hidden = false;
  }
}

function setStatus(text, kind) {
  el.status.querySelector(".text").textContent = text;
  el.status.dataset.kind = kind;
}

// ---------- Preprocessing (same as training: Resize, CenterCrop, normalize) ----------
const work = document.createElement("canvas");
const wctx = work.getContext("2d", { willReadFrequently: true });

// Copy the region at native resolution (no browser scaling), then resize with
// the exact Pillow bilinear filter used in training.
function toBatch(source, sx, sy, sw, sh) {
  work.width = sw;
  work.height = sh;
  wctx.drawImage(source, sx, sy, sw, sh, 0, 0, sw, sh);
  const rgba = wctx.getImageData(0, 0, sw, sh).data;
  return rgbToBatch(preprocessRGBA(rgba, sw, sh, inputSize), inputSize);
}

async function predict(batch) {
  const input = new ort.Tensor("float32", batch, [2, 3, inputSize, inputSize]);
  const out = await session.run({ input });
  return averagedProbs(out.logits.data, classes.length);
}

function centerBox(w, h, frac) {
  const side = Math.floor(Math.min(w, h) * frac);
  return { x: Math.floor((w - side) / 2), y: Math.floor((h - side) / 2), side };
}

// ---------- Live camera / video ----------
async function startCamera(deviceId) {
  stopStream();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (err) {
    toast(err.name === "NotAllowedError"
      ? "camera blocked. allow camera access for this site and try again"
      : "couldn't open the camera. is another app using it?", { ms: 6000 });
    return;
  }
  el.video.srcObject = stream;
  el.video.classList.add("mirror");
  await startVideo();
  await fillCameraList();
}

async function startVideoFile(file) {
  stopStream();
  el.video.srcObject = null;
  el.video.src = URL.createObjectURL(file);
  el.video.loop = true;
  el.video.classList.remove("mirror");
  await startVideo();
}

async function startVideo() {
  el.video.muted = true;
  await el.video.play();
  el.stageEmpty.hidden = true;
  el.stopBtn.hidden = false;
  live.reset();
  running = true;
  requestAnimationFrame(frameLoop);
}

function stopStream() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  el.video.pause();
}

function stopAll() {
  stopStream();
  el.video.removeAttribute("src");
  el.video.srcObject = null;
  el.video.load();
  el.stageEmpty.hidden = false;
  el.stopBtn.hidden = true;
  el.overlay.getContext("2d").clearRect(0, 0, el.overlay.width, el.overlay.height);
  el.fps.textContent = "";
}

async function fillCameraList() {
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  el.cameraSelect.hidden = cams.length < 2;
  const current = stream?.getVideoTracks()[0]?.getSettings().deviceId;
  el.cameraSelect.innerHTML = cams
    .map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === current ? "selected" : ""}>${c.label || `Camera ${i + 1}`}</option>`)
    .join("");
}

function frameLoop() {
  if (!running) return;
  drawOverlay();
  maybeInfer();
  requestAnimationFrame(frameLoop);
}

async function maybeInfer() {
  const v = el.video;
  if (busy || v.readyState < 2 || !v.videoWidth) return;
  if (performance.now() - lastInfer < INFER_EVERY_MS) return;
  busy = true;
  const t0 = performance.now();
  try {
    const box = centerBox(v.videoWidth, v.videoHeight, boxFrac);
    const probs = await predict(toBatch(v, box.x, box.y, box.side, box.side));
    if (!running) return;
    const sorted = live.update(probs);
    renderPrediction(live.smoothed, live.label, live.conf, true);
    if (sorted) recordSort(sorted.label, sorted.conf, BIN_MAP[sorted.label]);
  } catch (err) {
    console.error(err);
  } finally {
    const t1 = performance.now();
    inferTimes.push(t1 - t0);
    if (inferTimes.length > 20) inferTimes.shift();
    el.fps.textContent = `${Math.round(inferTimes.reduce((a, b) => a + b, 0) / inferTimes.length)} ms`;
    lastInfer = t1;
    busy = false;
  }
}

// Viewfinder: dim outside the frame, corner marks, white normally and the
// material's color once the reading is confident.
function drawOverlay() {
  const v = el.video, c = el.overlay;
  if (!v.videoWidth) return;
  if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
  const ctx = c.getContext("2d");
  const { x, y, side } = centerBox(c.width, c.height, boxFrac);
  ctx.clearRect(0, 0, c.width, c.height);

  ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
  ctx.beginPath();
  ctx.rect(0, 0, c.width, c.height);
  ctx.rect(x, y, side, side);
  ctx.fill("evenodd");

  const confident = live && live.conf >= threshold;
  const lw = Math.max(2, c.width / 320);
  const len = side * 0.12;
  ctx.strokeStyle = confident ? COLORS[live.label] || "#fff" : "rgba(255, 255, 255, 0.9)";
  ctx.lineWidth = lw;
  ctx.lineCap = "round";
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + side, y, -1, 1], [x, y + side, 1, -1], [x + side, y + side, -1, -1]]) {
    ctx.moveTo(cx, cy + dy * len); ctx.lineTo(cx, cy); ctx.lineTo(cx + dx * len, cy);
  }
  ctx.stroke();
}

// ---------- Photo upload ----------
async function classifyPhoto(file) {
  if (!session || !file || !file.type.startsWith("image/")) return;
  el.photo.src = URL.createObjectURL(file);
  await el.photo.decode();
  el.photo.hidden = false;
  el.dropEmpty.hidden = true;
  const probs = await predict(toBatch(el.photo, 0, 0, el.photo.naturalWidth, el.photo.naturalHeight));
  const idx = argmax(probs);
  const label = classes[idx], conf = probs[idx];
  renderPrediction(probs, label, conf, false);
  recordSort(label, conf, binFor(label, conf, threshold));
}

// ---------- Rendering ----------
const pct = (p) => `${Math.round(p * 100)}%`;
const binLabel = (bin) => bin.replace(/^Bin \d+ - /, "").toLowerCase();

function buildBars() {
  el.bars.innerHTML = classes.map((c) => `
    <div class="bar"><span class="name">${c}</span>
      <div class="track"><div class="fill" id="fill-${c}" style="background:${COLORS[c] || "#171717"}"></div></div>
      <span class="pct" id="pct-${c}">0%</span></div>`).join("");
}

function buildBins() {
  const bins = [...classes.map((c) => ({ key: BIN_MAP[c] || c, name: c, color: COLORS[c] })),
    { key: UNCERTAIN_BIN, name: "unsure", color: COLORS[UNCERTAIN_BIN] }];
  el.bins.innerHTML = bins.map((b) => {
    counts[b.key] = 0;
    return `<div class="bin" data-bin="${b.key}"><div class="count">0</div>
      <div class="label"><span class="sw" style="background:${b.color}"></span>${b.name}</div></div>`;
  }).join("");
}

function renderPrediction(probs, label, conf, isLive) {
  classes.forEach((c, i) => {
    const p = probs ? probs[i] : 0;
    $(`fill-${c}`).style.transform = `scaleX(${p.toFixed(3)})`;
    $(`pct-${c}`).textContent = pct(p);
  });
  const confident = conf >= threshold;
  el.predLabel.textContent = confident ? label : "hmm, not sure";
  el.predLabel.classList.toggle("unsure", !confident);
  el.predLabel.style.color = confident ? COLORS[label] : "";
  if (!confident) {
    el.predStatus.textContent = `maybe ${label}? only ${pct(conf)} sure, needs ${pct(threshold)}`;
  } else if (isLive && live.armed) {
    el.predStatus.textContent = `${pct(conf)} sure · hold still… ${Math.min(live.streak, live.stableNeeded)}/${live.stableNeeded}`;
  } else if (isLive) {
    el.predStatus.textContent = `${pct(conf)} sure · sorted! take it away for the next one`;
  } else {
    el.predStatus.textContent = `${pct(conf)} sure`;
  }
}

function recordSort(label, conf, bin) {
  counts[bin] = (counts[bin] || 0) + 1;
  const binEl = el.bins.querySelector(`[data-bin="${bin}"]`);
  if (binEl) {
    binEl.querySelector(".count").textContent = counts[bin];
    binEl.classList.add("hit");
    requestAnimationFrame(() => requestAnimationFrame(() => binEl.classList.remove("hit")));
  }
  el.log.querySelector(".empty-row")?.remove();
  const li = document.createElement("li");
  const time = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
  const unsure = bin === UNCERTAIN_BIN;
  const color = unsure ? COLORS[UNCERTAIN_BIN] : COLORS[label];
  li.innerHTML = `<span class="what"><span class="sw" style="background:${color}"></span><b>${unsure ? "unsure" : label}</b></span>
    <span class="meta">${pct(conf)} · ${time}</span>`;
  el.log.prepend(li);
  toast(unsure ? "not sure, setting it aside for a human" : `sorted into ${binLabel(bin)}`, { color, sub: pct(conf) });
}

// Sonner-style toast: mount, then flip data-mounted on the next frame so the
// CSS transition runs. Exit is faster than enter.
function toast(text, { color = "#171717", sub = "", ms = 2200 } = {}) {
  const t = document.createElement("div");
  t.className = "toast";
  t.innerHTML = `<span class="sw" style="background:${color}"></span><span></span>${sub ? `<span class="sub">${sub}</span>` : ""}`;
  t.children[1].textContent = text;
  el.toasts.append(t);
  while (el.toasts.children.length > 3) el.toasts.firstElementChild.remove();
  requestAnimationFrame(() => requestAnimationFrame(() => (t.dataset.mounted = "true")));
  setTimeout(() => {
    t.dataset.leaving = "true";
    t.addEventListener("transitionend", () => t.remove(), { once: true });
    setTimeout(() => t.remove(), 400);
  }, ms);
}

function resetLog() {
  el.log.innerHTML = '<li class="empty-row">nothing sorted yet</li>';
  Object.keys(counts).forEach((k) => (counts[k] = 0));
  el.bins.querySelectorAll(".count").forEach((n) => (n.textContent = "0"));
}

// ---------- Wiring ----------
document.querySelectorAll(".seg").forEach((tab) => tab.addEventListener("click", () => {
  const mode = tab.dataset.mode;
  document.querySelectorAll(".seg").forEach((t) => {
    t.classList.toggle("active", t === tab);
    t.setAttribute("aria-selected", t === tab ? "true" : "false");
  });
  el.segmented.dataset.active = mode;
  $("liveMode").hidden = mode !== "live";
  $("uploadMode").hidden = mode !== "upload";
  if (mode !== "live") stopAll();
}));

el.startCam.addEventListener("click", () => startCamera());
el.stopBtn.addEventListener("click", stopAll);
el.cameraSelect.addEventListener("change", () => startCamera(el.cameraSelect.value));
el.videoFile.addEventListener("change", (e) => {
  if (!session) return toast("hang on, the model is still loading");
  if (e.target.files[0]) startVideoFile(e.target.files[0]);
});
el.photoFile.addEventListener("change", (e) => classifyPhoto(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); el.dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); el.dropzone.classList.remove("drag");
}));
el.dropzone.addEventListener("drop", (e) => classifyPhoto(e.dataTransfer.files[0]));
el.clearLog.addEventListener("click", resetLog);
el.threshold.addEventListener("input", () => {
  threshold = parseFloat(el.threshold.value);
  el.thrVal.textContent = pct(threshold);
  if (live) live.confThreshold = threshold;
});
el.boxSize.addEventListener("input", () => {
  boxFrac = parseFloat(el.boxSize.value);
  el.boxVal.textContent = pct(boxFrac);
});

// Installable app: the service worker caches the site, model, and runtime so
// it opens from the dock or desktop and keeps working offline.
if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("sw.js").catch((err) => console.warn("Service worker not registered", err));
}

// Show an "Install app" button where the browser supports installing (Chrome,
// Edge). Safari users use File > Add to Dock or Share > Add to Home Screen.
let installPrompt = null;
const installBtn = $("installBtn");
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  installPrompt = e;
  installBtn.hidden = false;
});
installBtn.addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  installBtn.hidden = true;
});
window.addEventListener("appinstalled", () => (installBtn.hidden = true));

resetLog();
loadModel();
