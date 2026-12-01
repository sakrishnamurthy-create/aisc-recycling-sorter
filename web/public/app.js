import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import {
  IMG_SIZE, BIN_MAP, UNCERTAIN_BIN, LiveClassifier,
  preprocessRGBA, rgbToBatch, averagedProbs, argmax, binFor,
} from "./logic.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const COLORS = { glass: "#10b981", metal: "#94a3b8", paper: "#f59e0b", plastic: "#3b82f6", [UNCERTAIN_BIN]: "#ef4444" };
const INFER_EVERY_MS = 150; // same throttle as infer.py's webcam path

const $ = (id) => document.getElementById(id);
const el = {
  status: $("modelStatus"), startCam: $("startCam"), stopBtn: $("stopBtn"), cameraSelect: $("cameraSelect"),
  video: $("video"), overlay: $("overlay"), stageEmpty: $("stageEmpty"), toast: $("toast"), fps: $("fps"),
  videoFile: $("videoFile"), photoFile: $("photoFile"), photo: $("photo"), dropzone: $("dropzone"),
  dropEmpty: $("dropEmpty"), predLabel: $("predLabel"), predStatus: $("predStatus"), bars: $("bars"),
  bins: $("bins"), log: $("log"), clearLog: $("clearLog"), threshold: $("threshold"), thrVal: $("thrVal"),
  boxSize: $("boxSize"), boxVal: $("boxVal"), modelMissing: $("modelMissing"),
};

let session = null;
let classes = [];
let live = null;
let stream = null;
let running = false;
let busy = false;
let lastInfer = 0;
let inferTimes = [];
let toastTimer = null;
const counts = {};
let threshold = parseFloat(el.threshold.value);
let boxFrac = parseFloat(el.boxSize.value);

// ---------- Model ----------
async function loadModel() {
  try {
    // Optional model-info.json (written by export_onnx.py): a label for the
    // model, and, if the file was split into parts, the list of parts.
    let info = { label: "Model ready", demo: false };
    try {
      const r = await fetch("model-info.json", { cache: "no-store" });
      if (r.ok) info = { ...info, ...(await r.json()) };
    } catch {}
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
    setStatus(info.label, info.demo ? "ready demo" : "ready");
    el.startCam.disabled = false;
  } catch (err) {
    console.error(err);
    setStatus(err.missing ? "No model deployed" : "Model failed to load", "error");
    if (err.missing) el.modelMissing.hidden = false;
  }
}

function setStatus(text, cls) {
  el.status.textContent = text;
  el.status.className = `chip ${cls}`;
}

// ---------- Preprocessing (same as infer.py: Resize 255, CenterCrop 224, normalize) ----------
const work = document.createElement("canvas");
const wctx = work.getContext("2d", { willReadFrequently: true });

// Copy the region at native resolution (no browser scaling), then resize with
// the exact Pillow bilinear filter used in training.
function toBatch(source, sx, sy, sw, sh) {
  work.width = sw;
  work.height = sh;
  wctx.drawImage(source, sx, sy, sw, sh, 0, 0, sw, sh);
  const rgba = wctx.getImageData(0, 0, sw, sh).data;
  return rgbToBatch(preprocessRGBA(rgba, sw, sh));
}

async function predict(batch) {
  const input = new ort.Tensor("float32", batch, [2, 3, IMG_SIZE, IMG_SIZE]);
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
    const msg = err.name === "NotAllowedError"
      ? "Camera permission was blocked. Allow camera access for this site in your browser, then try again."
      : `Couldn't open the camera (${err.name}). Is another app using it?`;
    showToast(msg, 6000);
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
    const avg = inferTimes.reduce((a, b) => a + b, 0) / inferTimes.length;
    el.fps.textContent = `${avg.toFixed(0)} ms per check`;
    lastInfer = t1;
    busy = false;
  }
}

function drawOverlay() {
  const v = el.video, c = el.overlay;
  if (!v.videoWidth) return;
  if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const box = centerBox(c.width, c.height, boxFrac);
  const confident = live && live.conf >= threshold;
  const lw = Math.max(3, c.width / 250);
  ctx.lineWidth = lw;
  ctx.strokeStyle = confident ? "#10b981" : "#f59e0b";
  ctx.setLineDash(confident ? [] : [lw * 4, lw * 3]);
  ctx.strokeRect(box.x, box.y, box.side, box.side);
  ctx.setLineDash([]);
  ctx.font = `600 ${Math.round(c.width / 45)}px system-ui, sans-serif`;
  ctx.fillStyle = ctx.strokeStyle;
  ctx.textAlign = "center";
  ctx.fillText("hold item inside the box", c.width / 2, box.y + box.side + c.width / 35);
}

// ---------- Photo upload ----------
async function classifyPhoto(file) {
  if (!session || !file || !file.type.startsWith("image/")) return;
  const url = URL.createObjectURL(file);
  el.photo.src = url;
  await el.photo.decode();
  el.photo.hidden = false;
  el.dropEmpty.hidden = true;
  const probs = await predict(toBatch(el.photo, 0, 0, el.photo.naturalWidth, el.photo.naturalHeight));
  const idx = argmax(probs);
  const label = classes[idx], conf = probs[idx];
  renderPrediction(probs, label, conf, false);
  recordSort(label, conf, binFor(label, conf, threshold));
}

// ---------- UI rendering ----------
function buildBars() {
  el.bars.innerHTML = classes.map((c) => `
    <div class="bar"><span class="name">${c}</span>
      <div class="track"><div class="fill" id="fill-${c}" style="width:0;background:${COLORS[c] || "#10b981"}"></div></div>
      <span class="pct" id="pct-${c}">0%</span></div>`).join("");
}

function buildBins() {
  const bins = [...classes.map((c) => ({ key: BIN_MAP[c] || c, name: c, color: COLORS[c] })),
    { key: UNCERTAIN_BIN, name: "unsure", color: COLORS[UNCERTAIN_BIN] }];
  el.bins.innerHTML = bins.map((b) => {
    counts[b.key] = 0;
    return `<div class="bin" data-bin="${b.key}"><div class="swatch" style="background:${b.color}"></div>
      <div class="count">0</div><div class="name">${b.name}</div></div>`;
  }).join("");
}

function renderPrediction(probs, label, conf, isLive) {
  classes.forEach((c, i) => {
    const p = probs ? probs[i] : 0;
    document.getElementById(`fill-${c}`).style.width = `${(p * 100).toFixed(1)}%`;
    document.getElementById(`pct-${c}`).textContent = `${Math.round(p * 100)}%`;
  });
  const confident = conf >= threshold;
  el.predLabel.textContent = confident ? label : "Unsure";
  el.predLabel.style.color = confident ? COLORS[label] : "var(--muted)";
  if (confident) {
    el.predStatus.textContent = isLive && live.armed
      ? `${Math.round(conf * 100)}% sure, holding steady (${Math.min(live.streak, live.stableNeeded)}/${live.stableNeeded})`
      : `${Math.round(conf * 100)}% sure`;
  } else {
    el.predStatus.textContent = `Best guess ${label} at ${Math.round(conf * 100)}%, below the ${Math.round(threshold * 100)}% needed`;
  }
}

function recordSort(label, conf, bin) {
  counts[bin] = (counts[bin] || 0) + 1;
  const binEl = el.bins.querySelector(`[data-bin="${bin}"]`);
  if (binEl) {
    binEl.querySelector(".count").textContent = counts[bin];
    binEl.classList.add("hit");
    setTimeout(() => binEl.classList.remove("hit"), 600);
  }
  el.log.querySelector(".empty")?.remove();
  const li = document.createElement("li");
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  li.innerHTML = `<span><b style="color:${COLORS[label]};text-transform:capitalize">${label}</b> ${Math.round(conf * 100)}% &rarr; ${bin}</span><span class="t">${time}</span>`;
  el.log.prepend(li);
  showToast(bin === UNCERTAIN_BIN ? "Unsure, needs a human look" : `Sorted → ${bin}`);
}

function showToast(text, ms = 2200) {
  el.toast.textContent = text;
  el.toast.hidden = false;
  el.toast.style.animation = "none";
  void el.toast.offsetWidth;
  el.toast.style.animation = "";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.toast.hidden = true), ms);
}

function resetLog() {
  el.log.innerHTML = '<li class="empty">Nothing sorted yet</li>';
  Object.keys(counts).forEach((k) => (counts[k] = 0));
  el.bins.querySelectorAll(".count").forEach((n) => (n.textContent = "0"));
}

// ---------- Wiring ----------
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
  const mode = tab.dataset.mode;
  $("liveMode").hidden = mode !== "live";
  $("uploadMode").hidden = mode !== "upload";
  if (mode !== "live") stopAll();
}));

el.startCam.addEventListener("click", () => startCamera());
el.stopBtn.addEventListener("click", stopAll);
el.cameraSelect.addEventListener("change", () => startCamera(el.cameraSelect.value));
el.videoFile.addEventListener("change", (e) => {
  if (!session) return showToast("The model is still loading");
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
  el.thrVal.textContent = `${Math.round(threshold * 100)}%`;
  if (live) live.confThreshold = threshold;
});
el.boxSize.addEventListener("input", () => {
  boxFrac = parseFloat(el.boxSize.value);
  el.boxVal.textContent = `${Math.round(boxFrac * 100)}%`;
});

resetLog();
loadModel();
