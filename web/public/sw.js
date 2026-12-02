// Service worker: lets the installed app open and run offline.
// Network first, so a new deploy (new model, new code) shows up as soon as
// the app is online. The cache is only the fallback.
const CACHE = "sorter-v3";
const SHELL = ["./", "index.html", "style.css", "app.js", "logic.js", "manifest.webmanifest", "icon-192.png", "icon-512.png"];
const RUNTIME_HOSTS = ["cdn.jsdelivr.net", "fonts.googleapis.com", "fonts.gstatic.com"]; // ONNX Runtime Web

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL).catch(() => {})).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);
  const cacheable = url.origin === self.location.origin || RUNTIME_HOSTS.includes(url.hostname);
  if (!cacheable || (req.method !== "GET" && req.method !== "HEAD")) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const key = url.origin === self.location.origin ? url.pathname : req.url; // ignore cache-busting query strings
    try {
      const res = await fetch(req);
      if (req.method === "GET" && (res.ok || res.type === "opaque")) cache.put(key, res.clone()); // opaque = Google Fonts CSS
      return res;
    } catch (err) {
      const hit = await cache.match(key);
      if (!hit) throw err;
      // The app checks the model with a HEAD request; answer it from the cached GET.
      return req.method === "HEAD" ? new Response(null, { status: 200, headers: hit.headers }) : hit;
    }
  })());
});
