// Minimal service worker: lets Android install the page as an app. Nothing is cached, so you always get the
// latest version and your conversations never sit in a cache.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", () => {});
