// Service worker: lets Android install the page as an app, and shows notifications.
// Nothing is cached, so you always get the latest version and your conversations never sit in a cache.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", () => {});

// A push carries no text. Ask the server (your login cookie goes along) what to show.
self.addEventListener("push", (event) => {
  event.waitUntil((async () => {
    const wins = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    if (wins.some((w) => w.visibilityState === "visible")) return;   // you are looking at the app already
    let items = [];
    try {
      const r = await fetch("/api/notifications", { credentials: "same-origin" });
      if (r.ok) items = (await r.json()).items || [];
    } catch (e) { /* offline or not logged in */ }
    if (!items.length) items = [{ title: "THE MACHINE", body: "You have something waiting." }];
    for (const it of items) {
      await self.registration.showNotification(it.title || "THE MACHINE", {
        body: it.body || "", icon: "/icon-192.png", badge: "/icon-192.png", tag: "machine", renotify: true });
    }
  })());
});
self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  event.waitUntil((async () => {
    const wins = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    if (wins.length) return wins[0].focus();
    return self.clients.openWindow("/");
  })());
});
