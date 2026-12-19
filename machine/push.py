"""Web push: a real phone notification for reminders and the morning briefing, with the page closed.

How it works (no accounts, no tokens to paste):
  * The server makes its own VAPID key pair once and keeps it in the (cloud) memory database.
  * Your phone's browser subscribes and hands the server an address at its push service (Google, Mozilla ...).
  * To notify you, the server sends an EMPTY, signed push to that address. The phone wakes the page's service
    worker, which asks the server (with your login cookie) what to show. So the text of your reminders never
    passes through Google's servers, and nothing needs encrypting here.
"""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

MAX_DEVICES = 5
TTL = 24 * 3600
# the push services browsers use; a subscription pointing anywhere else is refused (no server-side requests to random hosts)
ALLOWED_HOSTS = ("fcm.googleapis.com", "updates.push.services.mozilla.com", "push.services.mozilla.com",
                 "notify.windows.com", "web.push.apple.com", "push.apple.com")


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64u_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def endpoint_ok(url) -> bool:
    if not isinstance(url, str) or len(url) > 1000:
        return False
    parts = urllib.parse.urlparse(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and not parts.username and any(
        host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)


def default_http(url: str, headers: dict) -> int:
    req = urllib.request.Request(url, data=b"", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


class Vapid:
    """The server's signing key. Created once, then kept in the database so it survives restarts."""

    KEY = "push:vapid"

    def __init__(self, memory, subject: str = "mailto:admin@example.com"):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        self.subject = subject
        raw = memory.kv_get(self.KEY)
        if raw:
            self._key = serialization.load_der_private_key(b64u_decode(raw), None)
        else:
            self._key = ec.generate_private_key(ec.SECP256R1())
            memory.kv_set(self.KEY, b64u(self._key.private_bytes(
                serialization.Encoding.DER, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())))
        self.public = b64u(self._key.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint))

    def header(self, endpoint: str, now: float | None = None) -> str:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
        parts = urllib.parse.urlparse(endpoint)
        claims = {"aud": f"{parts.scheme}://{parts.netloc}", "exp": int(now or time.time()) + 12 * 3600,
                  "sub": self.subject}
        signing = (b64u(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode()) + "." +
                   b64u(json.dumps(claims, separators=(",", ":")).encode()))
        r, s = decode_dss_signature(self._key.sign(signing.encode(), ec.ECDSA(hashes.SHA256())))
        token = signing + "." + b64u(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        return f"vapid t={token}, k={self.public}"


class PushService:
    SUBS = "push:subs"

    def __init__(self, memory, vapid: Vapid, http=None, clock=time.time):
        self.memory, self.vapid, self.http, self.clock = memory, vapid, http or default_http, clock
        self.queue: list[dict] = []            # what the service worker will fetch when the push arrives

    # ---- devices -------------------------------------------------------------------------------
    def devices(self) -> list[dict]:
        try:
            return [d for d in json.loads(self.memory.kv_get(self.SUBS) or "[]") if isinstance(d, dict)]
        except ValueError:
            return []

    def _save(self, devices: list[dict]) -> None:
        self.memory.kv_set(self.SUBS, json.dumps(devices) if devices else "")

    def subscribe(self, sub) -> bool:
        endpoint = sub.get("endpoint") if isinstance(sub, dict) else None
        if not endpoint_ok(endpoint):
            raise ValueError("That notification address is not from a known push service.")
        devices = [d for d in self.devices() if d["endpoint"] != endpoint]
        devices.append({"endpoint": endpoint, "added": int(self.clock())})
        self._save(devices[-MAX_DEVICES:])
        return True

    def unsubscribe(self, endpoint) -> bool:
        devices = self.devices()
        keep = [d for d in devices if d["endpoint"] != endpoint]
        self._save(keep)
        return len(keep) != len(devices)

    # ---- sending ---------------------------------------------------------------------------------
    def notify(self, body: str, title: str = "THE MACHINE") -> int:
        """Queue one notification and wake every device. Returns how many devices were reached."""
        self.queue.append({"title": title[:60], "body": body[:300]})
        del self.queue[:-20]
        reached, alive = 0, []
        for d in self.devices():
            try:
                status = self.http(d["endpoint"], {"Authorization": self.vapid.header(d["endpoint"], self.clock()),
                                                   "TTL": str(TTL), "Urgency": "high", "Content-Length": "0"})
            except OSError:
                alive.append(d)                          # offline right now: keep the device, try next time
                continue
            if status in (404, 410):
                continue                                 # the phone removed the subscription: forget it
            alive.append(d)
            if 200 <= status < 300:
                reached += 1
        if len(alive) != len(self.devices()):
            self._save(alive)
        return reached

    def notify_reminder(self, text: str) -> int:
        return self.notify(text, "Reminder")

    def take_queue(self) -> list[dict]:
        out, self.queue = self.queue, []
        return out
