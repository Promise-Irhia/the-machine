"""The phone app's server: a small, dependency-free web server around the same brain the PC app uses.

Open the address on your phone (Chrome on Android), log in with your password, and talk or type. It serves:
    /                    the chat page (a Progressive Web App: "Add to Home screen" makes it an app)
    /api/login, /api/chat, /api/poll, /api/state, /api/files, /api/upload
Everything except the page itself needs a login. The password is set with MACHINE_WEB_PASSWORD; without
it the server refuses to start, so nobody can spend your credit.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

from .personas import PERSONAS

STATIC = Path(__file__).resolve().parent / "web_static"
SESSION_SECONDS = 30 * 24 * 3600
MAX_CHAT_BYTES = 20_000
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_FACT_CHARS = 600
LOGIN_FAILS, LOGIN_WINDOW = 5, 15 * 60
CHAT_PER_MINUTE = 20
UPLOAD_TYPES = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp", ".gif"}
INLINE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
# commands that make sense on a phone; everything else (microphone, local files, the PC) is blocked here
WEB_COMMANDS = {"help", "personas", "persona", "set", "memory", "forget", "reflect", "clear", "provider", "models",
                "reasoning", "search", "cost", "bets", "reminders", "name", "names", "briefing", "limits",
                "settle"}
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/sw.js": ("sw.js", "text/javascript; charset=utf-8"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
}


class Auth:
    """Password login with signed, expiring session cookies and a lockout after repeated failures."""

    def __init__(self, password: str, clock=time.time):
        if len(password or "") < 8:
            raise ValueError("MACHINE_WEB_PASSWORD must be set and at least 8 characters long")
        self.password, self.clock = password, clock
        self._key = hashlib.sha256(b"machine-web-session|" + password.encode()).digest()
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def locked(self, ip: str) -> bool:
        now = self.clock()
        with self._lock:
            recent = [t for t in self._fails.get(ip, []) if now - t < LOGIN_WINDOW]
            self._fails[ip] = recent
            return len(recent) >= LOGIN_FAILS

    def check(self, ip: str, attempt: str) -> bool:
        if self.locked(ip):
            return False
        ok = hmac.compare_digest(hashlib.sha256(attempt.encode()).digest(),
                                 hashlib.sha256(self.password.encode()).digest())
        if not ok:
            with self._lock:
                self._fails.setdefault(ip, []).append(self.clock())
        else:
            with self._lock:
                self._fails.pop(ip, None)
        return ok

    def token(self) -> str:
        payload = f"{int(self.clock()) + SESSION_SECONDS}.{secrets.token_hex(8)}"
        sig = hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def valid(self, token: str | None) -> bool:
        if not token or token.count(".") != 2:
            return False
        expires, nonce, sig = token.split(".")
        good = hmac.new(self._key, f"{expires}.{nonce}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, good):
            return False
        return expires.isdigit() and int(expires) > self.clock()


def safe_filename(name: str) -> str:
    base = os.path.basename(unquote(name or "").replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "-", stem).strip(" .-")[:80] or "file"
    return stem + ext.lower()


class WebApp:
    """One shared brain behind a lock: this is a personal assistant for one person."""

    def __init__(self, app, password: str, syncer=None, clock=time.time, secure_cookie: bool = True):
        self.app, self.syncer, self.clock = app, syncer, clock
        self.auth = Auth(password, clock)
        self.secure_cookie = secure_cookie
        self.lock = threading.Lock()
        self.tz = None
        self._chats: deque = deque()
        self.notifiers: list = []            # called with each due reminder's text (Telegram)
        self.bot = None                      # the Telegram bot, when configured
        self._due: list[str] = []            # reminders waiting for the open page to show them
        self.push = None                     # PushService (phone notifications), when available
        self._pusher_started = False
        # things that act on the server itself are switched off: the phone must never open or read the server
        app.tools.confirm = lambda prompt: False
        app.tools.screen_grabber = self._no_screen
        self.workspace = app.tools.workspace
        saved_tz = app.memory.kv_get("tz")
        if saved_tz:
            self.set_timezone(saved_tz, remember=False)

    @staticmethod
    def _no_screen():
        raise RuntimeError("Looking at a screen is not possible from the phone app.")

    # ---- state -----------------------------------------------------------------------
    def state(self) -> dict:
        brain = self.app.brain
        return {
            "persona": brain.persona if brain else "jarvis",
            "title": PERSONAS[brain.persona]["title"] if brain else "",
            "greeting": brain.greeting(brain.persona) if brain else "No AI is connected. Check the server's keys.",
            "personas": [{"key": k, "title": v["title"], "name": (brain.names.get(k) if brain else None),
                          "gender": v["voice"]["gender"].lower()} for k, v in PERSONAS.items()],
            "provider": brain.provider if brain else None,
            "model": brain.model if brain else None,
            "connected": brain is not None,
        }

    def rate_ok(self) -> bool:
        now = self.clock()
        while self._chats and now - self._chats[0] > 60:
            self._chats.popleft()
        if len(self._chats) >= CHAT_PER_MINUTE:
            return False
        self._chats.append(now)
        return True

    def list_files(self) -> list[dict]:
        out = []
        for p in sorted(self.workspace.iterdir(), key=lambda q: q.stat().st_mtime, reverse=True):
            if p.is_file() and not p.name.startswith("."):
                out.append({"name": p.name, "bytes": p.stat().st_size})
        return out[:200]

    def set_timezone(self, tz: str | None, remember: bool = True) -> bool:
        """Use the phone's time zone for 'remind me at 5 pm', 'good morning' and the clock (the host runs on UTC)."""
        if not tz or len(tz) > 64 or not re.fullmatch(r"[A-Za-z0-9_+\-/]+", tz):
            return False
        try:
            from zoneinfo import ZoneInfo
            ZoneInfo(tz)
        except Exception:
            return False
        os.environ["TZ"] = tz
        if hasattr(time, "tzset"):
            time.tzset()
        if remember and tz != self.tz:
            self.app.memory.kv_set("tz", tz)      # Telegram and reminders keep using it when no page is open
        self.tz = tz
        return True

    def save_upload(self, name: str, data: bytes) -> str:
        """Store an uploaded file in the workspace under a safe, unused name; returns the name."""
        name = safe_filename(name)
        if os.path.splitext(name)[1] not in UPLOAD_TYPES:
            raise ValueError("That file type is not supported.")
        if not data or len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("File is empty or larger than 15 MB.")
        target, n = self.workspace / name, 1
        while target.exists():
            n += 1
            target = self.workspace / f"{Path(name).stem}-{n}{Path(name).suffix}"
        target.write_bytes(data)
        return target.name

    # ---- memory manager -----------------------------------------------------------------------
    def memory_list(self) -> list[dict]:
        with self.lock:
            return [{"id": f["id"], "category": f["category"], "content": f["content"]}
                    for f in self.app.memory.list_facts(500)]

    def memory_change(self, action: str, fact_id=None, content: str = "", category: str = "") -> dict:
        content = (content or "").strip()
        if len(content) > MAX_FACT_CHARS:
            raise ValueError("That memory is too long.")
        with self.lock:
            mem = self.app.memory
            if action == "add":
                new_id = mem.add_fact(content, category or "general")
                result = {"id": new_id}
            elif action == "edit" and isinstance(fact_id, int):
                result = {"ok": mem.update_fact(fact_id, content, category or None)}
            elif action == "delete" and isinstance(fact_id, int):
                result = {"ok": mem.forget(fact_id)}
            else:
                raise ValueError("bad request")
            if self.syncer is not None:
                self.syncer.touch()
        return result

    def chat(self, text: str, tz: str | None = None, on_text=None) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty message")
        self.set_timezone(tz)
        before = {f["name"] for f in self.list_files()}
        lines: list[str] = []
        with self.lock:
            app = self.app
            app.out = app.tools.notify = lines.append
            app.last_reply = ""
            app.tools.actions = []
            app.on_text = on_text
            try:
                if text.startswith("/"):
                    cmd = text[1:].partition(" ")[0].lower()
                    if cmd in WEB_COMMANDS:
                        app.command(text)
                    else:
                        lines.append(f"/{cmd} is not available in the phone app. Try /help for the rest.")
                else:
                    app.converse(text)
            except Exception as exc:
                lines.append(app._api_error(exc, app._provider_name()))
            finally:
                app.on_text = None
            if self.syncer is not None:
                self.syncer.touch()
        new_files = [f for f in self.list_files() if f["name"] not in before]
        actions, self.app.tools.actions = list(self.app.tools.actions), []
        brain = self.app.brain
        return {
            "text": "\n".join(lines).strip(),
            "reply": self.app.last_reply,
            "persona": brain.persona if brain else "jarvis",
            "title": PERSONAS[brain.persona]["title"] if brain else "",
            "files": new_files,
            "actions": actions,
        }

    # ---- reminders -----------------------------------------------------------------------------
    def collect_due(self) -> None:
        """Take reminders that are due, hand them to Telegram (if set up) and keep them for the open page."""
        with self.lock:
            due = self.app.memory.take_due_reminders()
        if not due:
            return
        if self.syncer is not None:
            self.syncer.touch()
        for r in due:
            self._due.append(r["text"])
            del self._due[:-50]
            for notify in self.notifiers:
                try:
                    notify(r["text"])
                except Exception as exc:              # a Telegram outage must not lose the on-page reminder
                    print(f"Reminder push failed: {type(exc).__name__}")

    def poll(self) -> dict:
        self.collect_due()
        out, self._due = self._due, []
        return {"reminders": out, "messages": self.take_inbox()}

    # ---- morning briefing (sent as a notification at the time you chose) -----------------------
    INBOX = "inbox"

    def take_inbox(self) -> list[str]:
        with self.lock:
            raw = self.app.memory.kv_get(self.INBOX)
            if not raw:
                return []
            self.app.memory.kv_set(self.INBOX, "")
        try:
            return [str(m) for m in json.loads(raw)][-5:]
        except ValueError:
            return []

    def _inbox_add(self, text: str) -> None:
        with self.lock:
            try:
                items = json.loads(self.app.memory.kv_get(self.INBOX) or "[]")
            except ValueError:
                items = []
            self.app.memory.kv_set(self.INBOX, json.dumps((items + [text])[-5:]))

    def briefing_due(self, now: float | None = None) -> bool:
        """True once a day, within four hours after the chosen time (not hours later)."""
        mem = self.app.memory
        at = mem.kv_get("briefing:time")
        if not at or not re.fullmatch(r"\d{2}:\d{2}", at):
            return False
        t = time.localtime(now or self.clock())
        today = time.strftime("%Y-%m-%d", t)
        if mem.kv_get("briefing:last") == today:
            return False
        minutes = t.tm_hour * 60 + t.tm_min
        want = int(at[:2]) * 60 + int(at[3:])
        return want <= minutes < want + 240

    def send_briefing(self) -> None:
        mem = self.app.memory
        mem.kv_set("briefing:last", time.strftime("%Y-%m-%d", time.localtime(self.clock())))
        result = self.chat("Good morning. Give me my briefing. Keep it under 120 words.")
        text = result["reply"] or result["text"]
        if not text:
            return
        self._inbox_add(text)
        if self.syncer is not None:
            self.syncer.touch()
        first = " ".join(text.split())
        if self.push is not None:
            self.push.notify(first[:240], "Good morning")
        for notify in self.notifiers:
            if getattr(notify, "__self__", None) is not self.push:      # the phone push was sent above
                try:
                    notify(first[:300])
                except Exception as exc:
                    print(f"Briefing push failed: {type(exc).__name__}")

    def start_reminder_pusher(self, every: float = 15.0) -> None:
        """With Telegram on, reminders are sent when due even if no page is open."""
        if self._pusher_started:
            return
        self._pusher_started = True

        def loop():
            while True:
                time.sleep(every)
                try:
                    self.collect_due()
                    if self.briefing_due():
                        self.send_briefing()
                except Exception as exc:
                    print(f"Reminder check failed: {type(exc).__name__}")
        threading.Thread(target=loop, daemon=True, name="reminder-push").start()


def make_handler(web: WebApp):
    auth = web.auth

    class Handler(BaseHTTPRequestHandler):
        server_version = "Machine"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = 30                      # drop connections that stall (slow-loris)

        def log_message(self, fmt, *args):            # never log paths with tokens or message text
            return

        # ---- helpers ------------------------------------------------------------------
        def _ip(self) -> str:
            fwd = self.headers.get("X-Forwarded-For", "")
            return fwd.split(",")[-1].strip() if fwd else self.client_address[0]

        def _headers(self, status: int, ctype: str, length: int | None, extra: dict | None = None, cache: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
                             "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            if not cache:
                self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _json(self, status: int, data: dict, extra: dict | None = None):
            body = json.dumps(data).encode()
            if status >= 400:                     # an unread request body must not confuse the next request
                self.close_connection = True
                extra = dict(extra or {}, Connection="close")
            self._headers(status, "application/json", len(body), extra)
            self.wfile.write(body)

        def _cookie(self) -> str | None:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "machine_session":
                    return v
            return None

        def _authed(self) -> bool:
            return auth.valid(self._cookie())

        def _csrf_ok(self) -> bool:
            return self.headers.get("X-Machine") == "1"

        def _body(self, limit: int) -> bytes | None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if n < 0 or n > limit:
                return None
            return self.rfile.read(n)

        def _need_auth(self) -> bool:
            if not self._authed():
                self._json(401, {"error": "login required"})
                return False
            return True

        # ---- streaming chat -------------------------------------------------------------------
        def _chat_stream(self):
            raw = self._body(MAX_CHAT_BYTES)
            if raw is None:
                return self._json(413, {"error": "message too long"})
            try:
                body = json.loads(raw)
                text, tz = str(body.get("text", "")), body.get("tz")
            except (ValueError, AttributeError):
                return self._json(400, {"error": "bad request"})
            if not text.strip():
                return self._json(400, {"error": "empty message"})
            if not web.rate_ok():
                return self._json(429, {"error": "Slow down a little."})
            self.close_connection = True
            self._headers(200, "text/event-stream", None,
                          {"Connection": "close", "X-Accel-Buffering": "no"})
            wlock, state = threading.Lock(), {"alive": True}

            def emit(obj=None, comment=None):
                if not state["alive"]:
                    return
                data = (f": {comment}\n\n" if comment else f"data: {json.dumps(obj)}\n\n").encode()
                with wlock:
                    try:
                        self.wfile.write(data)
                        self.wfile.flush()
                    except (OSError, ValueError):
                        state["alive"] = False        # the phone went away: finish the answer quietly

            def on_text(piece):
                emit({"t": "reset"} if piece is None else {"t": "delta", "d": piece})

            done = threading.Event()

            def beat():                              # keeps proxies from closing a quiet connection
                while not done.wait(10):
                    emit(comment="ping")
            threading.Thread(target=beat, daemon=True).start()
            try:
                result = web.chat(text, tz if isinstance(tz, str) else None, on_text=on_text)
                emit(dict(result, t="done"))
            except ValueError as exc:
                emit({"t": "error", "error": str(exc)})
            except Exception as exc:
                emit({"t": "error", "error": f"Something went wrong ({type(exc).__name__})."})
            finally:
                done.set()

        # ---- Telegram webhook ------------------------------------------------------------------
        def _telegram(self, path):
            bot = web.bot
            if bot is None or not hmac.compare_digest(path[len("/telegram/"):], bot.path_secret):
                return self._json(404, {"error": "not found"})
            if not bot.verify(self.headers.get("X-Telegram-Bot-Api-Secret-Token")):
                return self._json(403, {"error": "bad request"})
            raw = self._body(1_000_000)
            try:
                update = json.loads(raw or b"{}")
            except ValueError:
                return self._json(400, {"error": "bad request"})
            self._json(200, {"ok": True})                 # answer Telegram at once; the reply is sent afterwards
            if bot.fresh(update.get("update_id")) and web.rate_ok():
                threading.Thread(target=bot.handle_update, args=(update, web), daemon=True).start()

        # ---- GET -----------------------------------------------------------------------------
        def do_GET(self):
            url = urlparse(self.path)
            path = url.path
            if path in STATIC_FILES:
                name, ctype = STATIC_FILES[path]
                data = (STATIC / name).read_bytes()
                return self._headers(200, ctype, len(data), cache=False) or self.wfile.write(data)
            if path == "/healthz":
                return self._json(200, {"ok": True})
            if path == "/api/state":
                if not self._need_auth():
                    return
                return self._json(200, web.state())
            if path == "/api/poll":
                if not self._need_auth():
                    return
                return self._json(200, web.poll())
            if path == "/api/files":
                if not self._need_auth():
                    return
                return self._json(200, {"files": web.list_files()})
            if path == "/api/memory":
                if not self._need_auth():
                    return
                return self._json(200, {"facts": web.memory_list()})
            if path == "/api/push/key":
                if not self._need_auth():
                    return
                if web.push is None:
                    return self._json(200, {"enabled": False})
                return self._json(200, {"enabled": True, "key": web.push.vapid.public,
                                        "devices": len(web.push.devices())})
            if path == "/api/notifications":      # the service worker asks what to show after a push
                if not self._need_auth():
                    return
                items = web.push.take_queue() if web.push is not None else []
                return self._json(200, {"items": items})
            if path.startswith("/api/files/"):
                if not self._need_auth():
                    return
                name = safe_filename(path[len("/api/files/"):])
                target = (web.workspace / name).resolve()
                if not target.is_file() or not target.is_relative_to(web.workspace):
                    return self._json(404, {"error": "no such file"})
                ext = target.suffix.lower()
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                disp = "inline" if ext in INLINE_TYPES else "attachment"
                data = target.read_bytes()
                return self._headers(200, ctype, len(data), {"Content-Disposition": f'{disp}; filename="{name}"'}) \
                    or self.wfile.write(data)
            self._json(404, {"error": "not found"})

        # ---- POST ----------------------------------------------------------------------------
        def do_POST(self):
            path = urlparse(self.path).path
            if path.startswith("/telegram/"):
                return self._telegram(path)
            if not self._csrf_ok():
                return self._json(403, {"error": "bad request"})
            if path == "/api/login":
                raw = self._body(2000)
                try:
                    attempt = str(json.loads(raw or b"{}").get("password", ""))
                except (ValueError, AttributeError):
                    return self._json(400, {"error": "bad request"})
                ip = self._ip()
                if auth.locked(ip):
                    return self._json(429, {"error": "Too many wrong passwords. Try again in 15 minutes."})
                if not auth.check(ip, attempt):
                    time.sleep(0.5)
                    return self._json(401, {"error": "Wrong password."})
                flags = "HttpOnly; SameSite=Strict; Path=/; Max-Age=%d" % SESSION_SECONDS
                if web.secure_cookie:
                    flags += "; Secure"
                return self._json(200, {"ok": True}, {"Set-Cookie": f"machine_session={auth.token()}; {flags}"})
            if path == "/api/logout":
                return self._json(200, {"ok": True}, {"Set-Cookie": "machine_session=; Max-Age=0; Path=/"})
            if not self._need_auth():
                return
            if path == "/api/chat":
                raw = self._body(MAX_CHAT_BYTES)
                if raw is None:
                    return self._json(413, {"error": "message too long"})
                try:
                    body = json.loads(raw)
                    text, tz = str(body.get("text", "")), body.get("tz")
                except (ValueError, AttributeError):
                    return self._json(400, {"error": "bad request"})
                if not web.rate_ok():
                    return self._json(429, {"error": "Slow down a little."})
                try:
                    return self._json(200, web.chat(text, tz if isinstance(tz, str) else None))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
            if path == "/api/chat/stream":
                return self._chat_stream()
            if path in ("/api/push/subscribe", "/api/push/unsubscribe", "/api/push/test"):
                if web.push is None:
                    return self._json(404, {"error": "Notifications are not available on this server."})
                raw = self._body(5000)
                try:
                    body = json.loads(raw or b"{}")
                    if path == "/api/push/subscribe":
                        web.push.subscribe(body.get("subscription"))
                        if web.syncer is not None:
                            web.syncer.touch()
                        return self._json(200, {"ok": True})
                    if path == "/api/push/unsubscribe":
                        ok = web.push.unsubscribe(body.get("endpoint"))
                        if web.syncer is not None:
                            web.syncer.touch()
                        return self._json(200, {"ok": ok})
                    reached = web.push.notify("This is a test. If you can read it, notifications work.", "Test")
                    return self._json(200, {"ok": True, "reached": reached})
                except (ValueError, AttributeError) as exc:
                    return self._json(400, {"error": str(exc) if isinstance(exc, ValueError) else "bad request"})
            if path == "/api/memory":
                raw = self._body(5000)
                try:
                    body = json.loads(raw or b"{}")
                    fid = body.get("id")
                    return self._json(200, web.memory_change(
                        str(body.get("action", "")), fid if isinstance(fid, int) and not isinstance(fid, bool) else None,
                        str(body.get("content", "")), str(body.get("category", ""))[:30]))
                except (ValueError, AttributeError) as exc:
                    return self._json(400, {"error": str(exc) if isinstance(exc, ValueError) else "bad request"})
            if path == "/api/upload":
                qs = parse_qs(urlparse(self.path).query)
                name = safe_filename((qs.get("name") or ["file"])[0])
                if os.path.splitext(name)[1] not in UPLOAD_TYPES:
                    return self._json(415, {"error": "That file type is not supported."})
                data = self._body(MAX_UPLOAD_BYTES)
                if not data:
                    return self._json(413, {"error": "File is empty or larger than 15 MB."})
                return self._json(200, {"name": web.save_upload(name, data)})
            self._json(404, {"error": "not found"})

    return Handler


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):      # a phone dropping off the network is normal
        import sys
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_server(web: WebApp, host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    server = QuietServer((host, port), make_handler(web))
    server.daemon_threads = True
    return server


def build_web(cfg_loader=None):
    """Create the real server from environment variables (used by server.py)."""
    from .app import build_app
    from .sync import Syncer, make_store, restore_if_empty

    from .config import Config
    cfg = Config.load()
    password = os.environ.get("MACHINE_WEB_PASSWORD", "")
    Auth(password)                                      # fail fast with a clear message
    store = make_store(cfg)                             # Neon if DATABASE_URL is set, else Upstash, else none
    db = cfg.data_dir / "machine.db"
    if restore_if_empty(db, store):
        print("Restored memory from the cloud store.")
    app = build_app()
    syncer = Syncer(app.memory, store) if store is not None else None
    if syncer is not None:
        syncer.dirty = False
        syncer.start_background()
    secure = os.environ.get("MACHINE_WEB_INSECURE", "").strip() != "1"
    web = WebApp(app, password, syncer, secure_cookie=secure)
    setup_push(web)
    setup_telegram(web, password)
    web.start_reminder_pusher()
    return web, syncer


def setup_push(web: WebApp, http=None) -> None:
    """Phone notifications. Needs the 'cryptography' package; without it the app still works, just without them."""
    try:
        from .push import PushService, Vapid
        subject = os.environ.get("MACHINE_PUSH_CONTACT", "").strip() or "mailto:admin@example.com"
        web.push = PushService(web.app.memory, Vapid(web.app.memory, subject), http=http, clock=web.clock)
    except ImportError:
        print("Notifications are off: install the 'cryptography' package (pip install -r requirements-web.txt).")
        return
    web.notifiers.append(web.push.notify_reminder)
    print("Phone notifications are available.")


def setup_telegram(web: WebApp, password: str, env=None, http=None) -> None:
    """Turn Telegram on when TELEGRAM_BOT_TOKEN is set. The token is never printed."""
    from .telegram import TelegramBot, TelegramError, derive_secrets
    env = os.environ if env is None else env
    token = (env.get("TELEGRAM_BOT_TOKEN") or "").strip().strip("\"'")
    if not token:
        return
    try:
        path_secret, header_secret = derive_secrets(token, password)
        bot = TelegramBot(token, (env.get("TELEGRAM_CHAT_ID") or "").strip(), path_secret, header_secret, http=http)
    except ValueError as exc:
        print(f"Telegram is off: {exc}")
        return
    web.bot = bot
    base = (env.get("PUBLIC_URL") or env.get("RENDER_EXTERNAL_URL") or "").strip()
    if not base:
        print("Telegram is off: no public address (Render sets RENDER_EXTERNAL_URL; elsewhere set PUBLIC_URL).")
        return
    try:
        bot.set_webhook(base)
    except TelegramError as exc:
        print(f"Telegram webhook failed: {exc}")
        return
    if bot.chat_id is None:
        print("Telegram is connected, but TELEGRAM_CHAT_ID is not set yet: message your bot to get the number.")
    else:
        web.notifiers.append(bot.notify)
        web.start_reminder_pusher()
        print("Telegram is connected. Reminders are sent there.")
