"""Telegram: talk to THE MACHINE from the Telegram app, and get reminders there even when the phone page is closed.

Telegram calls the server (a webhook) whenever you write to your bot, which also wakes a sleeping free Render
service. Only YOUR chat is answered: the bot token alone is not enough, you must also set TELEGRAM_CHAT_ID.
No extra packages: plain HTTPS from the standard library.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import mimetypes
import os
import secrets
import threading
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.telegram.org"
MAX_TEXT = 3900                       # Telegram's limit is 4096 characters per message
MAX_DOWNLOAD = 15 * 1024 * 1024
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


class TelegramError(Exception):
    pass


def default_http(method: str, url: str, body: bytes | None, headers: dict) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=40) as resp:
        return resp.read(MAX_DOWNLOAD + 1024)


def split_text(text: str, size: int = MAX_TEXT) -> list[str]:
    text = text.strip() or "(empty)"
    parts = []
    while len(text) > size:
        cut = text.rfind("\n", 0, size)
        cut = cut if cut > size // 2 else size
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    parts.append(text)
    return parts


def derive_secrets(token: str, password: str) -> tuple[str, str]:
    """(url path secret, header secret): derived from the token and password, so nothing extra to configure."""
    h = hmac.new(password.encode(), b"telegram|" + token.encode(), hashlib.sha256).hexdigest()
    return h[:40], h[40:64]


class TelegramBot:
    def __init__(self, token: str, chat_id: str | int | None, path_secret: str, header_secret: str, http=None):
        if not token or ":" not in token:
            raise ValueError("TELEGRAM_BOT_TOKEN looks wrong (it should look like 123456:ABC...)")
        self.token = token
        self.chat_id = int(chat_id) if str(chat_id or "").lstrip("-").isdigit() else None
        self.path_secret, self.header_secret = path_secret, header_secret
        self.http = http or default_http
        self.last_update = 0
        self._lock = threading.Lock()

    # ---- raw API -------------------------------------------------------------------------------
    def _clean(self, text: str) -> str:
        return str(text).replace(self.token, "<token>")

    def api(self, method: str, payload: dict | None = None, files: dict | None = None) -> dict:
        url = f"{API}/bot{self.token}/{method}"
        try:
            if files:
                boundary = secrets.token_hex(16)
                body = self._multipart(boundary, payload or {}, files)
                raw = self.http("POST", url, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
            else:
                raw = self.http("POST", url, json.dumps(payload or {}).encode(), {"Content-Type": "application/json"})
            data = json.loads(raw)
        except urllib.error.HTTPError as exc:
            raise TelegramError(self._clean(f"Telegram said HTTP {exc.code} for {method}")) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise TelegramError(self._clean(f"Could not reach Telegram ({type(exc).__name__})")) from None
        if not data.get("ok"):
            raise TelegramError(self._clean(f"Telegram refused {method}: {data.get('description', 'unknown error')}"))
        return data.get("result") or {}

    @staticmethod
    def _multipart(boundary: str, fields: dict, files: dict) -> bytes:
        out = []
        for k, v in fields.items():
            out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        for k, (name, data) in files.items():
            ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
            safe = "".join(c for c in name if c.isalnum() or c in "._- ") or "file"
            out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{safe}"\r\n'
                       f"Content-Type: {ctype}\r\n\r\n".encode() + data + b"\r\n")
        out.append(f"--{boundary}--\r\n".encode())
        return b"".join(out)

    # ---- sending ---------------------------------------------------------------------------------
    def send_text(self, chat_id: int, text: str) -> None:
        for part in split_text(text):
            self.api("sendMessage", {"chat_id": chat_id, "text": part, "disable_web_page_preview": True})

    def send_file(self, chat_id: int, path: Path) -> None:
        data = path.read_bytes()
        if len(data) > 45 * 1024 * 1024:
            raise TelegramError("file too large for Telegram")
        field, method = ("photo", "sendPhoto") if path.suffix.lower() in IMAGE_EXT and len(data) < 9_000_000 \
            else ("document", "sendDocument")
        self.api(method, {"chat_id": chat_id}, {field: (path.name, data)})

    def typing(self, chat_id: int) -> None:
        try:
            self.api("sendChatAction", {"chat_id": chat_id, "action": "typing"})
        except TelegramError:
            pass

    def download(self, file_id: str) -> bytes:
        info = self.api("getFile", {"file_id": file_id})
        if int(info.get("file_size") or 0) > MAX_DOWNLOAD:
            raise TelegramError("That file is larger than 15 MB.")
        try:
            data = self.http("GET", f"{API}/file/bot{self.token}/{info['file_path']}", None, {})
        except (urllib.error.URLError, OSError) as exc:
            raise TelegramError(self._clean(f"Could not download the file ({type(exc).__name__})")) from None
        if len(data) > MAX_DOWNLOAD:
            raise TelegramError("That file is larger than 15 MB.")
        return data

    def set_webhook(self, base_url: str) -> None:
        self.api("setWebhook", {"url": f"{base_url.rstrip('/')}/telegram/{self.path_secret}",
                                "secret_token": self.header_secret, "allowed_updates": ["message"],
                                "drop_pending_updates": False})

    # ---- reminders ---------------------------------------------------------------------------------
    def notify(self, text: str) -> None:
        if self.chat_id is not None:
            self.send_text(self.chat_id, "⏰ Reminder: " + text)

    # ---- incoming ------------------------------------------------------------------------------------
    def verify(self, header: str | None) -> bool:
        return bool(header) and hmac.compare_digest(header, self.header_secret)

    def fresh(self, update_id) -> bool:
        """Telegram retries a delivery that took too long; never answer the same update twice."""
        if not isinstance(update_id, int):
            return False
        with self._lock:
            if update_id <= self.last_update:
                return False
            self.last_update = update_id
            return True

    def handle_update(self, update: dict, web) -> None:
        """Answer one message. `web` is the WebApp (its chat(), workspace and rules apply)."""
        msg = update.get("message") if isinstance(update, dict) else None
        if not isinstance(msg, dict):
            return
        chat = msg.get("chat") or {}
        chat_id = chat.get("id")
        if chat.get("type") != "private" or not isinstance(chat_id, int):
            return
        if self.chat_id is None:
            self.send_text(chat_id, f"Hello. To connect this chat to THE MACHINE, set TELEGRAM_CHAT_ID={chat_id} "
                                    "where you set the other secrets (Render, Environment) and redeploy. "
                                    "Until then I will not answer anyone.")
            return
        if chat_id != self.chat_id:
            return                                          # a stranger found the bot: say nothing at all
        try:
            self._answer(msg, chat_id, web)
        except TelegramError as exc:
            print(f"Telegram: {exc}")
        except Exception as exc:                            # never let one bad message kill the thread
            print(f"Telegram handler error: {type(exc).__name__}")
            try:
                self.send_text(chat_id, "Something went wrong on my side. Try again in a moment.")
            except TelegramError:
                pass

    def _answer(self, msg: dict, chat_id: int, web) -> None:
        from .web import UPLOAD_TYPES, safe_filename
        text = (msg.get("text") or msg.get("caption") or "").strip()
        attach = None
        if msg.get("photo"):
            best = max(msg["photo"], key=lambda p: p.get("file_size", 0) or p.get("width", 0))
            attach = ("telegram-photo.jpg", best.get("file_id"))
        elif isinstance(msg.get("document"), dict):
            doc = msg["document"]
            attach = (safe_filename(doc.get("file_name") or "telegram-file"), doc.get("file_id"))
        self.typing(chat_id)
        if attach:
            name, file_id = attach
            if os.path.splitext(name)[1] not in UPLOAD_TYPES:
                self.send_text(chat_id, "That file type is not supported.")
                return
            saved = web.save_upload(name, self.download(file_id))
            is_image = os.path.splitext(saved)[1] in IMAGE_EXT
            ask = text or ("What is this? If it is a betting slip, read it with read_bet_slip and ask me to "
                           "confirm before logging it." if is_image else "Summarise it.")
            text = f"{'Look at' if is_image else 'Read'} {saved}. {ask}"
        if not text:
            return
        if text.startswith("/"):
            cmd, _, rest = text.partition(" ")
            cmd = cmd.partition("@")[0].lower()
            text = (cmd + " " + rest).strip()
            if cmd == "/start":
                text = "/help"
        result = web.chat(text, None)
        body = result["reply"] or result["text"] or "(no reply)"
        notes = [l for l in result["text"].splitlines() if l.strip().startswith("[") and l.strip().endswith("]")]
        if result["reply"] and notes:
            body += "\n\n" + "\n".join(notes)
        links = [f"{a['label']}: {a['url']}" for a in result.get("actions", []) if a.get("url", "").startswith("https://")]
        if links:
            body += "\n\n" + "\n".join(links)
        self.send_text(chat_id, body)
        for f in result["files"][:5]:
            self.send_file(chat_id, web.workspace / f["name"])
