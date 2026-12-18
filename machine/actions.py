"""Things that reach outside the app: reminder times, opening apps and sites, screenshots.

Opening things is deliberately narrow: web addresses (http/https only), the workspace folder, a short
list of built-in Windows apps, and any apps you list yourself in MACHINE_APPS. Nothing else, and the
user is asked to confirm each time. The AI cannot run commands.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path

BUILTIN_APPS = {
    "notepad": "notepad.exe", "calculator": "calc.exe", "paint": "mspaint.exe",
    "file explorer": "explorer.exe", "explorer": "explorer.exe", "task manager": "taskmgr.exe",
    "settings": "ms-settings:",
}


def parse_apps(spec: str) -> dict:
    """'spotify=C:\\\\x\\\\Spotify.exe;chrome=C:\\\\y\\\\chrome.exe' -> {'spotify': '...', 'chrome': '...'}"""
    apps = {}
    for part in (spec or "").split(";"):
        name, _, path = part.partition("=")
        if name.strip() and path.strip():
            apps[name.strip().lower()] = path.strip().strip('"')
    return apps


# ---------------------------------------------------------------------------- reminder times
def parse_when(minutes=None, at: str | None = None, now: float | None = None) -> float:
    """Due time as a timestamp: in N minutes, or at 'YYYY-MM-DD HH:MM' / 'HH:MM' local time."""
    now = time.time() if now is None else now
    if minutes not in (None, ""):
        m = float(minutes)
        if m <= 0 or m > 60 * 24 * 366:
            raise ValueError("minutes must be between 1 and a year")
        return now + m * 60
    if not at:
        raise ValueError("say when: minutes from now, or a time like 17:30 or 2026-12-25 09:00")
    text = at.strip().replace("T", " ")
    base = datetime.fromtimestamp(now)
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            due = datetime.strptime(text, fmt)
            break
        except ValueError:
            due = None
    if due is None:
        m = re.fullmatch(r"(\d{1,2}):(\d{2})\s*(am|pm)?", text.lower())
        if not m:
            raise ValueError("could not read that time; use 17:30 or 2026-12-25 09:00")
        hour, minute, ap = int(m.group(1)), int(m.group(2)), m.group(3)
        if ap == "pm" and hour < 12:
            hour += 12
        if ap == "am" and hour == 12:
            hour = 0
        if hour > 23 or minute > 59:
            raise ValueError("that is not a valid time")
        due = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if due.timestamp() <= now:
            due += timedelta(days=1)         # a bare time that has passed means tomorrow
    if due.timestamp() <= now:
        raise ValueError("that time is in the past")
    return due.timestamp()


def when_text(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%a %d %b %H:%M")


# ---------------------------------------------------------------------------- opening things
def resolve_target(target: str, workspace: Path, extra_apps: dict | None = None) -> tuple[str, str, str]:
    """-> (kind, description for the confirmation, what to open). Raises ValueError for anything else."""
    t = (target or "").strip()
    if not t:
        raise ValueError("nothing to open")
    low = t.lower()
    if re.match(r"^https?://", low):
        if " " in t or len(t) > 500:
            raise ValueError("that does not look like a web address")
        return "url", f"the website {t}", t
    if re.match(r"^[a-z][a-z0-9+.-]*:", low) and not re.match(r"^[a-z]:[\\/]", low):
        raise ValueError("only http and https web addresses can be opened")
    if low in ("workspace", "workspace folder", "my workspace"):
        return "folder", "the workspace folder", str(workspace)
    apps = {**BUILTIN_APPS, **(extra_apps or {})}
    if low in apps:
        return "app", f"the app {low}", apps[low]
    raise ValueError("I can only open web addresses, the workspace folder, or these apps: "
                     + ", ".join(sorted(apps)))


def default_opener(kind: str, payload: str) -> None:
    if kind == "url":
        webbrowser.open(payload)
    elif os.name == "nt":
        if kind == "folder" or payload.endswith(":"):
            os.startfile(payload)                           # noqa: S606
        else:
            subprocess.Popen([payload])                     # no shell: nothing is interpreted
    else:
        subprocess.Popen(["xdg-open" if sys.platform != "darwin" else "open", payload])


# ---------------------------------------------------------------------------- the screen
def grab_screen():
    """Screenshot of the whole screen as a PIL image."""
    from PIL import ImageGrab
    return ImageGrab.grab(all_screens=True) if os.name == "nt" else ImageGrab.grab()
