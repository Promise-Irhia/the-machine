"""Betting limits you set for yourself: a cap per bet, per day and per week.

Lowering a limit takes effect at once. RAISING or removing one only takes effect after a 24-hour
cooling-off period, so a bad evening cannot talk you out of your own rule. Only you can change them
(the /limits command); the AI can read them but never set them.
"""
from __future__ import annotations

import time

KINDS = {"bet": "per bet", "daily": "per day", "weekly": "per week"}
LABEL = {"bet": "per-bet", "daily": "daily", "weekly": "weekly"}
COOLING_OFF = 24 * 3600
WARN_AT = 0.8


def _start_of_day(now: float) -> float:
    t = time.localtime(now)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


def _start_of_week(now: float) -> float:
    day = _start_of_day(now)
    return _start_of_day(day - time.localtime(day).tm_wday * 86400 + 43200)


class Limits:
    def __init__(self, memory, clock=time.time):
        self.memory, self.clock = memory, clock

    # ---- reading ---------------------------------------------------------------------------
    def _apply_pending(self, kind: str) -> None:
        pend = self.memory.kv_get(f"limit:{kind}:pending")
        if not pend:
            return
        value, _, when = pend.partition("|")
        if float(when) <= self.clock():
            self.memory.kv_set(f"limit:{kind}", "" if value == "off" else value)
            self.memory.kv_set(f"limit:{kind}:pending", "")

    def get(self, kind: str) -> float | None:
        self._apply_pending(kind)
        raw = self.memory.kv_get(f"limit:{kind}")
        return float(raw) if raw else None

    def pending(self, kind: str) -> tuple[str, float] | None:
        self._apply_pending(kind)
        pend = self.memory.kv_get(f"limit:{kind}:pending")
        if not pend:
            return None
        value, _, when = pend.partition("|")
        return value, float(when)

    # ---- changing (only from the user's own command) -------------------------------------------
    def set(self, kind: str, value) -> str:
        if kind not in KINDS:
            raise ValueError("limit kinds are: bet, daily, weekly")
        self._apply_pending(kind)
        current = self.get(kind)
        if isinstance(value, str) and value.strip().lower() in ("off", "none", "remove", "clear"):
            new = None
        else:
            try:
                new = float(value)
            except (TypeError, ValueError):
                raise ValueError("a limit is a number, for example /limits daily 20, or 'off'")
            if new <= 0:
                raise ValueError("a limit must be above 0 (use 'off' to remove it)")
        loosening = (new is None and current is not None) or (new is not None and current is not None and new > current)
        if not loosening:
            self.memory.kv_set(f"limit:{kind}:pending", "")
            self.memory.kv_set(f"limit:{kind}", "" if new is None else repr(new))
            if new is None:
                return f"No {LABEL[kind]} limit."
            return f"{LABEL[kind].capitalize()} limit set to {new:g}. It applies now."
        when = self.clock() + COOLING_OFF
        self.memory.kv_set(f"limit:{kind}:pending", f"{'off' if new is None else repr(new)}|{when}")
        target = "no limit" if new is None else f"{new:g}"
        return (f"Raising or removing a limit waits 24 hours, so it is not decided in the heat of the moment. "
                f"The {LABEL[kind]} limit stays at {current:g} until then, and then becomes {target}.")

    # ---- checking -----------------------------------------------------------------------------
    def staked_since(self, since: float) -> float:
        row = self.memory.db.execute(
            "SELECT COALESCE(SUM(stake), 0) s FROM bets WHERE placed >= ? AND status != 'void'", (since,)).fetchone()
        return float(row["s"])

    def used(self) -> dict:
        now = self.clock()
        return {"daily": self.staked_since(_start_of_day(now)), "weekly": self.staked_since(_start_of_week(now))}

    def check(self, stake: float) -> tuple[bool, list[str]]:
        """(allowed, messages). Not allowed when the stake would break a limit; warnings when close."""
        msgs, ok = [], True
        used = self.used()
        per_bet = self.get("bet")
        if per_bet is not None and stake > per_bet:
            ok = False
            msgs.append(f"This stake of {stake:g} is above your per-bet limit of {per_bet:g}.")
        for kind in ("daily", "weekly"):
            limit = self.get(kind)
            if limit is None:
                continue
            after = used[kind] + stake
            if after > limit + 1e-9:
                ok = False
                left = max(0.0, limit - used[kind])
                msgs.append(f"This would take your {kind} total to {after:g}, over your limit of {limit:g} "
                            f"({left:g} left).")
            elif after >= WARN_AT * limit:
                msgs.append(f"Careful: after this you will have staked {after:g} of your {limit:g} {kind} limit.")
        return ok, msgs

    def chasing_warning(self, stake: float) -> str | None:
        """A raised stake straight after losses is the classic way a bad run gets worse."""
        rows = self.memory.db.execute(
            "SELECT stake, status FROM bets WHERE status IN ('won','lost') ORDER BY id DESC LIMIT 10").fetchall()
        if len(rows) < 3 or any(r["status"] != "lost" for r in rows[:2]):
            return None
        usual = sorted(r["stake"] for r in rows)[len(rows) // 2]
        if stake > usual * 1.5:
            return ("Your last bets lost and this stake is bigger than your usual. Raising stakes to win losses "
                    "back is how a bad run turns into a bad week. Consider the usual stake, or stopping for today.")
        return None

    def summary(self) -> str:
        used = self.used()
        lines = []
        for kind in ("bet", "daily", "weekly"):
            v = self.get(kind)
            text = "no limit" if v is None else f"{v:g}"
            if kind in used and v is not None:
                text += f" (used {used[kind]:g}, {max(0.0, v - used[kind]):g} left)"
            elif kind in used:
                text += f" (staked {used[kind]:g} so far)"
            pend = self.pending(kind)
            if pend:
                hours = max(0, int((pend[1] - self.clock()) // 3600) + 1)
                text += f"; changes to {'no limit' if pend[0] == 'off' else pend[0]} in about {hours} h"
            lines.append(f"  {KINDS[kind]:<9}: {text}")
        return "\n".join(lines)
