"""Bet tracker maths: did the betting actually make money, and was the edge real?"""
from __future__ import annotations

import re


def streaks(results: list[str]) -> tuple[int, int]:
    """Longest winning and losing runs in settled order."""
    best_w = best_l = cur_w = cur_l = 0
    for r in results:
        if r == "won":
            cur_w, cur_l = cur_w + 1, 0
        elif r == "lost":
            cur_l, cur_w = cur_l + 1, 0
        best_w, best_l = max(best_w, cur_w), max(best_l, cur_l)
    return best_w, best_l


def report(bets: list[dict]) -> dict:
    """Summary of a list of bets (any order). Void bets are returned but not counted."""
    settled = sorted((b for b in bets if b["status"] in ("won", "lost")), key=lambda b: b["id"])
    open_bets = [b for b in bets if b["status"] == "open"]
    staked = sum(b["stake"] for b in settled)
    profit = sum(b["profit"] or 0.0 for b in settled)
    wins = sum(1 for b in settled if b["status"] == "won")
    out = {
        "settled": len(settled), "open": len(open_bets), "wins": wins, "losses": len(settled) - wins,
        "void": sum(1 for b in bets if b["status"] == "void"),
        "staked": round(staked, 2), "profit": round(profit, 2),
        "roi_pct": round(100 * profit / staked, 1) if staked else None,
        "hit_rate_pct": round(100 * wins / len(settled), 1) if settled else None,
        "average_odds": round(sum(b["odds"] for b in settled) / len(settled), 2) if settled else None,
        "open_stake": round(sum(b["stake"] for b in open_bets), 2),
    }
    out["longest_win_streak"], out["longest_losing_streak"] = streaks([b["status"] for b in settled])
    # luck check: what the AI's own probability estimates predicted vs what happened
    est = [b for b in settled if b.get("prob")]
    if est:
        expected_profit = sum(b["stake"] * (b["prob"] * b["odds"] - 1) for b in est)
        out["with_probability_estimates"] = len(est)
        out["expected_profit_from_estimates"] = round(expected_profit, 2)
        out["actual_profit_same_bets"] = round(sum(b["profit"] or 0.0 for b in est), 2)
        out["expected_wins"] = round(sum(b["prob"] for b in est), 1)
        out["actual_wins"] = sum(1 for b in est if b["status"] == "won")
    by_market: dict[str, dict] = {}
    for b in settled:
        m = by_market.setdefault(b["market"] or "other", {"bets": 0, "staked": 0.0, "profit": 0.0})
        m["bets"] += 1
        m["staked"] += b["stake"]
        m["profit"] += b["profit"] or 0.0
    out["by_market"] = {k: {"bets": v["bets"], "profit": round(v["profit"], 2),
                            "roi_pct": round(100 * v["profit"] / v["staked"], 1)} for k, v in by_market.items()}
    n = len(settled)
    if n < 30:
        out["verdict"] = (f"Only {n} settled bets: far too few to say anything. Results this small are mostly luck. "
                          "You need hundreds of bets before a profit or loss means anything.")
    elif n < 200:
        out["verdict"] = (f"{n} settled bets is still a small sample; a streak either way can be luck. "
                          "Compare actual and expected results, and keep logging.")
    else:
        out["verdict"] = (f"{n} settled bets is a reasonable sample. If ROI is negative, the approach loses money "
                          "after the bookmaker's margin; do not raise stakes to win it back.")
    return out


def parse_odds(text) -> float | None:
    """Decimal odds from what a slip shows: 2.50, 5/2, +150, -110, evens. None when it is not odds."""
    if isinstance(text, (int, float)):
        return float(text) if text > 1.0 else None
    t = str(text or "").strip().lower().replace(",", ".")
    if not t:
        return None
    if t in ("evens", "even", "evs", "ev"):
        return 2.0
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", t)
    if m and float(m.group(2)) > 0:
        return round(1 + float(m.group(1)) / float(m.group(2)), 3)
    m = re.fullmatch(r"([+-])(\d{3,4})", t)
    if m:
        n = float(m.group(2))
        return round(1 + n / 100, 3) if m.group(1) == "+" else round(1 + 100 / n, 3)
    m = re.fullmatch(r"\d+(?:\.\d+)?", t)
    if m and float(t) > 1.0:
        return float(t)
    return None
