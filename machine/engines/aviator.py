"""Crash-game (Aviator-style) simulator and honesty checker.

A fair crash game draws each multiplier independently with
P(crash >= x) = RTP / x for x >= 1. That means EVERY cash-out target has the
same expected return (RTP - 1 per unit staked); strategies only change variance
and how fast you lose. This module demonstrates that rather than pretending to predict rounds.
"""
from __future__ import annotations

import math
import random


def crash_point(rng: random.Random, rtp: float = 0.97) -> float:
    u = 1.0 - rng.random()          # (0, 1]
    return max(1.0, math.floor(100 * rtp / u) / 100)


def simulate(target: float = 2.0, rounds: int = 10000, bet: float = 1.0,
             bankroll: float = 100.0, rtp: float = 0.97, seed: int | None = None) -> dict:
    """Flat betting at a fixed cash-out target until rounds are done or the bankroll is gone."""
    if target < 1.01:
        raise ValueError("target must be at least 1.01")
    rng = random.Random(seed)
    cash, low, high, wins, played = bankroll, bankroll, bankroll, 0, 0
    for _ in range(rounds):
        if cash < bet:
            break
        played += 1
        cash -= bet
        if crash_point(rng, rtp) >= target:
            cash += bet * target
            wins += 1
        low, high = min(low, cash), max(high, cash)
    staked = played * bet
    return {
        "strategy": f"flat bet, cash out at {target}x",
        "rounds_played": played,
        "win_rate": round(wins / played, 4) if played else 0.0,
        "theoretical_win_rate": round(min(rtp / target, 1.0), 4),
        "final_bankroll": round(cash, 2),
        "net": round(cash - bankroll, 2),
        "roi_pct": round(100 * (cash - bankroll) / staked, 2) if staked else 0.0,
        "theoretical_roi_pct": round(100 * (rtp - 1), 2),
        "lowest_bankroll": round(low, 2),
        "highest_bankroll": round(high, 2),
        "ruined": cash < bet,
    }


def martingale(target: float = 2.0, base_bet: float = 1.0, bankroll: float = 100.0,
               rounds: int = 1000, table_max: float | None = None, rtp: float = 0.97,
               seed: int | None = None) -> dict:
    """Double the stake after every loss, reset after a win."""
    rng = random.Random(seed)
    cash, bet, played, wins, peak_bet = bankroll, base_bet, 0, 0, base_bet
    for _ in range(rounds):
        if table_max is not None and bet > table_max:
            bet = base_bet
        if bet > cash:
            break
        played += 1
        peak_bet = max(peak_bet, bet)
        cash -= bet
        if crash_point(rng, rtp) >= target:
            cash += bet * target
            wins += 1
            bet = base_bet
        else:
            bet *= 2
    return {"strategy": f"martingale at {target}x", "rounds_played": played, "wins": wins,
            "final_bankroll": round(cash, 2), "net": round(cash - bankroll, 2),
            "largest_bet": round(peak_bet, 2), "ruined": bet > cash}


def compare_sessions(target: float = 2.0, sessions: int = 500, rounds: int = 200,
                     bankroll: float = 100.0, bet: float = 1.0, rtp: float = 0.97,
                     use_martingale: bool = False, seed: int | None = None) -> dict:
    """Run many independent sessions to show the distribution of outcomes."""
    rng = random.Random(seed)
    finals = []
    for _ in range(sessions):
        s = rng.randrange(1 << 30)
        if use_martingale:
            r = martingale(target, bet, bankroll, rounds, rtp=rtp, seed=s)
        else:
            r = simulate(target, rounds, bet, bankroll, rtp, seed=s)
        finals.append(r["final_bankroll"])
    finals.sort()
    n = len(finals)
    return {
        "strategy": ("martingale" if use_martingale else "flat") + f" at {target}x",
        "sessions": n, "rounds_per_session": rounds, "start_bankroll": bankroll,
        "mean_final": round(sum(finals) / n, 2),
        "median_final": round(finals[n // 2], 2),
        "pct_sessions_ended_up": round(100 * sum(f > bankroll for f in finals) / n, 1),
        "pct_sessions_below_half": round(100 * sum(f < bankroll / 2 for f in finals) / n, 1),
        "worst": finals[0], "best": finals[-1],
    }


def independence_check(n: int = 100000, rtp: float = 0.97, seed: int | None = None) -> dict:
    """Show that the previous round tells you nothing about the next one."""
    rng = random.Random(seed)
    xs = [crash_point(rng, rtp) for _ in range(n)]
    logs = [math.log(x) for x in xs]
    a, b = logs[:-1], logs[1:]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    corr = cov / math.sqrt(va * vb)
    after_low = [xs[i + 1] >= 2 for i in range(n - 1) if xs[i] < 1.5]
    overall = sum(x >= 2 for x in xs) / n
    return {
        "rounds": n,
        "lag1_correlation": round(corr, 4),
        "p_next_ge_2x_overall": round(overall, 4),
        "p_next_ge_2x_after_a_crash_below_1_5x": round(sum(after_low) / len(after_low), 4),
        "conclusion": "Both probabilities match and the correlation is about zero: past rounds do not "
                      "predict the next one, so there is nothing to 'predict'.",
    }
