"""Sports value-betting engine: Poisson goal model, Elo, margin removal, edge and Kelly."""
from __future__ import annotations

import math


def _check_odds(odds: float) -> float:
    if odds <= 1.0:
        raise ValueError("decimal odds must be greater than 1.0")
    return float(odds)


def implied_probs(odds: list[float]) -> dict:
    """Convert decimal odds on a full market into fair probabilities (margin removed)."""
    raw = [1.0 / _check_odds(o) for o in odds]
    overround = sum(raw)
    return {
        "raw": [round(r, 4) for r in raw],
        "fair": [r / overround for r in raw],
        "bookmaker_margin_pct": round((overround - 1) * 100, 2),
    }


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def score_matrix(home_xg: float, away_xg: float, max_goals: int = 10) -> list[list[float]]:
    if home_xg <= 0 or away_xg <= 0:
        raise ValueError("expected goals must be positive")
    ph = [poisson_pmf(k, home_xg) for k in range(max_goals + 1)]
    pa = [poisson_pmf(k, away_xg) for k in range(max_goals + 1)]
    m = [[a * b for b in pa] for a in ph]
    total = sum(map(sum, m))
    return [[v / total for v in row] for row in m]


def match_probs(home_xg: float, away_xg: float, max_goals: int = 10) -> dict:
    m = score_matrix(home_xg, away_xg, max_goals)
    home = draw = away = over25 = btts = 0.0
    scores = []
    for i, row in enumerate(m):
        for j, p in enumerate(row):
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
            if i + j >= 3:
                over25 += p
            if i >= 1 and j >= 1:
                btts += p
            scores.append((p, f"{i}-{j}"))
    scores.sort(reverse=True)
    return {
        "home": home, "draw": draw, "away": away,
        "over_2_5": over25, "under_2_5": 1 - over25, "btts_yes": btts,
        "top_scores": [{"score": s, "prob": round(p, 4)} for p, s in scores[:5]],
    }


def expected_goals(home_attack: float, home_defence: float, away_attack: float,
                   away_defence: float, league_home_avg: float = 1.5,
                   league_away_avg: float = 1.2) -> dict:
    """Strengths are relative to league average (1.0 = average). Defence > 1.0 means leaky."""
    return {
        "home_xg": round(league_home_avg * home_attack * away_defence, 3),
        "away_xg": round(league_away_avg * away_attack * home_defence, 3),
    }


def elo_expected(rating_a: float, rating_b: float, home_adv: float = 0.0) -> float:
    return 1.0 / (1.0 + 10 ** (-(rating_a + home_adv - rating_b) / 400.0))


def elo_update(rating_a: float, rating_b: float, score_a: float, k: float = 20.0,
               home_adv: float = 0.0) -> tuple[float, float]:
    """score_a: 1 win, 0.5 draw, 0 loss for side A."""
    e = elo_expected(rating_a, rating_b, home_adv)
    return rating_a + k * (score_a - e), rating_b + k * ((1 - score_a) - (1 - e))


def edge(prob: float, odds: float) -> float:
    """Expected profit per unit staked: prob * odds - 1."""
    return prob * _check_odds(odds) - 1.0


def kelly_fraction(prob: float, odds: float, fraction: float = 0.25, cap: float = 0.05) -> float:
    """Fraction of bankroll to stake. Defaults to quarter Kelly capped at 5%."""
    if not 0 < prob < 1:
        raise ValueError("prob must be between 0 and 1")
    b = _check_odds(odds) - 1.0
    full = (b * prob - (1 - prob)) / b
    return min(max(full, 0.0) * fraction, cap)


def accumulator(legs: list[dict], kelly_mult: float = 0.25, cap: float = 0.05) -> dict:
    """Combine single bets into an accumulator (parlay).

    Each leg is {"prob": your win probability, "odds": decimal odds, "name": optional label}.
    Legs are treated as independent. The win probability is the product of the leg probabilities and
    the odds multiply too, so errors in each estimate and the bookmaker's margin compound with every leg.
    """
    if not legs:
        raise ValueError("need at least one leg")
    combined_odds, win_prob, rows = 1.0, 1.0, []
    for i, leg in enumerate(legs, 1):
        p, o = float(leg["prob"]), _check_odds(leg["odds"])
        if not 0 < p < 1:
            raise ValueError("each leg's prob must be between 0 and 1")
        combined_odds *= o
        win_prob *= p
        rows.append({"leg": leg.get("name") or f"leg {i}", "prob": round(p, 4), "odds": o,
                     "leg_edge_pct": round(edge(p, o) * 100, 2)})
    e = edge(win_prob, combined_odds)
    return {
        "legs": rows,
        "combined_odds": round(combined_odds, 2),
        "win_probability_pct": round(win_prob * 100, 2),
        "implied_probability_pct": round(100 / combined_odds, 2),
        "chance_of_losing_pct": round(100 - win_prob * 100, 2),
        "edge_pct": round(e * 100, 2),
        "kelly_stake_pct": round(kelly_fraction(win_prob, combined_odds, kelly_mult, cap) * 100, 2),
        "reality_check": "Per-leg probabilities are estimates and their errors multiply across legs, so an "
                         "accumulator is far less certain than a single bet. Most long accumulators lose.",
    }


def analyze_match(home_xg: float, away_xg: float, odds_home: float | None = None,
                  odds_draw: float | None = None, odds_away: float | None = None,
                  bankroll: float | None = None, kelly_mult: float = 0.25,
                  min_edge: float = 0.03) -> dict:
    probs = match_probs(home_xg, away_xg)
    names = ["home", "draw", "away"]
    out = {
        "model_probs": {n: round(probs[n], 4) for n in names},
        "fair_odds": {n: round(1 / probs[n], 2) for n in names},
        "goals_markets": {
            "over_2_5": round(probs["over_2_5"], 4),
            "under_2_5": round(probs["under_2_5"], 4),
            "btts_yes": round(probs["btts_yes"], 4),
        },
        "top_scores": probs["top_scores"],
    }
    odds = [odds_home, odds_draw, odds_away]
    if all(o is not None for o in odds):
        market = implied_probs(odds)
        rows = []
        for n, o, fair in zip(names, odds, market["fair"]):
            p = probs[n]
            e = edge(p, o)
            frac = kelly_fraction(p, o, kelly_mult)
            row = {"outcome": n, "odds": o, "model_prob": round(p, 4),
                   "market_fair_prob": round(fair, 4), "edge_pct": round(e * 100, 2),
                   "kelly_stake_pct": round(frac * 100, 2)}
            if bankroll:
                row["stake"] = round(frac * bankroll, 2)
            rows.append(row)
        out["market"] = {"bookmaker_margin_pct": market["bookmaker_margin_pct"], "rows": rows}
        out["value_bets"] = [r for r in rows if r["edge_pct"] >= min_edge * 100]
        out["verdict"] = ("Model sees value on: " + ", ".join(r["outcome"] for r in out["value_bets"])
                          if out["value_bets"] else "No outcome clears the edge threshold. Pass.")
    out["reality_check"] = ("The model is only as good as the xG inputs. Poisson ignores injuries, "
                            "motivation and score effects. If you beat the bookmaker's own fair "
                            "price by a few percent, that is already a good result.")
    return out
