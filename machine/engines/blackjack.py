"""Blackjack engine: basic strategy, Hi-Lo counting and a Monte Carlo simulator.

Rules assumed (a typical decent shoe game): 4-8 decks, dealer stands on soft 17,
double on any two cards, double after split, up to 4 hands from splits, split aces
get one card each and cannot be re-split, blackjack pays 3:2, dealer peeks, no surrender.
"""
from __future__ import annotations

import math
import random

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
MAX_HANDS = 4
DAS = True


def normalize(card) -> str:
    c = str(card).strip().upper()
    if c in ("10", "J", "Q", "K", "T"):
        return "10"
    if c in ("A", "ACE"):
        return "A"
    if c in ("2", "3", "4", "5", "6", "7", "8", "9"):
        return c
    raise ValueError(f"unknown card: {card!r}")


def hand_value(cards) -> tuple[int, bool]:
    """Return (best total, is_soft). Soft means an ace is still counted as 11."""
    total, aces = 0, 0
    for c in cards:
        r = normalize(c)
        if r == "A":
            aces += 1
            total += 11
        else:
            total += int(r)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0


def hilo(card) -> int:
    r = normalize(card)
    if r in ("2", "3", "4", "5", "6"):
        return 1
    if r in ("7", "8", "9"):
        return 0
    return -1


def _up(dealer) -> int:
    r = normalize(dealer)
    return 11 if r == "A" else int(r)


def basic_strategy(player, dealer, can_double: bool = True, can_split: bool = True) -> str:
    """Return HIT, STAND, DOUBLE or SPLIT for the player's cards vs the dealer upcard."""
    cards = [normalize(c) for c in player]
    up = _up(dealer)
    total, soft = hand_value(cards)
    if total >= 21:
        return "STAND"

    # pairs
    if len(cards) == 2 and cards[0] == cards[1] and can_split:
        r = cards[0]
        if r in ("A", "8"):
            return "SPLIT"
        if r == "10":
            return "STAND"
        if r in ("2", "3", "7") and 2 <= up <= 7:
            return "SPLIT"
        if r == "4" and up in (5, 6):
            return "SPLIT"
        if r == "6" and 2 <= up <= 6:
            return "SPLIT"
        if r == "9" and up in (2, 3, 4, 5, 6, 8, 9):
            return "SPLIT"
        # otherwise play it as a normal total (5s are hard 10)

    # soft totals
    if soft:
        if total >= 19:
            return "STAND"
        if total == 18:
            if 3 <= up <= 6:
                return "DOUBLE" if can_double else "STAND"
            return "STAND" if up in (2, 7, 8) else "HIT"
        if total == 17:
            return "DOUBLE" if can_double and 3 <= up <= 6 else "HIT"
        if total in (15, 16):
            return "DOUBLE" if can_double and 4 <= up <= 6 else "HIT"
        if total in (13, 14):
            return "DOUBLE" if can_double and 5 <= up <= 6 else "HIT"
        return "HIT"

    # hard totals
    if total >= 17:
        return "STAND"
    if 13 <= total <= 16:
        return "STAND" if up <= 6 else "HIT"
    if total == 12:
        return "STAND" if 4 <= up <= 6 else "HIT"
    if total == 11:
        return "DOUBLE" if can_double and up != 11 else "HIT"
    if total == 10:
        return "DOUBLE" if can_double and up <= 9 else "HIT"
    if total == 9:
        return "DOUBLE" if can_double and 3 <= up <= 6 else "HIT"
    return "HIT"


# ---- counting -------------------------------------------------------------
def bet_units(true_count: float, max_units: int = 8) -> int:
    """Simple ramp: 1 unit at TC<=2, then one more unit per true count."""
    return max(1, min(max_units, int(math.floor(true_count)) - 1))


def count_advice(cards_seen, decks: int = 6, cards_remaining: int | None = None,
                 max_units: int = 8) -> dict:
    running = sum(hilo(c) for c in cards_seen)
    remaining = cards_remaining if cards_remaining is not None else decks * 52 - len(cards_seen)
    decks_left = max(remaining / 52.0, 0.5)
    tc = running / decks_left
    return {
        "running_count": running,
        "decks_remaining": round(decks_left, 2),
        "true_count": round(tc, 2),
        "estimated_player_edge_pct": round(-0.5 + 0.5 * tc, 2),
        "suggested_bet_units": bet_units(tc, max_units),
        "note": "Edge is a rule of thumb (about 0.5% per true count over a ~-0.5% base). "
                "Counting is legal but casinos can refuse play.",
    }


# ---- simulator ------------------------------------------------------------
class Shoe:
    def __init__(self, decks: int, rng: random.Random, penetration: float = 0.75):
        self.decks, self.rng, self.penetration = decks, rng, penetration
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = [r for r in RANKS for _ in range(4 * self.decks)]
        self.rng.shuffle(self.cards)
        self.running = 0

    def draw(self) -> str:
        c = self.cards.pop()
        self.running += hilo(c)
        return c

    def needs_shuffle(self) -> bool:
        return len(self.cards) < (1 - self.penetration) * 52 * self.decks

    def true_count(self) -> float:
        return self.running / max(len(self.cards) / 52.0, 0.5)


def play_round(shoe: Shoe, bet: float = 1.0) -> float:
    """Play one round with basic strategy and return the net units won or lost."""
    player = [shoe.draw(), shoe.draw()]
    dealer = [shoe.draw(), shoe.draw()]
    up = dealer[0]
    p_bj = hand_value(player)[0] == 21
    if hand_value(dealer)[0] == 21:
        return 0.0 if p_bj else -bet
    if p_bj:
        return 1.5 * bet

    hands = [{"cards": player, "bet": bet, "split": False, "aces": False}]
    i = 0
    while i < len(hands):
        h = hands[i]
        while True:
            if h["aces"]:
                break
            total, _ = hand_value(h["cards"])
            if total >= 21:
                break
            two = len(h["cards"]) == 2
            can_double = two and (not h["split"] or DAS)
            can_split = (two and normalize(h["cards"][0]) == normalize(h["cards"][1])
                         and len(hands) < MAX_HANDS)
            action = basic_strategy(h["cards"], up, can_double, can_split)
            if action == "SPLIT":
                moved = h["cards"].pop()
                is_ace = normalize(moved) == "A"
                hands.append({"cards": [moved, shoe.draw()], "bet": h["bet"],
                              "split": True, "aces": is_ace})
                h["cards"].append(shoe.draw())
                h["split"], h["aces"] = True, is_ace
                continue
            if action == "HIT":
                h["cards"].append(shoe.draw())
                continue
            if action == "DOUBLE":
                h["bet"] *= 2
                h["cards"].append(shoe.draw())
            break
        i += 1

    if any(hand_value(h["cards"])[0] <= 21 for h in hands):
        while hand_value(dealer)[0] < 17:   # dealer stands on all 17s
            dealer.append(shoe.draw())
    dt = hand_value(dealer)[0]

    net = 0.0
    for h in hands:
        pt = hand_value(h["cards"])[0]
        if pt > 21:
            net -= h["bet"]
        elif dt > 21 or pt > dt:
            net += h["bet"]
        elif pt < dt:
            net -= h["bet"]
    return net


def simulate(hands: int = 100000, decks: int = 6, counting: bool = False,
             max_units: int = 8, penetration: float = 0.75, seed: int | None = None) -> dict:
    rng = random.Random(seed)
    shoe = Shoe(decks, rng, penetration)
    net = sq = initial_bets = 0.0
    for _ in range(hands):
        if shoe.needs_shuffle():
            shoe.shuffle()
        units = bet_units(shoe.true_count(), max_units) if counting else 1
        r = play_round(shoe, float(units))
        net += r
        sq += r * r
        initial_bets += units
    mean = net / hands
    var = max(sq / hands - mean * mean, 0.0)
    return {
        "hands": hands,
        "decks": decks,
        "strategy": "basic strategy + Hi-Lo bet ramp" if counting else "basic strategy, flat bet",
        "net_units": round(net, 2),
        "ev_per_hand_units": round(mean, 5),
        "std_error_per_hand": round(math.sqrt(var / hands), 5),
        "ev_per_unit_bet_pct": round(100 * net / initial_bets, 3),
        "avg_bet_units": round(initial_bets / hands, 3),
        "note": "Results are noisy: a 100k-hand run still has roughly +/-0.4% error on flat betting.",
    }
