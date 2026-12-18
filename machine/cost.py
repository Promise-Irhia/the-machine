"""Spend meter: tokens, searches and images, priced where the price is known.

Prices are per million tokens in US dollars and come from OpenAI's model pages (December 2026). A model
that is not in the table is counted in tokens only, unless you set MACHINE_PRICE_IN / MACHINE_PRICE_OUT.
Prepaid credit and dashboards are the real source of truth; this is a close estimate (cached input is
billed cheaper than it is counted here, so the estimate runs slightly high).
"""
from __future__ import annotations

import time

PRICES = {                      # model: (input, output) dollars per million tokens
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.3-astra": (8.0, 40.0),
}
SEARCH_USD = 0.01               # $10 per 1,000 web search calls
IMAGE_TEXT_IN, IMAGE_IMAGE_IN, IMAGE_OUT = 5.0, 8.0, 30.0     # image models, per million tokens


class CostMeter:
    def __init__(self, memory, budget: float | None = None, price_in: float | None = None,
                 price_out: float | None = None):
        self.memory, self.budget = memory, budget
        self.price_in, self.price_out = price_in, price_out
        self.started = time.time()
        self._warned: set[int] = set()

    def price_for(self, provider: str, model: str):
        if provider == "local":
            return (0.0, 0.0)
        if model in PRICES:
            return PRICES[model]
        for name, price in PRICES.items():          # dated snapshots such as gpt-6.1-terra-2026-09-08
            if model.startswith(name + "-"):
                return price
        if self.price_in is not None and self.price_out is not None:
            return (self.price_in, self.price_out)
        return None

    def record(self, provider: str, model: str, input_tokens: int, output_tokens: int, searches: int = 0) -> float:
        price = self.price_for(provider, model)
        usd = searches * SEARCH_USD * (provider == "openai")
        if price is not None:
            usd += (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
        self.memory.log_usage(provider, model, input_tokens, output_tokens, searches, 0, usd, price is not None)
        return usd

    def record_image(self, provider: str, model: str, usage: dict | None) -> float | None:
        usd, priced = 0.0, False
        if usage:
            details = usage.get("input_tokens_details") or {}
            text_in = details.get("text_tokens", usage.get("input_tokens", 0) or 0)
            image_in = details.get("image_tokens", 0) or 0
            out = usage.get("output_tokens", 0) or 0
            usd = (text_in * IMAGE_TEXT_IN + image_in * IMAGE_IMAGE_IN + out * IMAGE_OUT) / 1_000_000
            priced = True
        self.memory.log_usage(provider, model, 0, 0, 0, 1, usd, priced)
        return usd if priced else None

    def session(self) -> dict:
        return self.memory.usage_totals(self.started)

    def total(self) -> dict:
        return self.memory.usage_totals(0.0)

    def month(self) -> dict:
        lt = time.localtime()
        first = time.mktime((lt.tm_year, lt.tm_mon, 1, 0, 0, 0, 0, 0, -1))
        return self.memory.usage_totals(first)

    def warning(self) -> str | None:
        """One message when spending crosses 80% and again at 100% of MACHINE_BUDGET_USD."""
        if not self.budget:
            return None
        spent = self.total()["usd"]
        for level in (100, 80):
            if spent >= self.budget * level / 100 and level not in self._warned:
                self._warned.update({level} | ({80} if level == 100 else set()))
                if level == 100:
                    return f"Budget reached: about ${spent:.2f} of ${self.budget:.2f} spent. Add credit, or /offline."
                return f"Heads up: about ${spent:.2f} of your ${self.budget:.2f} budget is used (80%)."
        return None

    @staticmethod
    def _line(label: str, t: dict) -> str:
        extra = []
        if t["searches"]:
            extra.append(f"{t['searches']} searches")
        if t["images"]:
            extra.append(f"{t['images']} images")
        note = f" ({', '.join(extra)})" if extra else ""
        unpriced = f"; {t['unpriced_tokens']:,} tokens have no known price" if t["unpriced_tokens"] else ""
        return (f"  {label:<12} ${t['usd']:.4f}  {t['calls']} calls, {t['input_tokens']:,} in / "
                f"{t['output_tokens']:,} out tokens{note}{unpriced}")

    def summary(self) -> str:
        lines = ["Estimated spend:", self._line("this session", self.session()),
                 self._line("this month", self.month()), self._line("all time", self.total())]
        if self.budget:
            left = self.budget - self.total()["usd"]
            lines.append(f"  budget ${self.budget:.2f}: about ${max(left, 0):.2f} left")
        else:
            lines.append("  Tip: set MACHINE_BUDGET_USD=4.63 in .env to get a warning before the money runs out.")
        lines.append("  Local (offline) answers are free. The OpenAI dashboard is the exact figure.")
        return "\n".join(lines)
