"""Persistent monthly API call counter.

A PokeInvest key has a monthly call limit (1,000 on the free tier; this
project's key allows 10,000, of which the pipeline uses 7,000). This module
records every call we send in data/api_usage.json, so the count survives
between runs, and refuses calls once our own (lower) budget is used up.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    """Raised before a call that would go past this month's budget."""


class BudgetTracker:
    """Counts API calls per calendar month in a JSON file.

    File layout (one entry per month, so old months stay as a record):
        {"2026-11": {"calls": 42, "by_endpoint": {"prices": 20, "sales": 22}}}
    """

    def __init__(self, path: Path, monthly_budget: int,
                 today: Callable[[], date] = date.today) -> None:
        self.path = Path(path)
        self.monthly_budget = monthly_budget
        # `today` is injectable so tests can pretend it is a different month.
        self._today = today

    # -- file helpers --------------------------------------------------
    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file and rename: if the program dies halfway
        # through, the old counter is still intact (never a half-written file).
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        tmp.replace(self.path)

    def month_key(self) -> str:
        """Current calendar month as 'YYYY-MM'. The quota resets on the 1st."""
        return self._today().strftime("%Y-%m")

    # -- public API ----------------------------------------------------
    def used(self) -> int:
        """Calls already spent this month."""
        return int(self._load().get(self.month_key(), {}).get("calls", 0))

    def remaining(self) -> int:
        """Calls left under our budget this month (never negative)."""
        return max(0, self.monthly_budget - self.used())

    def check(self, n: int = 1) -> None:
        """Raise BudgetExceeded if `n` more calls would go past the budget."""
        if self.used() + n > self.monthly_budget:
            raise BudgetExceeded(
                f"Monthly API budget reached: {self.used()}/{self.monthly_budget} "
                f"calls used in {self.month_key()}. Wait for next month or raise "
                f"api.monthly_budget in config/settings.yaml."
            )

    def record(self, endpoint: str) -> None:
        """Add one call to this month's count (total and per endpoint)."""
        data = self._load()
        month = data.setdefault(self.month_key(), {"calls": 0, "by_endpoint": {}})
        month["calls"] += 1
        month["by_endpoint"][endpoint] = month["by_endpoint"].get(endpoint, 0) + 1
        self._save(data)

    def summary(self) -> str:
        """One line for the end of every run."""
        return (f"API budget {self.month_key()}: {self.used()} used, "
                f"{self.remaining()} remaining of {self.monthly_budget}.")
