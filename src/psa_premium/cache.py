"""Disk cache for raw API responses.

Every successful response is saved as
    data/raw/{endpoint}/{key}_{YYYY-MM-DD}.json
where `key` is the card id (plus any query parameters) and the date is the
day it was fetched. Before spending an API call we look for the newest file
for that key, and reuse it if it is younger than the freshness window.

Why keep dated files instead of overwriting one file: the dated files are a
free audit trail. Weekly runs leave one file per week, and the database can
always be rebuilt from them without spending a single API call.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

# Filenames end in _YYYY-MM-DD.json; this pulls out the key and the date.
_FILENAME_RE = re.compile(r"^(?P<key>.+)_(?P<date>\d{4}-\d{2}-\d{2})\.json$")


def make_key(card_id: str, **params: Any) -> str:
    """Build a filesystem-safe cache key from a card id and query params.

    Example: make_key("pi_1", grade="PSA 10", days=180) -> "pi_1__days-180__grade-PSA-10"
    Params are sorted so the same request always maps to the same key.
    Why include params: PSA 9 sales and PSA 10 sales for one card are two
    different API calls and must not overwrite each other.
    """
    parts = [card_id] + [f"{k}-{v}" for k, v in sorted(params.items()) if v is not None]
    raw = "__".join(str(p) for p in parts)
    # Keep letters, digits, dot and dash; anything else (spaces, slashes) -> '-'.
    return re.sub(r"[^A-Za-z0-9.\-_]+", "-", raw)


@dataclass
class CacheHit:
    """A cached payload plus the date it was originally fetched."""
    payload: Any
    fetched_on: date


class ResponseCache:
    """Read/write raw JSON responses under a root folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _folder(self, endpoint: str) -> Path:
        return self.root / endpoint

    def path_for(self, endpoint: str, key: str, on: date) -> Path:
        return self._folder(endpoint) / f"{key}_{on.isoformat()}.json"

    def latest(self, endpoint: str, key: str) -> CacheHit | None:
        """Newest cached response for this key, however old, or None."""
        folder = self._folder(endpoint)
        if not folder.exists():
            return None
        best: tuple[date, Path] | None = None
        for path in folder.glob(f"{key}_*.json"):
            m = _FILENAME_RE.match(path.name)
            # Exact key match: glob "pi_1_*" would also match "pi_12_...".
            if not m or m.group("key") != key:
                continue
            d = date.fromisoformat(m.group("date"))
            if best is None or d > best[0]:
                best = (d, path)
        if best is None:
            return None
        with open(best[1], "r", encoding="utf-8") as f:
            return CacheHit(payload=json.load(f), fetched_on=best[0])

    def get_fresh(self, endpoint: str, key: str, max_age_days: int,
                  today: date) -> CacheHit | None:
        """Cached response if it is at most `max_age_days` old, else None.

        Age is measured in whole days: a file fetched today has age 0. With
        max_age_days=7, a file from exactly 7 days ago is still fresh and one
        from 8 days ago is stale.
        """
        hit = self.latest(endpoint, key)
        if hit is None:
            return None
        age = (today - hit.fetched_on).days
        return hit if age <= max_age_days else None

    def put(self, endpoint: str, key: str, payload: Any, on: date) -> Path:
        """Save a response. Same key + same day overwrites (one file per day)."""
        path = self.path_for(endpoint, key, on)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path
