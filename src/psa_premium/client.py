"""PokeInvest API client with caching, a monthly budget, and polite rate limiting.

Prices by PokeInvest (https://www.pokeinvest.io).

Every public method follows the same path through `_get`:
    1. Look in the disk cache. A fresh hit costs nothing, so return it.
    2. In dry-run mode, write down that a call WOULD be made and return None.
    3. Check the monthly budget. Refuse if it is used up.
    4. Wait so we never send more than one request per second.
    5. Send the request (retrying network errors / 5xx at most twice).
    6. Count the call, save the response to the cache, return it.

Error policy:
    429 (monthly limit reached) -> raise MonthlyLimitReached, never retry.
        Retrying cannot help, it only wastes time, so the run stops cleanly.
    401 (missing / unknown / exhausted key) -> raise AuthError, stop.
    404 (unknown card) -> raise CardNotFound; the caller skips that card.
    Connection errors, timeouts, 5xx -> retry up to `max_retries` times with
        exponential backoff, then raise ApiError.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

from .budget import BudgetExceeded, BudgetTracker
from .cache import CacheHit, ResponseCache, make_key

log = logging.getLogger(__name__)


# --- Exceptions -----------------------------------------------------------
class ApiError(RuntimeError):
    """Base class for API problems."""


class StopRun(ApiError):
    """An error after which no further calls should be attempted this run."""


class MonthlyLimitReached(StopRun):
    """Server returned 429: the key's monthly quota is used up."""


class AuthError(StopRun):
    """Server returned 401: key missing, unknown, or exhausted."""


class CardNotFound(ApiError):
    """Server returned 404 for this card id."""


@dataclass
class PlannedCall:
    """A call that dry-run mode would have made (for reporting)."""
    endpoint: str
    key: str


@dataclass
class ApiResult:
    """A response payload plus where it came from.

    `fetched_on` is the date the data was actually fetched from the API (for
    a cache hit, the cache file's date). Snapshots in the database use this
    date, so re-running from cache never invents a "new" snapshot.
    """
    payload: dict[str, Any]
    fetched_on: date
    from_cache: bool


def load_api_key(root: Path | None = None) -> str | None:
    """Read POKEINVEST_API_KEY from the environment or a .env file.

    The key is never written in code or config: .env is git-ignored.
    """
    load_dotenv(dotenv_path=(root / ".env") if root else None)
    key = os.environ.get("POKEINVEST_API_KEY", "").strip()
    if not key or key == "pk_live_your_key_here":
        return None
    return key


class PokeInvestClient:
    """Thin wrapper around the PokeInvest REST endpoints."""

    def __init__(
        self,
        settings: dict[str, Any],
        cache: ResponseCache,
        budget: BudgetTracker,
        api_key: str | None,
        dry_run: bool = False,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], date] = date.today,
    ) -> None:
        api = settings["api"]
        self.base_url = api["base_url"].rstrip("/")
        self.min_interval = float(api["min_seconds_between_calls"])
        self.max_retries = int(api["max_retries"])
        self.backoff = float(api["backoff_seconds"])
        self.timeout = float(api["timeout_seconds"])
        self.count_search = bool(api.get("count_search_against_budget", True))
        self.freshness: dict[str, int] = settings["cache"]["freshness_days"]
        self.cache = cache
        self.budget = budget
        self.api_key = api_key
        self.dry_run = dry_run
        # Session reuses the TCP connection between calls; injectable for tests.
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "psa-premium-research/0.1"
        # sleep/clock/today are injectable so tests run instantly and
        # deterministically (no real waiting, fixed dates).
        self._sleep = sleep
        self._clock = clock
        self._today = today
        self._last_request_at: float | None = None
        self.planned: list[PlannedCall] = []   # filled in dry-run mode
        self.calls_made = 0                     # sent this run

    def has_fresh(self, endpoint: str, card_id: str, **params: Any) -> bool:
        """True if this call would be served from the cache (costs nothing)."""
        hit = self.cache.get_fresh(endpoint, make_key(card_id, **params),
                                   self.freshness[endpoint], self._today())
        return hit is not None

    # --- endpoints --------------------------------------------------------
    def search(self, query: str, limit: int = 8) -> ApiResult | None:
        """GET /api/search?q=...  Find card ids by text. Keyless per the docs."""
        return self._get("search", "/api/search", {"q": query, "limit": limit},
                         key=make_key("q", q=query, limit=limit), needs_key=False)

    def prices(self, card_id: str) -> ApiResult | None:
        """GET /api/prices/{id}  Median raw + graded prices and sale counts."""
        return self._get("prices", f"/api/prices/{card_id}", {}, key=make_key(card_id))

    def population(self, card_id: str) -> ApiResult | None:
        """GET /api/population/{id}  PSA population counts psa_10..psa_1, total."""
        return self._get("population", f"/api/population/{card_id}", {}, key=make_key(card_id))

    def sales(self, card_id: str, grade: str, days: int) -> ApiResult | None:
        """GET /api/sales/{id}?grade=PSA 10&days=180  Up to 500 newest sales.

        `grade` uses the API's label format, e.g. "PSA 10" (not "10").
        """
        params = {"grade": grade, "days": days}
        return self._get("sales", f"/api/sales/{card_id}", params,
                         key=make_key(card_id, **params))

    def price_history(self, card_id: str, grade: str) -> ApiResult | None:
        """GET /api/price-history/{id}?grade=PSA 10  Dated price series."""
        params = {"grade": grade}
        return self._get("price_history", f"/api/price-history/{card_id}", params,
                         key=make_key(card_id, **params))

    # --- core -------------------------------------------------------------
    def _get(self, endpoint: str, path: str, params: dict[str, Any], key: str,
             needs_key: bool = True) -> ApiResult | None:
        """Cache -> dry-run -> budget -> rate limit -> request -> cache. See module docstring."""
        today = self._today()

        # 1. Fresh cache hit: free.
        hit: CacheHit | None = self.cache.get_fresh(endpoint, key, self.freshness[endpoint], today)
        if hit is not None:
            log.debug("cache hit %s/%s (%s)", endpoint, key, hit.fetched_on)
            return ApiResult(hit.payload, hit.fetched_on, from_cache=True)

        counts = needs_key or self.count_search

        # 2. Dry run: only record what would happen.
        if self.dry_run:
            self.planned.append(PlannedCall(endpoint, key))
            return None

        # 3. Budget, checked BEFORE sending so we never overshoot.
        if counts:
            self.budget.check(1)
        if needs_key and not self.api_key:
            raise AuthError("No API key. Copy .env.example to .env and set POKEINVEST_API_KEY.")

        headers = {"X-API-Key": self.api_key} if needs_key else {}
        url = self.base_url + path
        payload = self._request_with_retries(endpoint, url, params, headers, counts)

        # 6. Save the raw response so this exact call is never paid for twice.
        self.cache.put(endpoint, key, payload, today)
        return ApiResult(payload, today, from_cache=False)

    def _wait_for_rate_limit(self) -> None:
        """Sleep just long enough to keep >= min_interval seconds between requests."""
        if self._last_request_at is not None:
            elapsed = self._clock() - self._last_request_at
            if elapsed < self.min_interval:
                self._sleep(self.min_interval - elapsed)
        self._last_request_at = self._clock()

    def _request_with_retries(self, endpoint: str, url: str, params: dict[str, Any],
                              headers: dict[str, str], counts: bool) -> dict[str, Any]:
        """Send one GET, retrying only transient failures.

        Budget rule: every request we actually send counts as one call, even
        one that fails, because we can't know which ones the server counted.
        Over-counting is safe; under-counting could get the key cut off.
        """
        attempts = 1 + self.max_retries
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            if counts and attempt > 1:
                self.budget.check(1)   # a retry also costs a call
            self._wait_for_rate_limit()
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if counts:
                    self.budget.record(endpoint)
                self.calls_made += 1
                last_error = exc
                log.warning("network error on %s (attempt %d/%d): %s", url, attempt, attempts, exc)
            else:
                if counts:
                    self.budget.record(endpoint)
                self.calls_made += 1
                status = resp.status_code
                if status == 200:
                    return resp.json()
                if status == 429:
                    raise MonthlyLimitReached("429 from PokeInvest: monthly call limit reached. Stopping.")
                if status == 401:
                    raise AuthError(f"401 from PokeInvest: {_error_text(resp)} (missing, unknown or exhausted key).")
                if status == 404:
                    raise CardNotFound(f"404 from PokeInvest for {url}")
                if 500 <= status < 600:
                    last_error = ApiError(f"HTTP {status} from {url}")
                    log.warning("server error %d on %s (attempt %d/%d)", status, url, attempt, attempts)
                else:
                    # Other 4xx means our request is wrong; retrying won't fix it.
                    raise ApiError(f"HTTP {status} from {url}: {_error_text(resp)}")
            if attempt < attempts:
                # Exponential backoff: 2s, 4s, ... gives a flaky server time to recover.
                self._sleep(self.backoff * 2 ** (attempt - 1))
        raise ApiError(f"Giving up on {url} after {attempts} attempts: {last_error}")


def _error_text(resp: requests.Response) -> str:
    """Pull the documented {"error": "..."} message out of an error response."""
    try:
        return str(resp.json().get("error", resp.text[:200]))
    except ValueError:
        return resp.text[:200]


def build_client(root: Path, settings: dict[str, Any], dry_run: bool = False) -> PokeInvestClient:
    """Wire up a client with the project's cache folder, usage file and .env key."""
    cache = ResponseCache(root / "data" / "raw")
    budget = BudgetTracker(root / "data" / "api_usage.json", settings["api"]["monthly_budget"])
    return PokeInvestClient(settings, cache, budget, load_api_key(root), dry_run=dry_run)
