"""Complete card lists for each set, from TCGCSV (a free mirror of TCGplayer's catalog).

Why a second source: PokeInvest has no "list every card in a set" endpoint, and
finding cards one search at a time would cost a call per card before any data is
fetched. TCGCSV (https://tcgcsv.com) publishes TCGplayer's product catalog as
static JSON: every product in every set, with its collector number and rarity.
PokeInvest's /api/prices, /api/population and /api/sales accept a TCGplayer
product id in place of a pi_ id, so the catalog gives us ids to fetch for free.

TCGCSV calls never touch the PokeInvest budget. They are still cached under
data/raw/tcgcsv/ (git-ignored) and sent at most one every `min_seconds_between_calls`.

What counts as a card:
  * a product with a collector Number and a Rarity that isn't "Code Card"
    (this drops booster boxes, ETBs, tins and code cards);
  * one product per printed collector number ("15/102", not "15": Celebrations'
    Classic Collection reprints Venusaur 15/102 and Here Comes Team Rocket! 15/82,
    two different cards). Some sets (Prismatic Evolutions, Black
    Bolt, White Flare, Ascended Heroes) list Poke Ball / Master Ball / Energy
    Symbol pattern reverse holos as separate products with the same number.
    Those are variants of a card, not cards of the set, so only the plain
    printing is kept.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

import requests

from .cache import ResponseCache
from .config import load_yaml

log = logging.getLogger(__name__)

# TCGplayer rarity -> the short codes config/sets.yaml uses. Anything not listed
# keeps its TCGplayer name (Common, Rare, Holo Rare, ...).
RARITY_CODES = {
    "Special Illustration Rare": "SIR",
    "Illustration Rare": "IR",
    "Hyper Rare": "HR",
    "Ultra Rare": "UR",
}

# A parenthesised suffix like "(Poke Ball Pattern)" marks a variant printing.
_VARIANT_RE = re.compile(r"\(([^)]*)\)\s*$")


@dataclass(frozen=True)
class SetSpec:
    """One set from config/collection.yaml."""
    name: str
    release_date: str
    code: str
    tcgplayer_groups: tuple[int, ...]


@dataclass(frozen=True)
class CatalogCard:
    """One card of one set, as listed by TCGplayer."""
    tcgplayer_id: str
    name: str
    number: str          # collector number as printed, e.g. "170", "TG05", "SV049"
    rarity: str          # TCGplayer rarity name
    set_name: str
    release_date: str

    @property
    def rarity_type(self) -> str:
        return RARITY_CODES.get(self.rarity, self.rarity)


def load_set_specs(path: Path) -> list[SetSpec]:
    """Read config/collection.yaml."""
    out = []
    for s in load_yaml(path).get("sets") or []:
        out.append(SetSpec(name=s["name"], release_date=str(s["release_date"]),
                           code=str(s.get("code", "")),
                           tcgplayer_groups=tuple(int(g) for g in s["tcgplayer_groups"])))
    return out


def normalize_number(raw: str) -> str:
    """'001/131' -> '1', 'TG05/TG30' -> 'TG05', 'SV049/SV094' -> 'SV049'.

    The part after the slash (set size) is dropped. Leading zeros are dropped
    only from purely numeric numbers, to match how config/sets.yaml writes them.
    """
    head = str(raw).split("/")[0].strip()
    if head.isdigit():
        return head.lstrip("0") or "0"
    return head


def _extended(product: dict[str, Any]) -> dict[str, str]:
    return {e.get("name"): e.get("value") for e in product.get("extendedData") or []}


def is_variant_name(name: str) -> bool:
    """True if the name ends in a pattern/variant suffix such as '(Master Ball Pattern)'."""
    return _VARIANT_RE.search(name) is not None


def parse_products(products_payload: dict[str, Any], spec: SetSpec) -> list[CatalogCard]:
    """Turn one TCGCSV /products response into cards, one per collector number.

    Products are grouped by the number exactly as printed (with the "/set size"
    part). When several share one, the plain printing wins (no
    parenthesised suffix), then the lowest product id (the original listing).
    """
    by_number: dict[str, list[dict[str, Any]]] = {}
    for p in products_payload.get("results") or []:
        ex = _extended(p)
        number, rarity = ex.get("Number"), ex.get("Rarity")
        if not number or not rarity or rarity == "Code Card":
            continue
        by_number.setdefault(number.strip(), []).append(p)

    cards = []
    for printed, products in by_number.items():
        best = min(products, key=lambda p: (is_variant_name(p.get("name", "")), int(p["productId"])))
        if len(products) > 1:
            log.debug("%s #%s: kept %s, dropped %d variant(s)", spec.name, printed,
                      best.get("name"), len(products) - 1)
        cards.append(CatalogCard(
            tcgplayer_id=str(best["productId"]),
            name=best.get("name", ""),
            number=normalize_number(printed),
            rarity=_extended(best)["Rarity"],
            set_name=spec.name,
            release_date=spec.release_date,
        ))
    return sorted(cards, key=lambda c: int(c.tcgplayer_id))


def merge_set(spec: SetSpec, payloads: list[dict[str, Any]]) -> list[CatalogCard]:
    """Cards of a set across its main group and subsets (Trainer Gallery etc.).

    Subset numbers (TG05, GG12, SV049) never clash with main-set numbers, so a
    plain concatenation is safe; a repeated product id is kept once.
    """
    seen: set[str] = set()
    out = []
    for payload in payloads:
        for c in parse_products(payload, spec):
            if c.tcgplayer_id not in seen:
                seen.add(c.tcgplayer_id)
                out.append(c)
    return out


class TcgCsvCatalog:
    """Fetch and cache TCGCSV product lists. Free: no key, no PokeInvest budget."""

    def __init__(self, settings: dict[str, Any], cache: ResponseCache,
                 session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 today: Callable[[], date] = date.today,
                 offline: bool = False) -> None:
        c = settings["catalog"]
        self.base_url = c["base_url"].rstrip("/")
        self.category = int(c["category_id"])
        self.freshness = int(c["freshness_days"])
        self.min_interval = float(c["min_seconds_between_calls"])
        self.timeout = float(settings["api"]["timeout_seconds"])
        self.cache = cache
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "psa-premium-research/0.1"
        self._sleep = sleep
        self._today = today
        self.offline = offline      # True: use cache only, never download
        self.downloads = 0

    def products(self, group_id: int) -> dict[str, Any]:
        """Products of one TCGplayer group (set), from cache when fresh."""
        key = f"group-{group_id}"
        hit = self.cache.get_fresh("tcgcsv", key, self.freshness, self._today())
        if hit is None and self.offline:
            hit = self.cache.latest("tcgcsv", key)
            if hit is None:
                raise FileNotFoundError(f"group {group_id} is not cached and offline=True")
        if hit is not None:
            return hit.payload
        if self.downloads:
            self._sleep(self.min_interval)
        url = f"{self.base_url}/{self.category}/{group_id}/products"
        resp = self.session.get(url, timeout=self.timeout)
        self.downloads += 1
        if resp.status_code != 200:
            raise RuntimeError(f"TCGCSV returned HTTP {resp.status_code} for {url}")
        payload = resp.json()
        if not payload.get("success", True):
            raise RuntimeError(f"TCGCSV reported failure for {url}: {payload.get('errors')}")
        self.cache.put("tcgcsv", key, payload, self._today())
        return payload

    def cards(self, spec: SetSpec) -> list[CatalogCard]:
        """Every card of one set (main group + subsets)."""
        return merge_set(spec, [self.products(g) for g in spec.tcgplayer_groups])
