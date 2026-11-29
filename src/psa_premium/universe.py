"""Build the card universe from config/sets.yaml using /api/search.

There is no "list every card in a set" endpoint, so we search for each
chase card by name + number and pick the best-matching result. Matching is
scored so the auto mode can flag weak matches for a human to check.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import load_yaml

log = logging.getLogger(__name__)

UNIVERSE_COLUMNS = ["pokeinvest_id", "name", "set_name", "card_number", "rarity_type",
                    "release_date", "api_set_name", "match_confidence", "needs_review", "query"]


@dataclass
class CardSpec:
    """One chase card as described in sets.yaml (what we are looking for)."""
    set_name: str
    release_date: str
    name: str
    number: str
    rarity_type: str
    query: str


@dataclass
class Match:
    """One search result scored against a CardSpec."""
    pokeinvest_id: str
    api_name: str
    api_set: str
    psa_10_usd: float | None
    psa_population: int | None
    score: float
    bulk_reason: str | None


def load_card_specs(path: Path) -> list[CardSpec]:
    """Flatten sets.yaml into one CardSpec per chase card."""
    specs: list[CardSpec] = []
    for s in load_yaml(path).get("sets", []):
        for c in s.get("cards", []):
            number = str(c["number"])
            specs.append(CardSpec(
                set_name=s["name"],
                release_date=str(s["release_date"]),
                name=c["name"],
                number=number,
                rarity_type=c["rarity_type"],
                # Default query mirrors the docs' example style ("umbreon vmax 215").
                query=c.get("query") or f"{c['name']} {number}",
            ))
    return specs


def _norm(text: str) -> str:
    """Lowercase, drop apostrophes, turn other punctuation into spaces.

    Why: "Lillie's" vs "Lillies" or "Scarlet & Violet" vs "scarlet violet"
    should compare equal.
    """
    text = text.lower().replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _card_number(api_name: str) -> str | None:
    """Pull the collector number out of an API name like 'Charizard ex #199'."""
    m = re.search(r"#\s*([A-Za-z0-9]+)", api_name)
    return m.group(1).lstrip("0") if m else None


def score_match(spec: CardSpec, api_name: str, api_set: str) -> float:
    """Score in [0, 1] for how well a search result fits the wanted card.

    Weights (judgment calls, tuned so that only a full match scores 1.0):
      0.5  collector number matches  -> the strongest signal; numbers are
           unique within a set while names repeat (e.g. several "Pikachu ex")
      0.3  set name matches          -> separates reprints across sets
      0.2  share of the wanted name's words found in the result name
    """
    score = 0.0
    if _card_number(api_name) == spec.number.lstrip("0"):
        score += 0.5
    want_set, got_set = _norm(spec.set_name), _norm(api_set)
    if want_set and (want_set in got_set or got_set in want_set):
        score += 0.3
    want_words = set(_norm(spec.name).split())
    got_words = set(_norm(api_name).split())
    if want_words:
        score += 0.2 * len(want_words & got_words) / len(want_words)
    return round(score, 3)


def bulk_reason(psa_10_usd: float | None, psa_population: int | None,
                settings: dict[str, Any]) -> str | None:
    """Why a card counts as 'bulk' (too thinly traded to study), or None if it's fine."""
    u = settings["universe"]
    if psa_10_usd is None or psa_10_usd < u["min_psa10_usd"]:
        return f"PSA 10 price {psa_10_usd} < ${u['min_psa10_usd']}"
    if psa_population is None or psa_population < u["min_psa_population"]:
        return f"PSA population {psa_population} < {u['min_psa_population']}"
    return None


def rank_matches(spec: CardSpec, search_payload: dict[str, Any],
                 settings: dict[str, Any]) -> list[Match]:
    """Score every search result for this spec, best first."""
    matches = []
    for c in search_payload.get("cards", []):
        matches.append(Match(
            pokeinvest_id=c["id"],
            api_name=c.get("name", ""),
            api_set=c.get("set", ""),
            psa_10_usd=c.get("psa_10_usd"),
            psa_population=c.get("psa_population"),
            score=score_match(spec, c.get("name", ""), c.get("set", "")),
            bulk_reason=bulk_reason(c.get("psa_10_usd"), c.get("psa_population"), settings),
        ))
    return sorted(matches, key=lambda m: m.score, reverse=True)


def universe_row(spec: CardSpec, match: Match, needs_review: bool) -> dict[str, Any]:
    """The CSV row written for a confirmed match."""
    return {
        "pokeinvest_id": match.pokeinvest_id,
        "name": spec.name,
        "set_name": spec.set_name,
        "card_number": spec.number,
        "rarity_type": spec.rarity_type,
        "release_date": spec.release_date,
        "api_set_name": match.api_set,
        "match_confidence": match.score,
        "needs_review": needs_review,
        "query": spec.query,
    }


def write_universe(rows: list[dict[str, Any]], path: Path) -> None:
    """Write data/universe.csv, de-duplicating ids (two queries can hit one card)."""
    seen: set[str] = set()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=UNIVERSE_COLUMNS)
        writer.writeheader()
        for row in rows:
            if row["pokeinvest_id"] in seen:
                log.warning("duplicate id %s (%s) skipped", row["pokeinvest_id"], row["name"])
                continue
            seen.add(row["pokeinvest_id"])
            writer.writerow(row)


def read_universe(path: Path) -> list[dict[str, str]]:
    """Read data/universe.csv as a list of dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
