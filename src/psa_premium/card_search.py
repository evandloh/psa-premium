"""Search collected cards by name and show prices, gem rate and the model's view.

Reads data/cards.db only. Never calls the API.

Matching (case- and accent-insensitive):
  * Every word of the query must match a word of the card name. A query word
    of 3+ letters matches any name word that STARTS with it ("umbr" ->
    "Umbreon"); 1-2 letter words must match a whole word, so "ex" finds
    "Umbreon ex" but not "Rotom Dex" or "Exeggutor". Variants come along for
    free: "umbreon" finds Umbreon ex, Umbreon GX, Umbreon VMAX,
    "Umbreon & Darkrai GX", ...
  * Typos: if nothing matches exactly, words within a small edit distance
    count too (1 edit for 4-7 letters, 2 for 8+). Words of 3 letters or
    fewer must match exactly, so "ex" or "v" never fuzzy-match anything.

Model columns: for cards that pass the Phase 2 filters, the main Phase 2
model (ln premium ~ gem rate + rarity FE + set FE, fit on the full filtered
sample) gives a predicted premium; the residual is actual / predicted - 1.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .scale import MAIN_FORMULA, FilterRules, add_features, apply_filters, fit_model, prepare_design

MISSING = "—"
MARK_SUBSET = "*"
MARK_RECENT = "†"
SUBSET_COVERAGE_NOTE = (f"{MARK_SUBSET} subset card (Trainer Gallery / Galarian Gallery / Shiny Vault): "
                        "PokeInvest's graded-price coverage for these is poor, prices may be missing or thin")
RECENT_NOTE = (f"{MARK_RECENT} set released < 6 months before collection: early PSA population is "
               "hand-picked submissions, so the gem rate runs high")

# TCGplayer appends the printed number to some names: "Umbreon ex - 060/131".
_NUMBER_SUFFIX_RE = re.compile(r"\s+-\s+[A-Za-z]*\d+[A-Za-z]?/[A-Za-z]*\d+\s*$")


# --- text ------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Lowercase, strip accents (Pokémon -> pokemon), drop apostrophes, other punctuation -> space."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = text.replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def clean_name(name: str) -> str:
    """'Umbreon ex - 060/131' -> 'Umbreon ex'."""
    return _NUMBER_SUFFIX_RE.sub("", str(name)).strip()


def edit_distance(a: str, b: str, limit: int = 3) -> int:
    """Levenshtein distance (insert/delete/substitute), stopping early once it exceeds `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def allowed_typos(word: str) -> int:
    """How many edits a query word may be off by."""
    if len(word) <= 3:
        return 0
    return 1 if len(word) <= 7 else 2


def word_matches(query_word: str, name_words: list[str], fuzzy: bool) -> bool:
    if len(query_word) <= 2:
        if query_word in name_words:
            return True
    elif any(w.startswith(query_word) for w in name_words):
        return True
    if not fuzzy:
        return False
    k = allowed_typos(query_word)
    # Compare against whole words and against same-length prefixes, so a
    # typo in a partial word ("umbrin" for "umbreon") still matches.
    return k > 0 and any(edit_distance(query_word, w, k) <= k
                         or edit_distance(query_word, w[:len(query_word)], k) <= k
                         for w in name_words)


def name_matches(query: str, name: str, fuzzy: bool = False) -> bool:
    """True if every word of the query matches some word of the name."""
    q, n = normalize(query).split(), normalize(clean_name(name)).split()
    return bool(q) and all(word_matches(w, n, fuzzy) for w in q)


def find(cards: pd.DataFrame, query: str) -> tuple[pd.DataFrame, bool]:
    """Cards matching the query. Returns (matches, used_fuzzy).

    Exact (substring) matches win; fuzzy matching is used only when there
    are none, so a correct query never gets padded with near-misses.
    """
    exact = cards[cards["name"].map(lambda n: name_matches(query, n))]
    if len(exact):
        return exact, False
    fuzzy = cards[cards["name"].map(lambda n: name_matches(query, n, fuzzy=True))]
    return fuzzy, True


# --- model -----------------------------------------------------------------------
def model_predictions(cards: pd.DataFrame, collection_date: pd.Timestamp,
                      rules: FilterRules = FilterRules(), min_category_count: int = 3) -> pd.DataFrame:
    """Predicted premium and residual for every card that passes the Phase 2 filters.

    The model is fit on ALL filtered cards (not just the search results), so
    predictions are the same ones behind RESULTS.md. Returns one row per
    passing card: pokeinvest_id, predicted_premium, residual_pct.
    """
    kept, _ = apply_filters(cards, rules)
    if len(kept) < 10:
        return pd.DataFrame(columns=["pokeinvest_id", "predicted_premium", "residual_pct"])
    df = add_features(kept, collection_date)
    fit = fit_model(df, MAIN_FORMULA, "main", min_category_count=min_category_count)
    design = prepare_design(df, min_category_count)
    fitted = fit.res.fittedvalues.reindex(design.index)
    out = pd.DataFrame({"pokeinvest_id": df["pokeinvest_id"], "predicted_premium": np.exp(fitted)})
    out["residual_pct"] = (df["premium_ratio"] / out["predicted_premium"] - 1) * 100
    return out.dropna().reset_index(drop=True)


# --- table -----------------------------------------------------------------------
def _money(x: float) -> str:
    return f"${x:,.0f}" if x >= 1000 else f"${x:,.2f}"


def price_cell(median: float, sales: float) -> str:
    if pd.isna(median) or median is None or median <= 0:
        return MISSING
    n = "?" if pd.isna(sales) else f"{int(sales)}"
    return f"{_money(float(median))} ({n})"


def ratio_cell(x: float) -> str:
    return MISSING if pd.isna(x) else f"{x:.2f}x"


@dataclass
class SearchResult:
    query: str
    used_fuzzy: bool
    table: pd.DataFrame          # display strings, one row per card, best first
    total_matches: int
    any_subset: bool
    any_recent: bool


def build_table(matches: pd.DataFrame, predictions: pd.DataFrame,
                collection_date: pd.Timestamp, limit: int | None = None) -> tuple[pd.DataFrame, bool, bool]:
    """Display table sorted by PSA 10 price, highest first (missing prices last)."""
    from .scale import subset_of
    m = matches.merge(predictions, on="pokeinvest_id", how="left")
    m = m.sort_values(["psa10_median", "psa9_median"], ascending=False, na_position="last")
    if limit:
        m = m.head(limit)
    cutoff = collection_date - pd.DateOffset(months=6)
    is_subset = m["card_number"].map(lambda n: subset_of(n) is not None)
    is_recent = pd.to_datetime(m["release_date"], errors="coerce") > cutoff

    def premium(r):
        ok = pd.notna(r.psa9_median) and pd.notna(r.psa10_median) and r.psa9_median > 0
        return ratio_cell(r.psa10_median / r.psa9_median) if ok else MISSING

    def gem(r):
        ok = pd.notna(r.psa_10) and pd.notna(r.pop_total) and r.pop_total > 0
        return f"{100 * r.psa_10 / r.pop_total:.1f}%" if ok else MISSING

    rows = []
    for (_, r), sub, rec in zip(m.iterrows(), is_subset, is_recent):
        marks = (MARK_SUBSET if sub else "") + (MARK_RECENT if rec else "")
        rows.append({
            "Card": clean_name(r["name"]) + (f" {marks}" if marks else ""),
            "Set": r["set_name"],
            "No.": str(r["card_number"]),
            "Rarity": str(r["rarity_type"]),
            "PSA 9 (sales)": price_cell(r["psa9_median"], r["psa9_sales"]),
            "PSA 10 (sales)": price_cell(r["psa10_median"], r["psa10_sales"]),
            "Premium": premium(r),
            "Gem rate": gem(r),
            "PSA pop": MISSING if pd.isna(r["pop_total"]) else f"{int(r['pop_total']):,}",
            "Model pred.": ratio_cell(r.get("predicted_premium")),
            "Residual": MISSING if pd.isna(r.get("residual_pct")) else f"{r['residual_pct']:+.0f}%",
        })
    return pd.DataFrame(rows), bool(is_subset.any()), bool(is_recent.any())


def search(cards: pd.DataFrame, query: str, predictions: pd.DataFrame,
           collection_date: pd.Timestamp, limit: int | None = 50) -> SearchResult:
    matches, used_fuzzy = find(cards, query)
    table, any_subset, any_recent = build_table(matches, predictions, collection_date, limit)
    return SearchResult(query, used_fuzzy, table, len(matches), any_subset, any_recent)


def format_table(table: pd.DataFrame) -> str:
    """Plain-text table: text columns left-aligned, numbers right-aligned."""
    if table.empty:
        return ""
    left = {"Card", "Set", "Rarity"}
    widths = {c: max(len(c), *(len(v) for v in table[c])) for c in table.columns}
    def fmt(c, v):
        return v.ljust(widths[c]) if c in left else v.rjust(widths[c])
    lines = ["  ".join(fmt(c, c) for c in table.columns),
             "  ".join("-" * widths[c] for c in table.columns)]
    lines += ["  ".join(fmt(c, str(v)) for c, v in row.items()) for _, row in table.iterrows()]
    return "\n".join(lines)
