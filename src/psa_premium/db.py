"""SQLite storage: schema plus functions that turn API payloads into rows.

Why SQLite: a single file, zero setup, real SQL. Snapshots accumulate across
weekly runs, and pandas can read any query straight into a DataFrame.

Design choices:
  * Snapshot tables are keyed by (card, snapshot_date, ...), and inserts use
    INSERT OR REPLACE. Re-running on the same day overwrites rather than
    duplicating, and each weekly run adds a new dated snapshot -> time series.
  * snapshot_date is the date the API data was fetched (the cache file's
    date), not the date the script ran, so replaying cached data is harmless.
  * The ungraded (raw) price is stored in price_snapshots as grader='RAW',
    grade='RAW' so the EV calculator can find it in the same table.
  * catalog_cards holds every card of every collected set (from TCGCSV), keyed
    by TCGplayer product id, with the pi_ id once PokeInvest has told us, and
    the outcome of the last fetch. A card PokeInvest doesn't know (404) is
    remembered, so later runs don't pay for it again.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    pokeinvest_id TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    set_name      TEXT NOT NULL,
    card_number   TEXT,
    rarity_type   TEXT,
    release_date  TEXT              -- ISO date, e.g. 2025-01-17
);

CREATE TABLE IF NOT EXISTS price_snapshots (
    pokeinvest_id TEXT NOT NULL,
    snapshot_date TEXT NOT NULL,
    grader        TEXT NOT NULL,    -- PSA, CGC, BGS, ... or RAW for ungraded
    grade         TEXT NOT NULL,    -- '10', '9', ... or RAW
    median_usd    REAL,
    sales         INTEGER,
    window_days   INTEGER,
    low_usd       REAL,
    high_usd      REAL,
    PRIMARY KEY (pokeinvest_id, snapshot_date, grader, grade)
);

CREATE TABLE IF NOT EXISTS population_snapshots (
    pokeinvest_id TEXT NOT NULL,
    snapshot_date TEXT NOT NULL,
    psa_1 INTEGER, psa_2 INTEGER, psa_3 INTEGER, psa_4 INTEGER, psa_5 INTEGER,
    psa_6 INTEGER, psa_7 INTEGER, psa_8 INTEGER, psa_9 INTEGER, psa_10 INTEGER,
    total         INTEGER,
    gem_rate_pct  REAL,
    psa_last_updated TEXT,
    PRIMARY KEY (pokeinvest_id, snapshot_date)
);

CREATE TABLE IF NOT EXISTS sales (
    pokeinvest_id TEXT NOT NULL,
    sale_date     TEXT NOT NULL,
    price_usd     REAL NOT NULL,
    grader        TEXT,
    grade         TEXT,
    platform      TEXT,
    sale_type     TEXT,
    title         TEXT NOT NULL DEFAULT '',   -- '' not NULL: SQLite treats NULLs as distinct in UNIQUE
    url           TEXT,
    UNIQUE (pokeinvest_id, sale_date, price_usd, title)
);

CREATE TABLE IF NOT EXISTS catalog_cards (
    tcgplayer_id  TEXT PRIMARY KEY,
    pokeinvest_id TEXT,             -- NULL until the first successful fetch
    name          TEXT NOT NULL,
    set_name      TEXT NOT NULL,
    card_number   TEXT,
    rarity        TEXT,             -- TCGplayer rarity name
    release_date  TEXT,
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending | ok | not_found | error
    last_checked  TEXT              -- ISO date of the last fetch attempt
);

CREATE TABLE IF NOT EXISTS price_history (
    pokeinvest_id TEXT NOT NULL,
    grade         TEXT NOT NULL,    -- label as the API gives it, e.g. 'PSA 10'
    date          TEXT NOT NULL,
    price_usd     REAL,
    sales         INTEGER,
    PRIMARY KEY (pokeinvest_id, grade, date)
);
"""

PSA_GRADES = list(range(1, 11))


def connect(path: Path) -> sqlite3.Connection:
    """Open (and if needed create) the database with the schema in place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


# --- writers: one per API payload type -------------------------------------
def upsert_cards(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update card metadata from universe.csv rows."""
    data = [(r["pokeinvest_id"], r["name"], r["set_name"], r.get("card_number"),
             r.get("rarity_type"), r.get("release_date")) for r in rows]
    conn.executemany("INSERT OR REPLACE INTO cards VALUES (?, ?, ?, ?, ?, ?)", data)
    conn.commit()
    return len(data)


def insert_prices(conn: sqlite3.Connection, card_id: str, payload: dict[str, Any],
                  snapshot_date: date) -> int:
    """Store the ungraded row and every graded row of a /api/prices response."""
    rows = []
    raw = payload.get("ungraded")
    if raw:
        rows.append(("RAW", "RAW", raw))
    for g in payload.get("graded") or []:
        rows.append((g.get("grader"), str(g.get("grade")), g))
    data = [(card_id, snapshot_date.isoformat(), grader, grade, r.get("median_usd"),
             r.get("sales"), r.get("window_days"), r.get("low_usd"), r.get("high_usd"))
            for grader, grade, r in rows if grader]
    conn.executemany("INSERT OR REPLACE INTO price_snapshots VALUES (?,?,?,?,?,?,?,?,?)", data)
    conn.commit()
    return len(data)


def insert_population(conn: sqlite3.Connection, card_id: str, payload: dict[str, Any],
                      snapshot_date: date) -> int:
    """Store one /api/population response as one row."""
    pop = payload.get("population") or {}
    counts = [pop.get(f"psa_{g}") for g in PSA_GRADES]
    conn.execute(
        "INSERT OR REPLACE INTO population_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (card_id, snapshot_date.isoformat(), *counts, pop.get("total"),
         payload.get("gem_rate_pct"), payload.get("psa_last_updated")),
    )
    conn.commit()
    return 1


def insert_population_from_prices(conn: sqlite3.Connection, card_id: str,
                                  payload: dict[str, Any], snapshot_date: date) -> int:
    """Store the PSA 10 count, total and gem rate embedded in a /api/prices response.

    /api/prices carries population.psa_10 and population.psa_total, which give
    the same gem rate as /api/population (checked on all 47 cached cards on
    2026-12-01). Only the PSA 1-9 breakdown is missing, so those columns stay
    NULL. INSERT OR IGNORE: a full /api/population row for the same day is
    never overwritten by this partial one. Returns 1 if a row was written.
    """
    pop = payload.get("population") or {}
    psa_10, total = pop.get("psa_10"), pop.get("psa_total")
    if psa_10 is None or not total:
        return 0
    gem = round(100.0 * psa_10 / total, 2)
    before = conn.total_changes
    conn.execute(
        "INSERT OR IGNORE INTO population_snapshots "
        "(pokeinvest_id, snapshot_date, psa_10, total, gem_rate_pct, psa_last_updated) "
        "VALUES (?,?,?,?,?,?)",
        (card_id, snapshot_date.isoformat(), psa_10, total, gem, pop.get("psa_last_updated")),
    )
    conn.commit()
    return conn.total_changes - before


def upsert_catalog(conn: sqlite3.Connection, cards: Iterable[Any]) -> int:
    """Add catalog cards (catalog.CatalogCard). Existing rows keep their status and pi_ id."""
    data = [(c.tcgplayer_id, c.name, c.set_name, c.number, c.rarity, c.release_date) for c in cards]
    conn.executemany(
        "INSERT INTO catalog_cards (tcgplayer_id, name, set_name, card_number, rarity, release_date) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(tcgplayer_id) DO UPDATE SET "
        "name=excluded.name, set_name=excluded.set_name, card_number=excluded.card_number, "
        "rarity=excluded.rarity, release_date=excluded.release_date", data)
    conn.commit()
    return len(data)


def mark_catalog(conn: sqlite3.Connection, tcgplayer_id: str, status: str, on: date,
                 pokeinvest_id: str | None = None) -> None:
    """Record the outcome of fetching one catalog card."""
    conn.execute(
        "UPDATE catalog_cards SET status = ?, last_checked = ?, "
        "pokeinvest_id = COALESCE(?, pokeinvest_id) WHERE tcgplayer_id = ?",
        (status, on.isoformat(), pokeinvest_id, tcgplayer_id))
    conn.commit()


def add_card_if_missing(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    """Add a card row unless one exists. Hand-entered rows from universe.csv win."""
    conn.execute("INSERT OR IGNORE INTO cards VALUES (?, ?, ?, ?, ?, ?)",
                 (row["pokeinvest_id"], row["name"], row["set_name"], row.get("card_number"),
                  row.get("rarity_type"), row.get("release_date")))
    conn.commit()


def catalog_status(conn: sqlite3.Connection) -> dict[str, tuple[str, str | None]]:
    """tcgplayer_id -> (status, pokeinvest_id) for every catalog card."""
    return {t: (s, p) for t, s, p in
            conn.execute("SELECT tcgplayer_id, status, pokeinvest_id FROM catalog_cards")}


def insert_sales(conn: sqlite3.Connection, card_id: str, payload: dict[str, Any]) -> int:
    """Store individual sales; duplicates (same id, date, price, title) are ignored.

    Why INSERT OR IGNORE: weekly runs return overlapping 180-day windows, so
    most sales come back again. The UNIQUE constraint drops repeats.
    Returns the number of NEW sales stored.
    """
    before = conn.total_changes
    data = [(card_id, s.get("date"), s.get("price_usd"), s.get("grader"),
             None if s.get("grade") is None else str(s.get("grade")),
             s.get("platform"), s.get("sale_type"), s.get("title") or "", s.get("url"))
            for s in payload.get("sales") or [] if s.get("price_usd") is not None]
    conn.executemany("INSERT OR IGNORE INTO sales VALUES (?,?,?,?,?,?,?,?,?)", data)
    conn.commit()
    return conn.total_changes - before


def insert_price_history(conn: sqlite3.Connection, card_id: str, payload: dict[str, Any]) -> int:
    """Store /api/price-history points; `grades` maps label -> list of points."""
    data = [(card_id, label, p.get("date"), p.get("price_usd"), p.get("sales"))
            for label, points in (payload.get("grades") or {}).items() for p in points]
    conn.executemany("INSERT OR REPLACE INTO price_history VALUES (?,?,?,?,?)", data)
    conn.commit()
    return len(data)


# --- readers ---------------------------------------------------------------
def read_table(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a query and return a DataFrame."""
    return pd.read_sql_query(sql, conn, params=params)


def latest_population(conn: sqlite3.Connection) -> pd.DataFrame:
    """Most recent population snapshot for every card."""
    return read_table(conn, """
        SELECT p.* FROM population_snapshots p
        JOIN (SELECT pokeinvest_id, MAX(snapshot_date) AS d
              FROM population_snapshots GROUP BY pokeinvest_id) m
          ON p.pokeinvest_id = m.pokeinvest_id AND p.snapshot_date = m.d
    """)


def latest_prices(conn: sqlite3.Connection) -> pd.DataFrame:
    """Most recent price snapshot rows (all graders/grades) for every card."""
    return read_table(conn, """
        SELECT p.* FROM price_snapshots p
        JOIN (SELECT pokeinvest_id, MAX(snapshot_date) AS d
              FROM price_snapshots GROUP BY pokeinvest_id) m
          ON p.pokeinvest_id = m.pokeinvest_id AND p.snapshot_date = m.d
    """)
