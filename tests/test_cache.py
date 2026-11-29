"""Cache freshness logic: when a saved response may be reused instead of spending a call."""

from datetime import date

from psa_premium.cache import ResponseCache, make_key


def test_make_key_is_stable_and_filesystem_safe():
    a = make_key("pi_1", grade="PSA 10", days=180)
    b = make_key("pi_1", days=180, grade="PSA 10")      # param order must not matter
    assert a == b == "pi_1__days-180__grade-PSA-10"
    assert " " not in a and "/" not in a


def test_fresh_boundary(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put("prices", "pi_1", {"v": 1}, date(2026, 11, 1))
    # Age 0..7 days is fresh with a 7-day window; age 8 is stale.
    assert cache.get_fresh("prices", "pi_1", 7, date(2026, 11, 1)) is not None
    assert cache.get_fresh("prices", "pi_1", 7, date(2026, 11, 8)) is not None
    assert cache.get_fresh("prices", "pi_1", 7, date(2026, 11, 9)) is None


def test_latest_file_wins(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put("prices", "pi_1", {"v": "old"}, date(2026, 10, 1))
    cache.put("prices", "pi_1", {"v": "new"}, date(2026, 11, 1))
    hit = cache.latest("prices", "pi_1")
    assert hit.payload == {"v": "new"} and hit.fetched_on == date(2026, 11, 1)


def test_key_prefix_does_not_collide(tmp_path):
    # Globbing "pi_1_*" would also match "pi_12_..."; the cache must not confuse them.
    cache = ResponseCache(tmp_path)
    cache.put("prices", "pi_12", {"card": 12}, date(2026, 11, 1))
    assert cache.latest("prices", "pi_1") is None


def test_missing_endpoint_folder(tmp_path):
    assert ResponseCache(tmp_path).get_fresh("sales", "pi_1", 7, date(2026, 11, 1)) is None
