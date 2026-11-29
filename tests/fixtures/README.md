# Test fixtures

* `search_umbreon.json` is a real `/api/search` response (keyless endpoint), saved
  by `build_universe.py`. Prices by PokeInvest (https://www.pokeinvest.io).
* `prices_pi_test.json`, `population_pi_test.json` and `sales_pi_test_psa*.json` are
  **hand-made**. Their field names follow the PokeInvest docs / OpenAPI spec
  (https://www.pokeinvest.io/openapi.json), but every number is invented so the
  tests can check results by hand. "Testmon ex" is not a real card.
