# Test fixtures

* `search_testmon.json` is **hand-made** in the shape of an `/api/search` response.
  The cards ("Testmon ex #200" and two decoys) and every number are invented.
  No real API response is stored anywhere in this repo.
* `prices_pi_test.json`, `population_pi_test.json` and `sales_pi_test_psa*.json` are
  **hand-made**. Their field names follow the PokeInvest docs / OpenAPI spec
  (https://www.pokeinvest.io/openapi.json), but every number is invented so the
  tests can check results by hand. "Testmon ex" is not a real card.
* `tcgcsv_products_testset.json` is **hand-made** in the shape of a TCGCSV
  `/tcgplayer/3/{groupId}/products` response (https://tcgcsv.com). Every product
  ("Testmon", "Fakeachu ex", ...) is invented. It covers the cases the catalog
  parser must handle: sealed product, a code card, ball-pattern variants sharing
  a number, two cards sharing "15" but printed 15/102 and 15/82, and a
  Trainer Gallery number.
