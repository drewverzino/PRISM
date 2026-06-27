# PRISM Data Quality Audit — 2026-06-27

Data engineering + quality validation only — no backtest, no gating.


## 1. Integrity checks

- ✅ All integrity checks pass (OHLC invariants, date sanity / ms-µs guard, RV plausibility).

## 2. Coverage before → after (changed rows only)

| table | symbol | rows_base | rows_now | Δ | first_now | last_now | gaps>2d | stale_d |
|---|---|--:|--:|--:|---|---|--:|--:|
| addr_active | BTC | 0 | 6021 | +6021 | 2010-01-01 | 2026-06-26 | 0 | 1 |
| recession_prob | (market) | 88 | 6022 | +5934 | 2010-01-01 | 2026-06-27 | 0 | 0 |
| exchange_flow | BTC | 0 | 5543 | +5543 | 2011-04-24 | 2026-06-26 | 0 | 1 |
| addr_active | LTC | 0 | 5377 | +5377 | 2011-10-07 | 2026-06-26 | 0 | 1 |
| addr_active | XRP | 0 | 4925 | +4925 | 2013-01-01 | 2026-06-26 | 0 | 1 |
| nupl | LTC | 0 | 4835 | +4835 | 2013-04-01 | 2026-06-26 | 0 | 1 |
| mvrv | LTC | 0 | 4835 | +4835 | 2013-04-01 | 2026-06-26 | 0 | 1 |
| addr_active | DOGE | 0 | 4584 | +4584 | 2013-12-08 | 2026-06-26 | 0 | 1 |
| mvrv | DOGE | 0 | 4538 | +4538 | 2014-01-23 | 2026-06-26 | 0 | 1 |
| nupl | DOGE | 0 | 4538 | +4538 | 2014-01-23 | 2026-06-26 | 0 | 1 |
| nupl | XRP | 0 | 4334 | +4334 | 2014-08-15 | 2026-06-26 | 0 | 1 |
| mvrv | XRP | 0 | 4334 | +4334 | 2014-08-15 | 2026-06-26 | 0 | 1 |
| addr_active | ETH | 0 | 3985 | +3985 | 2015-07-30 | 2026-06-26 | 0 | 1 |
| exchange_flow | ETH | 0 | 3976 | +3976 | 2015-08-08 | 2026-06-26 | 0 | 1 |
| nupl | BCH | 0 | 3252 | +3252 | 2017-08-01 | 2026-06-26 | 0 | 1 |
| mvrv | BCH | 0 | 3252 | +3252 | 2017-08-01 | 2026-06-26 | 0 | 1 |
| addr_active | BCH | 0 | 3252 | +3252 | 2017-08-01 | 2026-06-26 | 0 | 1 |
| order_flow | BTC | 0 | 3236 | +3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| spread_estimate | BTC | 0 | 3236 | +3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| order_flow | ETH | 0 | 3236 | +3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| spread_estimate | ETH | 0 | 3236 | +3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| realized_vol | BTC | 0 | 3216 | +3216 | 2017-09-06 | 2026-06-26 | 0 | 1 |
| realized_vol | ETH | 0 | 3216 | +3216 | 2017-09-06 | 2026-06-26 | 0 | 1 |
| addr_active | LINK | 0 | 3206 | +3206 | 2017-09-16 | 2026-06-26 | 0 | 1 |
| addr_active | ADA | 0 | 3199 | +3199 | 2017-09-23 | 2026-06-26 | 0 | 1 |
| mvrv | LINK | 0 | 3193 | +3193 | 2017-09-29 | 2026-06-26 | 0 | 1 |
| nupl | LINK | 0 | 3193 | +3193 | 2017-09-29 | 2026-06-26 | 0 | 1 |
| nupl | ADA | 0 | 3130 | +3130 | 2017-12-01 | 2026-06-26 | 0 | 1 |
| mvrv | ADA | 0 | 3130 | +3130 | 2017-12-01 | 2026-06-26 | 0 | 1 |
| order_flow | LTC | 0 | 3118 | +3118 | 2017-12-13 | 2026-06-26 | 0 | 1 |
| spread_estimate | LTC | 0 | 3118 | +3118 | 2017-12-13 | 2026-06-26 | 0 | 1 |
| stablecoin_supply | (market) | 0 | 3099 | +3099 | 2018-01-01 | 2026-06-26 | 0 | 1 |
| realized_vol | LTC | 0 | 3098 | +3098 | 2018-01-02 | 2026-06-26 | 0 | 1 |
| spread_estimate | ADA | 0 | 2993 | +2993 | 2018-04-17 | 2026-06-26 | 0 | 1 |
| order_flow | ADA | 0 | 2993 | +2993 | 2018-04-17 | 2026-06-26 | 0 | 1 |
| order_flow | XRP | 0 | 2976 | +2976 | 2018-05-04 | 2026-06-26 | 0 | 1 |
| spread_estimate | XRP | 0 | 2976 | +2976 | 2018-05-04 | 2026-06-26 | 0 | 1 |
| realized_vol | ADA | 0 | 2973 | +2973 | 2018-05-07 | 2026-06-26 | 0 | 1 |
| realized_vol | XRP | 0 | 2956 | +2956 | 2018-05-24 | 2026-06-26 | 0 | 1 |
| order_flow | LINK | 0 | 2719 | +2719 | 2019-01-16 | 2026-06-26 | 0 | 1 |
| spread_estimate | LINK | 0 | 2719 | +2719 | 2019-01-16 | 2026-06-26 | 0 | 1 |
| realized_vol | LINK | 0 | 2699 | +2699 | 2019-02-05 | 2026-06-26 | 0 | 1 |
| crypto_macro | (market) | 0 | 2562 | +2562 | 2019-06-22 | 2026-06-26 | 0 | 1 |
| order_flow | DOGE | 0 | 2549 | +2549 | 2019-07-05 | 2026-06-26 | 0 | 1 |
| spread_estimate | DOGE | 0 | 2549 | +2549 | 2019-07-05 | 2026-06-26 | 0 | 1 |
| realized_vol | DOGE | 0 | 2529 | +2529 | 2019-07-25 | 2026-06-26 | 0 | 1 |
| order_flow | BCH | 0 | 2403 | +2403 | 2019-11-28 | 2026-06-26 | 0 | 1 |
| spread_estimate | BCH | 0 | 2403 | +2403 | 2019-11-28 | 2026-06-26 | 0 | 1 |
| realized_vol | BCH | 0 | 2383 | +2383 | 2019-12-18 | 2026-06-26 | 0 | 1 |
| perp_basis | ETH | 0 | 2343 | +2343 | 2020-01-01 | 2026-05-31 | 0 | 27 |
| perp_basis | BCH | 0 | 2343 | +2343 | 2020-01-01 | 2026-05-31 | 0 | 27 |
| perp_basis | BTC | 0 | 2343 | +2343 | 2020-01-01 | 2026-05-31 | 0 | 27 |
| perp_basis | XRP | 0 | 2333 | +2333 | 2020-01-06 | 2026-05-31 | 2 | 27 |
| perp_basis | LTC | 0 | 2330 | +2330 | 2020-01-09 | 2026-05-31 | 2 | 27 |
| perp_basis | LINK | 0 | 2327 | +2327 | 2020-01-17 | 2026-05-31 | 0 | 27 |
| perp_basis | ADA | 0 | 2313 | +2313 | 2020-01-31 | 2026-05-31 | 0 | 27 |
| tips_10y | (market) | 1860 | 4122 | +2262 | 2010-01-04 | 2026-06-25 | 859 | 2 |
| perp_basis | DOGE | 0 | 2152 | +2152 | 2020-07-10 | 2026-05-31 | 0 | 27 |
| order_flow | SOL | 0 | 2146 | +2146 | 2020-08-11 | 2026-06-26 | 0 | 1 |
| spread_estimate | SOL | 0 | 2146 | +2146 | 2020-08-11 | 2026-06-26 | 0 | 1 |
| spread_estimate | DOT | 0 | 2139 | +2139 | 2020-08-18 | 2026-06-26 | 0 | 1 |
| order_flow | DOT | 0 | 2139 | +2139 | 2020-08-18 | 2026-06-26 | 0 | 1 |
| realized_vol | SOL | 0 | 2126 | +2126 | 2020-08-31 | 2026-06-26 | 0 | 1 |
| order_flow | RUNE | 0 | 2122 | +2122 | 2020-09-04 | 2026-06-26 | 0 | 1 |
| spread_estimate | RUNE | 0 | 2122 | +2122 | 2020-09-04 | 2026-06-26 | 0 | 1 |
| realized_vol | DOT | 0 | 2119 | +2119 | 2020-09-07 | 2026-06-26 | 0 | 1 |
| addr_active | UNI | 0 | 2112 | +2112 | 2020-09-14 | 2026-06-26 | 0 | 1 |
| spread_estimate | UNI | 0 | 2109 | +2109 | 2020-09-17 | 2026-06-26 | 0 | 1 |
| perp_basis | DOT | 0 | 2109 | +2109 | 2020-08-22 | 2026-05-31 | 0 | 27 |
| order_flow | UNI | 0 | 2109 | +2109 | 2020-09-17 | 2026-06-26 | 0 | 1 |
| mvrv | UNI | 0 | 2108 | +2108 | 2020-09-18 | 2026-06-26 | 0 | 1 |
| nupl | UNI | 0 | 2108 | +2108 | 2020-09-18 | 2026-06-26 | 0 | 1 |
| spread_estimate | AVAX | 0 | 2104 | +2104 | 2020-09-22 | 2026-06-26 | 0 | 1 |
| order_flow | AVAX | 0 | 2104 | +2104 | 2020-09-22 | 2026-06-26 | 0 | 1 |
| realized_vol | RUNE | 0 | 2102 | +2102 | 2020-09-24 | 2026-06-26 | 0 | 1 |
| addr_active | AAVE | 0 | 2102 | +2102 | 2020-09-24 | 2026-06-26 | 0 | 1 |
| perp_basis | RUNE | 0 | 2096 | +2096 | 2020-09-04 | 2026-05-31 | 0 | 27 |
| realized_vol | UNI | 0 | 2089 | +2089 | 2020-10-07 | 2026-06-26 | 0 | 1 |
| nupl | AAVE | 0 | 2086 | +2086 | 2020-10-10 | 2026-06-26 | 0 | 1 |
| mvrv | AAVE | 0 | 2086 | +2086 | 2020-10-10 | 2026-06-26 | 0 | 1 |
| funding_rate | ADA | 252 | 2337 | +2085 | 2020-01-19 | 2026-06-12 | 0 | 15 |
| realized_vol | AVAX | 0 | 2084 | +2084 | 2020-10-12 | 2026-06-26 | 0 | 1 |
| order_flow | NEAR | 0 | 2082 | +2082 | 2020-10-14 | 2026-06-26 | 0 | 1 |
| perp_basis | UNI | 0 | 2082 | +2082 | 2020-09-18 | 2026-05-31 | 0 | 27 |
| spread_estimate | NEAR | 0 | 2082 | +2082 | 2020-10-14 | 2026-06-26 | 0 | 1 |
| order_flow | FIL | 0 | 2081 | +2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| perp_basis | SOL | 0 | 2081 | +2081 | 2020-09-14 | 2026-05-31 | 2 | 27 |
| order_flow | AAVE | 0 | 2081 | +2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| spread_estimate | AAVE | 0 | 2081 | +2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| spread_estimate | FIL | 0 | 2081 | +2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| perp_basis | AVAX | 0 | 2077 | +2077 | 2020-09-23 | 2026-05-31 | 0 | 27 |
| spread_estimate | INJ | 0 | 2075 | +2075 | 2020-10-21 | 2026-06-26 | 0 | 1 |
| order_flow | INJ | 0 | 2075 | +2075 | 2020-10-21 | 2026-06-26 | 0 | 1 |
| realized_vol | NEAR | 0 | 2062 | +2062 | 2020-11-03 | 2026-06-26 | 0 | 1 |
| realized_vol | AAVE | 0 | 2061 | +2061 | 2020-11-04 | 2026-06-26 | 0 | 1 |
| realized_vol | FIL | 0 | 2061 | +2061 | 2020-11-04 | 2026-06-26 | 0 | 1 |
| realized_vol | INJ | 0 | 2055 | +2055 | 2020-11-10 | 2026-06-26 | 0 | 1 |
| perp_basis | AAVE | 0 | 2054 | +2054 | 2020-10-16 | 2026-05-31 | 0 | 27 |
| perp_basis | NEAR | 0 | 2050 | +2050 | 2020-10-15 | 2026-05-31 | 2 | 27 |
| perp_basis | FIL | 0 | 2049 | +2049 | 2020-10-16 | 2026-05-31 | 2 | 27 |
| funding_rate | AVAX | 182 | 2090 | +1908 | 2020-09-22 | 2026-06-12 | 0 | 15 |
| addr_active | ICP | 0 | 1878 | +1878 | 2021-05-06 | 2026-06-26 | 0 | 1 |
| order_flow | ICP | 0 | 1873 | +1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| mvrv | ICP | 0 | 1873 | +1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| spread_estimate | ICP | 0 | 1873 | +1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| nupl | ICP | 0 | 1873 | +1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| realized_vol | ICP | 0 | 1853 | +1853 | 2021-05-31 | 2026-06-26 | 0 | 1 |
| perp_basis | ICP | 0 | 1821 | +1821 | 2021-05-11 | 2026-05-31 | 1 | 27 |
| perp_basis | INJ | 0 | 1384 | +1384 | 2022-08-17 | 2026-05-31 | 0 | 27 |
| open_interest | BTC | 976 | 2125 | +1149 | 2020-09-01 | 2026-06-26 | 0 | 1 |
| long_short_ratio | BTC | 976 | 2106 | +1130 | 2020-09-01 | 2026-06-26 | 1 | 1 |
| book_depth | BCH | 0 | 1122 | +1122 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | ETH | 0 | 1122 | +1122 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | ICP | 0 | 1122 | +1122 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | LINK | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | LTC | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | FIL | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | INJ | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | DOT | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | DOGE | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | BTC | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | AVAX | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | ADA | 0 | 1121 | +1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | NEAR | 0 | 1120 | +1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | RUNE | 0 | 1120 | +1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | XRP | 0 | 1120 | +1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | AAVE | 0 | 1120 | +1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | SOL | 0 | 1119 | +1119 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | UNI | 0 | 1096 | +1096 | 2023-06-01 | 2026-06-26 | 1 | 1 |
| addr_active | DOT | 0 | 739 | +739 | 2020-05-26 | 2022-06-03 | 0 | 1485 |
| commodity_prices | (market) | 1662 | 2384 | +722 | 2017-01-03 | 2026-06-26 | 494 | 1 |
| open_interest | XRP | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | UNI | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | SOL | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | RUNE | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | NEAR | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | LTC | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | AVAX | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | ADA | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | FIL | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | ETH | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | DOT | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | DOGE | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | AAVE | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | BCH | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | LINK | 976 | 1669 | +693 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| long_short_ratio | RUNE | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | LINK | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | LTC | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | NEAR | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | FIL | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | SOL | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | UNI | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | XRP | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | ETH | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | DOT | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | AAVE | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | DOGE | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | ADA | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | AVAX | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | BCH | 976 | 1650 | +674 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| nupl | DOT | 0 | 653 | +653 | 2020-08-20 | 2022-06-03 | 0 | 1485 |
| mvrv | DOT | 0 | 653 | +653 | 2020-08-20 | 2022-06-03 | 0 | 1485 |
| fear_greed | (market) | 2415 | 3065 | +650 | 2018-02-01 | 2026-06-27 | 1 | 0 |
| liquidations | ICP | 976 | 1622 | +646 | 2021-09-24 | 2026-06-27 | 1 | 0 |
| liquidations | RUNE | 976 | 1594 | +618 | 2022-02-09 | 2026-06-27 | 1 | 0 |
| liquidations | UNI | 976 | 1552 | +576 | 2022-03-25 | 2026-06-27 | 0 | 0 |
| liquidations | NEAR | 976 | 1545 | +569 | 2022-04-02 | 2026-06-27 | 0 | 0 |
| liquidations | AAVE | 976 | 1541 | +565 | 2022-04-02 | 2026-06-27 | 1 | 0 |
| liquidations | FIL | 976 | 1531 | +555 | 2022-04-17 | 2026-06-27 | 0 | 0 |
| liquidations | DOT | 976 | 1519 | +543 | 2022-05-01 | 2026-06-27 | 0 | 0 |
| liquidations | AVAX | 976 | 1516 | +540 | 2022-05-02 | 2026-06-27 | 0 | 0 |
| liquidations | SOL | 976 | 1505 | +529 | 2022-05-15 | 2026-06-27 | 0 | 0 |
| liquidations | LTC | 976 | 1504 | +528 | 2022-05-15 | 2026-06-27 | 0 | 0 |
| liquidations | BCH | 976 | 1504 | +528 | 2022-05-15 | 2026-06-27 | 0 | 0 |
| liquidations | DOGE | 976 | 1503 | +527 | 2022-05-17 | 2026-06-27 | 0 | 0 |
| liquidations | LINK | 976 | 1503 | +527 | 2022-05-17 | 2026-06-27 | 0 | 0 |
| liquidations | ADA | 976 | 1503 | +527 | 2022-05-17 | 2026-06-27 | 0 | 0 |
| liquidations | BTC | 976 | 1502 | +526 | 2022-05-18 | 2026-06-27 | 0 | 0 |
| liquidations | XRP | 976 | 1502 | +526 | 2022-05-18 | 2026-06-27 | 0 | 0 |
| liquidations | ETH | 976 | 1502 | +526 | 2022-05-18 | 2026-06-27 | 0 | 0 |
| funding_rate | RUNE | 1667 | 2108 | +441 | 2020-09-04 | 2026-06-12 | 0 | 15 |
| long_short_ratio | INJ | 976 | 1410 | +434 | 2022-08-17 | 2026-06-26 | 0 | 1 |
| open_interest | INJ | 976 | 1410 | +434 | 2022-08-17 | 2026-06-26 | 0 | 1 |
| liquidations | INJ | 976 | 1405 | +429 | 2022-08-17 | 2026-06-27 | 1 | 0 |
| open_interest | ICP | 976 | 1375 | +399 | 2021-12-23 | 2026-06-26 | 3 | 1 |
| long_short_ratio | ICP | 976 | 1373 | +397 | 2021-12-23 | 2026-06-26 | 3 | 1 |
| mvrv | BTC | 5653 | 5823 | +170 | 2010-07-18 | 2026-06-26 | 0 | 1 |
| nupl | BTC | 5653 | 5823 | +170 | 2010-07-18 | 2026-06-26 | 0 | 1 |
| funding_rate | SOL | 1972 | 2099 | +127 | 2020-09-13 | 2026-06-12 | 0 | 15 |
| funding_rate | LINK | 2231 | 2339 | +108 | 2020-01-17 | 2026-06-12 | 0 | 15 |
| funding_rate | AAVE | 1973 | 2066 | +93 | 2020-10-16 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | ETH | 3148 | 3236 | +88 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| funding_rate | UNI | 2025 | 2095 | +70 | 2020-09-17 | 2026-06-12 | 0 | 15 |
| funding_rate | XRP | 2290 | 2360 | +70 | 2019-12-27 | 2026-06-12 | 0 | 15 |
| funding_rate | BTC | 2329 | 2399 | +70 | 2019-11-18 | 2026-06-12 | 0 | 15 |
| funding_rate | DOGE | 2096 | 2166 | +70 | 2020-07-08 | 2026-06-12 | 0 | 15 |
| funding_rate | LTC | 2290 | 2360 | +70 | 2019-12-27 | 2026-06-12 | 0 | 15 |
| dvol | BTC | 1907 | 1922 | +15 | 2021-03-24 | 2026-06-27 | 0 | 0 |
| dvol | ETH | 1907 | 1922 | +15 | 2021-03-24 | 2026-06-27 | 0 | 0 |
| credit_spread | (market) | 786 | 798 | +12 | 2023-06-12 | 2026-06-25 | 147 | 2 |
| ohlcv_spot | DOT | 2133 | 2139 | +6 | 2020-08-18 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | UNI | 2104 | 2109 | +5 | 2020-09-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | AVAX | 2102 | 2106 | +4 | 2020-07-13 | 2026-06-26 | 1 | 1 |
| ohlcv_spot | ADA | 3148 | 3152 | +4 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | SOL | 2265 | 2269 | +4 | 2020-04-10 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | BCH | 3148 | 3152 | +4 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | BTC | 4297 | 4301 | +4 | 2014-09-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | DOGE | 3148 | 3152 | +4 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | FIL | 3114 | 3118 | +4 | 2017-12-13 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | ICP | 1870 | 1874 | +4 | 2021-05-10 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | INJ | 2071 | 2075 | +4 | 2020-10-21 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | LINK | 3148 | 3152 | +4 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | LTC | 4297 | 4301 | +4 | 2014-09-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | NEAR | 2078 | 2082 | +4 | 2020-10-14 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | RUNE | 2527 | 2531 | +4 | 2019-07-23 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | XRP | 3148 | 3152 | +4 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | AAVE | 2090 | 2094 | +4 | 2020-10-02 | 2026-06-26 | 0 | 1 |
| nupl | ETH | 3973 | 3976 | +3 | 2015-08-08 | 2026-06-26 | 0 | 1 |
| mvrv | ETH | 3973 | 3976 | +3 | 2015-08-08 | 2026-06-26 | 0 | 1 |
| google_trends | (market) | 261 | 263 | +2 | 2021-06-06 | 2026-06-14 | 262 | 13 |

## 3. Full current coverage (all tables)

> Note: `gaps>2d` is calibrated for 24/7 daily crypto series. For weekday-only macro (`vix`/`dxy`/`cme_basis`/`tips_10y`/`commodity_prices`) and weekly/monthly series (`google_trends`/`recession_prob`), high gap counts reflect the market calendar / sampling frequency — they are expected, not data defects.

| table | symbol | rows | first | last | gaps>2d | stale_d |
|---|---|--:|---|---|--:|--:|
| addr_active | AAVE | 2102 | 2020-09-24 | 2026-06-26 | 0 | 1 |
| addr_active | ADA | 3199 | 2017-09-23 | 2026-06-26 | 0 | 1 |
| addr_active | BCH | 3252 | 2017-08-01 | 2026-06-26 | 0 | 1 |
| addr_active | BTC | 6021 | 2010-01-01 | 2026-06-26 | 0 | 1 |
| addr_active | DOGE | 4584 | 2013-12-08 | 2026-06-26 | 0 | 1 |
| addr_active | DOT | 739 | 2020-05-26 | 2022-06-03 | 0 | 1485 |
| addr_active | ETH | 3985 | 2015-07-30 | 2026-06-26 | 0 | 1 |
| addr_active | ICP | 1878 | 2021-05-06 | 2026-06-26 | 0 | 1 |
| addr_active | LINK | 3206 | 2017-09-16 | 2026-06-26 | 0 | 1 |
| addr_active | LTC | 5377 | 2011-10-07 | 2026-06-26 | 0 | 1 |
| addr_active | UNI | 2112 | 2020-09-14 | 2026-06-26 | 0 | 1 |
| addr_active | XRP | 4925 | 2013-01-01 | 2026-06-26 | 0 | 1 |
| book_depth | AAVE | 1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | ADA | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | AVAX | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | BCH | 1122 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | BTC | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | DOGE | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | DOT | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | ETH | 1122 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | FIL | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | ICP | 1122 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | INJ | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | LINK | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | LTC | 1121 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | NEAR | 1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | RUNE | 1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | SOL | 1119 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| book_depth | UNI | 1096 | 2023-06-01 | 2026-06-26 | 1 | 1 |
| book_depth | XRP | 1120 | 2023-06-01 | 2026-06-26 | 0 | 1 |
| cme_basis | (market) | 2140 | 2017-12-18 | 2026-06-22 | 444 | 5 |
| commodity_prices | (market) | 2384 | 2017-01-03 | 2026-06-26 | 494 | 1 |
| credit_spread | (market) | 798 | 2023-06-12 | 2026-06-25 | 147 | 2 |
| crypto_macro | (market) | 2562 | 2019-06-22 | 2026-06-26 | 0 | 1 |
| dvol | BTC | 1922 | 2021-03-24 | 2026-06-27 | 0 | 0 |
| dvol | ETH | 1922 | 2021-03-24 | 2026-06-27 | 0 | 0 |
| dxy | (market) | 3135 | 2014-01-02 | 2026-06-22 | 651 | 5 |
| exchange_flow | BTC | 5543 | 2011-04-24 | 2026-06-26 | 0 | 1 |
| exchange_flow | ETH | 3976 | 2015-08-08 | 2026-06-26 | 0 | 1 |
| fear_greed | (market) | 3065 | 2018-02-01 | 2026-06-27 | 1 | 0 |
| funding_rate | AAVE | 2066 | 2020-10-16 | 2026-06-12 | 0 | 15 |
| funding_rate | ADA | 2337 | 2020-01-19 | 2026-06-12 | 0 | 15 |
| funding_rate | ALGO | 2379 | 2019-12-09 | 2026-06-13 | 0 | 14 |
| funding_rate | ATOM | 90 | 2026-03-16 | 2026-06-13 | 0 | 14 |
| funding_rate | AVAX | 2090 | 2020-09-22 | 2026-06-12 | 0 | 15 |
| funding_rate | BCH | 2360 | 2019-12-27 | 2026-06-12 | 0 | 15 |
| funding_rate | BTC | 2399 | 2019-11-18 | 2026-06-12 | 0 | 15 |
| funding_rate | DOGE | 2166 | 2020-07-08 | 2026-06-12 | 0 | 15 |
| funding_rate | DOT | 2157 | 2020-07-17 | 2026-06-12 | 0 | 15 |
| funding_rate | ETC | 90 | 2026-03-16 | 2026-06-13 | 0 | 14 |
| funding_rate | ETH | 2397 | 2019-11-20 | 2026-06-12 | 0 | 15 |
| funding_rate | FIL | 2079 | 2020-09-30 | 2026-06-12 | 1 | 15 |
| funding_rate | HBAR | 1902 | 2021-03-30 | 2026-06-13 | 0 | 14 |
| funding_rate | ICP | 1859 | 2021-05-11 | 2026-06-12 | 0 | 15 |
| funding_rate | INJ | 1537 | 2022-03-29 | 2026-06-12 | 0 | 15 |
| funding_rate | LINK | 2339 | 2020-01-17 | 2026-06-12 | 0 | 15 |
| funding_rate | LTC | 2360 | 2019-12-27 | 2026-06-12 | 0 | 15 |
| funding_rate | NEAR | 2068 | 2020-10-14 | 2026-06-12 | 0 | 15 |
| funding_rate | RUNE | 2108 | 2020-09-04 | 2026-06-12 | 0 | 15 |
| funding_rate | SOL | 2099 | 2020-09-13 | 2026-06-12 | 0 | 15 |
| funding_rate | TRX | 2361 | 2019-12-27 | 2026-06-13 | 0 | 14 |
| funding_rate | UNI | 2095 | 2020-09-17 | 2026-06-12 | 0 | 15 |
| funding_rate | XLM | 90 | 2026-03-16 | 2026-06-13 | 0 | 14 |
| funding_rate | XRP | 2360 | 2019-12-27 | 2026-06-12 | 0 | 15 |
| funding_rate | XTZ | 90 | 2026-03-16 | 2026-06-13 | 0 | 14 |
| google_trends | (market) | 263 | 2021-06-06 | 2026-06-14 | 262 | 13 |
| kraken_funding_rate | (empty) | 0 | nan | nan | 0 | 0 |
| kraken_ohlcv | (empty) | 0 | nan | nan | 0 | 0 |
| leverage_ratio | (empty) | 0 | nan | nan | 0 | 0 |
| liquidations | AAVE | 1541 | 2022-04-02 | 2026-06-27 | 1 | 0 |
| liquidations | ADA | 1503 | 2022-05-17 | 2026-06-27 | 0 | 0 |
| liquidations | ALGO | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| liquidations | ATOM | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| liquidations | AVAX | 1516 | 2022-05-02 | 2026-06-27 | 0 | 0 |
| liquidations | BCH | 1504 | 2022-05-15 | 2026-06-27 | 0 | 0 |
| liquidations | BTC | 1502 | 2022-05-18 | 2026-06-27 | 0 | 0 |
| liquidations | DOGE | 1503 | 2022-05-17 | 2026-06-27 | 0 | 0 |
| liquidations | DOT | 1519 | 2022-05-01 | 2026-06-27 | 0 | 0 |
| liquidations | ETC | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| liquidations | ETH | 1502 | 2022-05-18 | 2026-06-27 | 0 | 0 |
| liquidations | FIL | 1531 | 2022-04-17 | 2026-06-27 | 0 | 0 |
| liquidations | HBAR | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| liquidations | ICP | 1622 | 2021-09-24 | 2026-06-27 | 1 | 0 |
| liquidations | INJ | 1405 | 2022-08-17 | 2026-06-27 | 1 | 0 |
| liquidations | LINK | 1503 | 2022-05-17 | 2026-06-27 | 0 | 0 |
| liquidations | LTC | 1504 | 2022-05-15 | 2026-06-27 | 0 | 0 |
| liquidations | NEAR | 1545 | 2022-04-02 | 2026-06-27 | 0 | 0 |
| liquidations | RUNE | 1594 | 2022-02-09 | 2026-06-27 | 1 | 0 |
| liquidations | SOL | 1505 | 2022-05-15 | 2026-06-27 | 0 | 0 |
| liquidations | TRX | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| liquidations | UNI | 1552 | 2022-03-25 | 2026-06-27 | 0 | 0 |
| liquidations | XLM | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| liquidations | XRP | 1502 | 2022-05-18 | 2026-06-27 | 0 | 0 |
| liquidations | XTZ | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | AAVE | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | ADA | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | ALGO | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | ATOM | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | AVAX | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | BCH | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | BTC | 2106 | 2020-09-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | DOGE | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | DOT | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | ETC | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | ETH | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | FIL | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | HBAR | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | ICP | 1373 | 2021-12-23 | 2026-06-26 | 3 | 1 |
| long_short_ratio | INJ | 1410 | 2022-08-17 | 2026-06-26 | 0 | 1 |
| long_short_ratio | LINK | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | LTC | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | NEAR | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | RUNE | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | SOL | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | TRX | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | UNI | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | XLM | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| long_short_ratio | XRP | 1650 | 2021-12-01 | 2026-06-26 | 1 | 1 |
| long_short_ratio | XTZ | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| mvrv | AAVE | 2086 | 2020-10-10 | 2026-06-26 | 0 | 1 |
| mvrv | ADA | 3130 | 2017-12-01 | 2026-06-26 | 0 | 1 |
| mvrv | BCH | 3252 | 2017-08-01 | 2026-06-26 | 0 | 1 |
| mvrv | BTC | 5823 | 2010-07-18 | 2026-06-26 | 0 | 1 |
| mvrv | DOGE | 4538 | 2014-01-23 | 2026-06-26 | 0 | 1 |
| mvrv | DOT | 653 | 2020-08-20 | 2022-06-03 | 0 | 1485 |
| mvrv | ETH | 3976 | 2015-08-08 | 2026-06-26 | 0 | 1 |
| mvrv | ICP | 1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| mvrv | LINK | 3193 | 2017-09-29 | 2026-06-26 | 0 | 1 |
| mvrv | LTC | 4835 | 2013-04-01 | 2026-06-26 | 0 | 1 |
| mvrv | UNI | 2108 | 2020-09-18 | 2026-06-26 | 0 | 1 |
| mvrv | XRP | 4334 | 2014-08-15 | 2026-06-26 | 0 | 1 |
| nupl | AAVE | 2086 | 2020-10-10 | 2026-06-26 | 0 | 1 |
| nupl | ADA | 3130 | 2017-12-01 | 2026-06-26 | 0 | 1 |
| nupl | BCH | 3252 | 2017-08-01 | 2026-06-26 | 0 | 1 |
| nupl | BTC | 5823 | 2010-07-18 | 2026-06-26 | 0 | 1 |
| nupl | DOGE | 4538 | 2014-01-23 | 2026-06-26 | 0 | 1 |
| nupl | DOT | 653 | 2020-08-20 | 2022-06-03 | 0 | 1485 |
| nupl | ETH | 3976 | 2015-08-08 | 2026-06-26 | 0 | 1 |
| nupl | ICP | 1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| nupl | LINK | 3193 | 2017-09-29 | 2026-06-26 | 0 | 1 |
| nupl | LTC | 4835 | 2013-04-01 | 2026-06-26 | 0 | 1 |
| nupl | UNI | 2108 | 2020-09-18 | 2026-06-26 | 0 | 1 |
| nupl | XRP | 4334 | 2014-08-15 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | AAVE | 2094 | 2020-10-02 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | ADA | 3152 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | ALGO | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | ATOM | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | AVAX | 2106 | 2020-07-13 | 2026-06-26 | 1 | 1 |
| ohlcv_spot | BCH | 3152 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | BTC | 4301 | 2014-09-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | DOGE | 3152 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | DOT | 2139 | 2020-08-18 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | ETC | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | ETH | 3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | FIL | 3118 | 2017-12-13 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | HBAR | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | ICP | 1874 | 2021-05-10 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | INJ | 2075 | 2020-10-21 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | LINK | 3152 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | LTC | 4301 | 2014-09-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | NEAR | 2082 | 2020-10-14 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | RUNE | 2531 | 2019-07-23 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | SOL | 2269 | 2020-04-10 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | TRX | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | UNI | 2109 | 2020-09-17 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | XLM | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| ohlcv_spot | XRP | 3152 | 2017-11-09 | 2026-06-26 | 0 | 1 |
| ohlcv_spot | XTZ | 2416 | 2019-11-01 | 2026-06-12 | 0 | 15 |
| open_interest | AAVE | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | ADA | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | ALGO | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| open_interest | ATOM | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| open_interest | AVAX | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | BCH | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | BTC | 2125 | 2020-09-01 | 2026-06-26 | 0 | 1 |
| open_interest | DOGE | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | DOT | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | ETC | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| open_interest | ETH | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | FIL | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | HBAR | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| open_interest | ICP | 1375 | 2021-12-23 | 2026-06-26 | 3 | 1 |
| open_interest | INJ | 1410 | 2022-08-17 | 2026-06-26 | 0 | 1 |
| open_interest | LINK | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | LTC | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | NEAR | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | RUNE | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | SOL | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | TRX | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| open_interest | UNI | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | XLM | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| open_interest | XRP | 1669 | 2021-12-01 | 2026-06-26 | 0 | 1 |
| open_interest | XTZ | 977 | 2023-10-11 | 2026-06-13 | 0 | 14 |
| options_chain | (empty) | 0 | nan | nan | 0 | 0 |
| order_flow | AAVE | 2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| order_flow | ADA | 2993 | 2018-04-17 | 2026-06-26 | 0 | 1 |
| order_flow | AVAX | 2104 | 2020-09-22 | 2026-06-26 | 0 | 1 |
| order_flow | BCH | 2403 | 2019-11-28 | 2026-06-26 | 0 | 1 |
| order_flow | BTC | 3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| order_flow | DOGE | 2549 | 2019-07-05 | 2026-06-26 | 0 | 1 |
| order_flow | DOT | 2139 | 2020-08-18 | 2026-06-26 | 0 | 1 |
| order_flow | ETH | 3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| order_flow | FIL | 2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| order_flow | ICP | 1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| order_flow | INJ | 2075 | 2020-10-21 | 2026-06-26 | 0 | 1 |
| order_flow | LINK | 2719 | 2019-01-16 | 2026-06-26 | 0 | 1 |
| order_flow | LTC | 3118 | 2017-12-13 | 2026-06-26 | 0 | 1 |
| order_flow | NEAR | 2082 | 2020-10-14 | 2026-06-26 | 0 | 1 |
| order_flow | RUNE | 2122 | 2020-09-04 | 2026-06-26 | 0 | 1 |
| order_flow | SOL | 2146 | 2020-08-11 | 2026-06-26 | 0 | 1 |
| order_flow | UNI | 2109 | 2020-09-17 | 2026-06-26 | 0 | 1 |
| order_flow | XRP | 2976 | 2018-05-04 | 2026-06-26 | 0 | 1 |
| perp_basis | AAVE | 2054 | 2020-10-16 | 2026-05-31 | 0 | 27 |
| perp_basis | ADA | 2313 | 2020-01-31 | 2026-05-31 | 0 | 27 |
| perp_basis | AVAX | 2077 | 2020-09-23 | 2026-05-31 | 0 | 27 |
| perp_basis | BCH | 2343 | 2020-01-01 | 2026-05-31 | 0 | 27 |
| perp_basis | BTC | 2343 | 2020-01-01 | 2026-05-31 | 0 | 27 |
| perp_basis | DOGE | 2152 | 2020-07-10 | 2026-05-31 | 0 | 27 |
| perp_basis | DOT | 2109 | 2020-08-22 | 2026-05-31 | 0 | 27 |
| perp_basis | ETH | 2343 | 2020-01-01 | 2026-05-31 | 0 | 27 |
| perp_basis | FIL | 2049 | 2020-10-16 | 2026-05-31 | 2 | 27 |
| perp_basis | ICP | 1821 | 2021-05-11 | 2026-05-31 | 1 | 27 |
| perp_basis | INJ | 1384 | 2022-08-17 | 2026-05-31 | 0 | 27 |
| perp_basis | LINK | 2327 | 2020-01-17 | 2026-05-31 | 0 | 27 |
| perp_basis | LTC | 2330 | 2020-01-09 | 2026-05-31 | 2 | 27 |
| perp_basis | NEAR | 2050 | 2020-10-15 | 2026-05-31 | 2 | 27 |
| perp_basis | RUNE | 2096 | 2020-09-04 | 2026-05-31 | 0 | 27 |
| perp_basis | SOL | 2081 | 2020-09-14 | 2026-05-31 | 2 | 27 |
| perp_basis | UNI | 2082 | 2020-09-18 | 2026-05-31 | 0 | 27 |
| perp_basis | XRP | 2333 | 2020-01-06 | 2026-05-31 | 2 | 27 |
| realized_vol | AAVE | 2061 | 2020-11-04 | 2026-06-26 | 0 | 1 |
| realized_vol | ADA | 2973 | 2018-05-07 | 2026-06-26 | 0 | 1 |
| realized_vol | AVAX | 2084 | 2020-10-12 | 2026-06-26 | 0 | 1 |
| realized_vol | BCH | 2383 | 2019-12-18 | 2026-06-26 | 0 | 1 |
| realized_vol | BTC | 3216 | 2017-09-06 | 2026-06-26 | 0 | 1 |
| realized_vol | DOGE | 2529 | 2019-07-25 | 2026-06-26 | 0 | 1 |
| realized_vol | DOT | 2119 | 2020-09-07 | 2026-06-26 | 0 | 1 |
| realized_vol | ETH | 3216 | 2017-09-06 | 2026-06-26 | 0 | 1 |
| realized_vol | FIL | 2061 | 2020-11-04 | 2026-06-26 | 0 | 1 |
| realized_vol | ICP | 1853 | 2021-05-31 | 2026-06-26 | 0 | 1 |
| realized_vol | INJ | 2055 | 2020-11-10 | 2026-06-26 | 0 | 1 |
| realized_vol | LINK | 2699 | 2019-02-05 | 2026-06-26 | 0 | 1 |
| realized_vol | LTC | 3098 | 2018-01-02 | 2026-06-26 | 0 | 1 |
| realized_vol | NEAR | 2062 | 2020-11-03 | 2026-06-26 | 0 | 1 |
| realized_vol | RUNE | 2102 | 2020-09-24 | 2026-06-26 | 0 | 1 |
| realized_vol | SOL | 2126 | 2020-08-31 | 2026-06-26 | 0 | 1 |
| realized_vol | UNI | 2089 | 2020-10-07 | 2026-06-26 | 0 | 1 |
| realized_vol | XRP | 2956 | 2018-05-24 | 2026-06-26 | 0 | 1 |
| recession_prob | (market) | 6022 | 2010-01-01 | 2026-06-27 | 0 | 0 |
| spread_estimate | AAVE | 2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| spread_estimate | ADA | 2993 | 2018-04-17 | 2026-06-26 | 0 | 1 |
| spread_estimate | AVAX | 2104 | 2020-09-22 | 2026-06-26 | 0 | 1 |
| spread_estimate | BCH | 2403 | 2019-11-28 | 2026-06-26 | 0 | 1 |
| spread_estimate | BTC | 3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| spread_estimate | DOGE | 2549 | 2019-07-05 | 2026-06-26 | 0 | 1 |
| spread_estimate | DOT | 2139 | 2020-08-18 | 2026-06-26 | 0 | 1 |
| spread_estimate | ETH | 3236 | 2017-08-17 | 2026-06-26 | 0 | 1 |
| spread_estimate | FIL | 2081 | 2020-10-15 | 2026-06-26 | 0 | 1 |
| spread_estimate | ICP | 1873 | 2021-05-11 | 2026-06-26 | 0 | 1 |
| spread_estimate | INJ | 2075 | 2020-10-21 | 2026-06-26 | 0 | 1 |
| spread_estimate | LINK | 2719 | 2019-01-16 | 2026-06-26 | 0 | 1 |
| spread_estimate | LTC | 3118 | 2017-12-13 | 2026-06-26 | 0 | 1 |
| spread_estimate | NEAR | 2082 | 2020-10-14 | 2026-06-26 | 0 | 1 |
| spread_estimate | RUNE | 2122 | 2020-09-04 | 2026-06-26 | 0 | 1 |
| spread_estimate | SOL | 2146 | 2020-08-11 | 2026-06-26 | 0 | 1 |
| spread_estimate | UNI | 2109 | 2020-09-17 | 2026-06-26 | 0 | 1 |
| spread_estimate | XRP | 2976 | 2018-05-04 | 2026-06-26 | 0 | 1 |
| stablecoin_supply | (market) | 3099 | 2018-01-01 | 2026-06-26 | 0 | 1 |
| tips_10y | (market) | 4122 | 2010-01-04 | 2026-06-25 | 859 | 2 |
| vix | (market) | 3136 | 2014-01-02 | 2026-06-22 | 651 | 5 |

## 4. Spot reconciliation — Binance global (now) vs yfinance (baseline)

Daily-close abs % difference over the overlap window. Small = sources agree.

| symbol | overlap_days | median_abs_% | p95_abs_% | max_abs_% |
|---|--:|--:|--:|--:|
| BTC | 4297 | 0.0493 | 1.0207 | 9.5189 |
| ETH | 3148 | 0.0946 | 1.2148 | 10.9881 |
| SOL | 2265 | 0.0857 | 0.4328 | 5.164 |
| AVAX | 2102 | 0.095 | 0.4481 | 14.1671 |
| LINK | 3148 | 0.0986 | 0.8149 | 6.1425 |
| XRP | 3148 | 0.1103 | 0.9805 | 3.4543 |
| DOT | 2133 | 0.0884 | 0.4174 | 16.4494 |
| DOGE | 3148 | 0.0737 | 1.0776 | 14.444 |
| LTC | 4297 | 0.0676 | 1.0274 | 12.0812 |
| ADA | 3148 | 0.1155 | 1.0365 | 4.9016 |
| BCH | 3148 | 0.0624 | 0.4945 | 10.6737 |
| UNI | 2104 | 0.1031 | 0.4997 | 9.2347 |
| NEAR | 2078 | 0.1006 | 0.4512 | 5.0517 |
| RUNE | 2527 | 0.0779 | 0.461 | 12.6887 |
| ICP | 1870 | 0.0909 | 0.4007 | 5.6682 |
| AAVE | 2090 | 0.0973 | 0.5487 | 5.1696 |
| FIL | 3114 | 0.0411 | 0.3252 | 10.4785 |
| INJ | 2071 | 0.1036 | 0.464 | 10.3928 |

## 5. Third QC leg — Binance.US vs Binance global (Jan-2024 sample)

| symbol | US available | overlap_days | median_abs_% | max_abs_% |
|---|---|--:|--:|--:|
| BTC | True | 31 | 0.0511 | 0.4081 |
| ETH | True | 31 | 0.0569 | 0.5145 |
| SOL | True | 31 | 0.1273 | 0.7609 |
| AVAX | True | 31 | 0.1404 | 1.1644 |
| LINK | True | 31 | 0.108 | 0.3497 |

## 6. Honest status — what is dense, what remains sparse

**Fixed / now dense:**
- Spot OHLCV: clean 5m-derived daily bars from Binance global for all 18 (deep history).
- Realized volatility: new 5m realized-variance estimator (`realized_vol`).
- Funding: deep history (majors 2020-01) — AVAX/ADA holes (was 2025-10) filled.
- Open interest + long/short: floor extended (~2021-12 / BTC 2020-09) from the prior 2023-10.
- On-chain: MVRV/NUPL expanded from 2 to 12 assets (11 with live data); active addresses + BTC/ETH exchange flows added.
- Spot/OI/RV freshness: trailing daily files close the monthly-archive lag — current to ~yesterday.
- Liquidations: deepened from Gate's 2023-10 floor to ~2022-05 (ICP 2021-09) via Coinalyze cross-exchange AGGREGATED data, all 18 assets.
- Macro: FRED `tips_10y` and `recession_prob` deepened to 2010 (API key now set).
- Microstructure/derived (data layer, not wired to books): `order_flow` (taker imbalance/CVD), `perp_basis`, `stablecoin_supply` (2018+), `crypto_macro` (BTC mcap + within-universe dominance + ETH/BTC), `book_depth` (order-book imbalance, 2023-06+), `spread_estimate` (Corwin-Schultz + Abdi-Ranaldo from 5m bars).

**Cost-modeling note (real-L1 validation):** Free tick-level L1 (bookTicker) is futures-only, 2023-05..2024-03, then discontinued. A real-L1 sample shows BTC/ETH *quoted* spreads are ~0.03-0.06 bps (negligible). The OHLC spread estimators give 1-10 bps and OVERSTATE the quoted spread ~50x for majors — they are an effective-friction/impact proxy (right magnitude + cross-sectional ordering), NOT a quoted-spread measurement. Real trading cost for liquid crypto is fee+slippage dominated (the existing COST_BPS basis).

**Remaining sparse / not free-fillable (documented, NOT faked):**
- `leverage_ratio`: empty — CoinGlass key is configured but its plan tier returns 'Upgrade plan' on the historical endpoints; needs a CoinGlass plan upgrade.
- On-chain coverage is effectively 11/18 — CoinMetrics community omits sol/avax/near/rune/fil/inj; DOT returns data but is FROZEN at 2022-06 (community series discontinued), so it is unusable for current signals.
- `options_chain`: empty — free historical options IV/skew not obtainable; paid (Laevitas) deferred.
- `credit_spread` (BAMLH0A0HYM2): capped at ~3yr (2023-06+) by ICE-BofA's FRED redistribution licensing — confirmed via direct API probe, not fixable from FRED.
- Liquidations have no pre-2021/2022 history anywhere free — the derivatives-liquidation datasets industry-wide do not extend earlier.
- `kraken_ohlcv`/`kraken_funding_rate`: empty — Phase-2 venue tables, outside the signal-data remediation.
