# Empirical inputs

Both files preserve the staged CSV bytes, including headers and order. Row counts exclude headers. These are the local snapshots available 2026-12-31. The staged files do not identify a download timestamp or upstream revision.

| File | Source and vintage | Rows × columns | SHA-256 of committed bytes |
|---|---|---:|---|
| sipp1991_401k.csv | /tmp/sota-data/sipp1991_401k.csv, US Survey of Income and Program Participation, 1991 401(k) analysis sample, [401K data description](https://rdrr.io/cran/hdm/man/pension.html) | 9,915 × 14 | d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4 |
| ff49_daily_2000_2026.csv.gz | /tmp/sota-data/ff49_daily_2000_2026.csv, [Kenneth French Data Library, 49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), 2000-01-03 through 2026-10-30 | 6,748 × 50 | 795ce7d8d97ddba3a6faa6c220104e5f49978e9eca2fe123ffa9cc6d60870beb |

The second file is gzip compressed. Decompressed SHA-256 is b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951. The first field is YYYYMMDD, followed by 49 decimal returns. The benchmark pairs consecutive trading dates within each industry, converts lagged decimal returns to exact integer basis points after checking the precision, and uses the weekday of the response date (Monday 0). No missing values, padding or resampled observations enter either timed workload.
