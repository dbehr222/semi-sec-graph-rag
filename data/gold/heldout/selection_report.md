# Held-out evaluation set: selection report

- Seed: `20261124` (`random.Random(seed)`; used for tie-breaks and the boilerplate pick)
- Generated: 2026-11-24 by `extract/make_heldout_sample.py`
- Excluded: every chunk_id in `data/pilot_sample.txt` and `data/gold/pilot_gold.jsonl` (30 ids)
- Total chunks: **15** (12 base + 3 extra)

## Chunks per company

- MU (FY2026): 4 chunks (4 base, 0 extra)
- NXPI (FY2025): 5 chunks (4 base, 1 extra)
- AVGO (FY2025): 6 chunks (4 base, 2 extra)

## Coverage

- Customer revenue percentage: covered by base chunks abd05590, 93143fac
- NXPI: 3 chunks from 10-K/2025/Item1 (limit is 2) — the officer listing is only found in Item 1, so there was no alternative.

## Chosen chunks

| # | chunk_id | ticker | section path | tokens | why |
|---|---|---|---|---|---|
| 1 | `5128774f56b42697` | MU | 10-K/2026/Item1 | 746 | (a) Item 1 naming outside parties: 26 hits (customer×13, competitors×8, distributor×3, compete×2) |
| 2 | `46e3aed8c70d210f` | MU | 10-K/2026/Item1 | 795 | (a) Item 1 naming outside parties: 13 hits (supplier×7, customer×5, compete×1) |
| 3 | `33624804a987f021` | MU | 10-K/2026/Item1A | 733 | (c) Item 1A near-empty boilerplate: 0 hits for both greps; topic terms: tax×1 |
| 4 | `b275cff9bbbc6866` | MU | 10-K/2026/Item1A | 729 | (b) Item 1A concentration/geopolitics: 13 hits (tariff×6, china×4, export×3) |
| 5 | `c0bf9b7a6e0cb1d5` | NXPI | 10-K/2025/Item1 | 710 | (a) Item 1 naming outside parties: 19 hits (customer×9, supplier×5, distributor×4, joint venture×1) |
| 6 | `abd05590601c8e79` | NXPI | 10-K/2025/Item1 | 675 | (a) Item 1 naming outside parties: 12 hits (customer×7, distributor×4, supplier×1) |
| 7 | `fadfc1dcd26164eb` | NXPI | 10-K/2025/Item1 | 771 | (extra, coverage) executive officer listing: 12 title mentions, 6 ages |
| 8 | `45a0ea54e61aa835` | NXPI | 10-K/2025/Item1A | 715 | (b) Item 1A concentration/geopolitics: 15 hits (tariff×8, china×4, export×2, taiwan×1) |
| 9 | `67dc504803ef85b0` | NXPI | 10-K/2025/Item1A | 614 | (c) Item 1A near-empty boilerplate: 0 hits for both greps; topic terms: tax×31 |
| 10 | `93143fac9d90e87f` | AVGO | 10-K/2025/Item1 | 787 | (a) Item 1 naming outside parties: 30 hits (customer×25, distributor×5) |
| 11 | `ab24f411497b5961` | AVGO | 10-K/2025/Item1 | 700 | (a) Item 1 naming outside parties: 17 hits (competitors×6, customer×5, supplier×3, compete×2, acquired×1) |
| 12 | `95761cf9c028001f` | AVGO | 10-K/2025/Item1A | 748 | (b) Item 1A concentration/geopolitics: 10 hits (tariff×6, export×2, china×1, taiwan×1) |
| 13 | `631c69fa0e2a40bb` | AVGO | 10-K/2025/Item1A | 723 | (c) Item 1A near-empty boilerplate: 0 hits for both greps; topic terms: tax×48 |
| 14 | `df1f2c1340391949` | AVGO | 10-K/2025/Item7 | 780 | (extra, rich filing) Item 7 naming outside parties: 21 hits (customer×15, distributor×6) |
| 15 | `6642c5b7764e4e01` | AVGO | 10-K/2025/Item7 | 797 | (extra, rich filing) Item 7 naming outside parties: 15 hits (customer×13, distributor×2) |
