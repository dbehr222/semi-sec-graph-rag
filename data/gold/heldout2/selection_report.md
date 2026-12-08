# Held-out evaluation set #2: selection report

- Seed: `20261125` (tie-breaks only). Generated 2026-11-25 by `extract/make_heldout2_sample.py`
- Excluded 45 chunk ids: pilot sample, pilot gold, held-out set #1 (sample and gold)
- Prompt/pipeline fingerprints were written to `FROZEN.txt` before selection.
- Total chunks: **15**

## Chunks per company

- AVGO (FY2025): 4 chunks (customers, risk list, supplier/foundry)
- MRVL (FY2026): 4 chunks (customers, risk list, supplier/foundry)
- ALAB (FY2025): 4 chunks (customers, risk list, supplier/foundry)
- CRUS (FY2026): 2 chunks (named customers)
- SWKS (FY2026): 1 chunks (named customers)

## Coverage

- 5 of 15 chunks name at least one foundry, OSAT or supplier from the watch list.
- AVGO named foundry/OSAT parties in chosen chunks: Advanced Semiconductor Engineering, Amkor, Foxconn, Siliconware, TSMC, Taiwan Semiconductor
- Chunks that name a customer company: 3 (545ec5f4, 11d428c5, 87959bdb chosen for it)

## Chosen chunks

| # | chunk_id | ticker | section path | tokens | why |
|---|---|---|---|---|---|
| 1 | `dd9922e3be3bc7f3` | AVGO | 10-K/2025/Item1A | 590 | (C) names customers/distributors: 14 hits (distributor×11, end customers×2, accounted for×1) |
| 2 | `a454873c6e17e088` | AVGO | 10-K/2025/Item1A | 629 | (R) Item 1A bulleted risk lists: 33 bullets/semicolon items |
| 3 | `8fd03c15881862d6` | AVGO | 10-K/2025/Item1 | 708 | (S) supplier/foundry: 6 named parties (tsmc×2, taiwan semiconductor×1, advanced semiconductor engineering×1, foxconn×1, amkor×1); 13 supply terms (supplier×4, outsourc×3, foundr×2) |
| 4 | `e229c3d547bc2973` | AVGO | 10-K/2025/Item1A | 794 | (S) supplier/foundry: 1 named parties (tsmc×4); 11 supply terms (wafer×6, outsourc×2, foundr×2) |
| 5 | `19f9f3e1bf59f2d5` | MRVL | 10-K/2026/Item1A | 694 | (C) names customers/distributors: 11 hits (distributor×3, key customers×2, direct customers×2, largest customers×2, significant customers×2) |
| 6 | `095a55de061d5e5e` | MRVL | 10-K/2026/Item1A | 733 | (R) Item 1A bulleted risk lists: 33 bullets/semicolon items |
| 7 | `b364f0c4edab6594` | MRVL | 10-K/2026/Item1A | 731 | (S) supplier/foundry: 0 named parties (none); 27 supply terms (foundr×11, manufacturing partner×7, supplier×4) |
| 8 | `c705663b3169b5e2` | MRVL | 10-K/2026/Item1A | 499 | (S) supplier/foundry: 1 named parties (micron×1); 3 supply terms (supplier×3) |
| 9 | `8388fa745037636f` | ALAB | 10-K/2025/Item1 | 728 | (C) names customers/distributors: 24 hits (end customers×9, distributor×6, hyperscal×4, oems×3, customers include×1) |
| 10 | `ac9a3537d005b061` | ALAB | 10-K/2025/Item1A | 800 | (R) Item 1A bulleted risk lists: 44 bullets/semicolon items |
| 11 | `d4e5700a90703acb` | ALAB | 10-K/2025/Item1 | 702 | (S) supplier/foundry: 3 named parties (tsmc×1, advanced semiconductor engineering×1, amkor×1); 6 supply terms (supplier×2, testing×2, manufacturing partner×1) |
| 12 | `f096969ecf3f3df2` | ALAB | 10-K/2025/Item1A | 464 | (S) supplier/foundry: 3 named parties (tsmc×3, advanced semiconductor engineering×1, amkor×1); 13 supply terms (third-party manufactur×6, outsourc×2, manufacturing partner×2) |
| 13 | `545ec5f438cce4be` | CRUS | 10-K/2026/Item1 | 779 | (N) names customers: ['Apple']; cue terms ×10 |
| 14 | `11d428c57328b1ce` | CRUS | 10-K/2026/Item1A | 613 | (N) names customers: ['Apple']; cue terms ×18 |
| 15 | `87959bdb711a08dc` | SWKS | 10-K/2026/Item1 | 625 | (N) names customers: ['Apple']; cue terms ×4 |
