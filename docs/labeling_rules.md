# Labeling rules

One set of rules for every gold set (`data/gold/pilot_gold.jsonl`, `data/gold/heldout/`, `data/gold/heldout2/`),
for adjudication, and for the extraction prompt (v7 and later). If a rule changes, change it here first, then the
gold, then the prompt, and record why in the decision log at the bottom.

## Geography
- `OPERATES_IN` targets are **countries only**. Regions (Asia, Europe, North America, EMEA, Asia Pacific) and
  sub-national places (states, cities, sites) are not labeled; an extracted edge to one is a model error.
  Reason: a question like "who manufactures in Taiwan?" needs country nodes, and regions overlap with them.
- Normalization (done in code, `extract/geo.py`): England/Scotland/Wales/Great Britain -> United Kingdom,
  US states and cities -> United States, Korea -> South Korea, Hong Kong/Macau -> China.
- v7 and later also drop region edges in code, so the rule does not depend on the model.

## Risks (`EXPOSED_TO_RISK`)
- Labeled: a complete sentence, a risk-factor heading, or a complete-sentence bullet (for example each bullet of a
  risk-factor summary) that says the risk applies to the filer.
- Not labeled: an item inside an inline list of four or more different hazards; a bullet that is only a noun phrase or a
  fragment completing a lead-in sentence ("these factors include: • cybersecurity risks;").
- No matching category in the controlled vocabulary (for example tax law) means no edge.
- **Supply:** a sentence about not getting enough supply (a supplier or foundry that may not provide enough wafers,
  materials, components or capacity; shortages; supply interruptions) is `CAPACITY_SUPPLY_CONSTRAINT`, even inside a
  longer risk factor about something else. "Single source / limited group of suppliers" is `SUPPLIER_CONCENTRATION`.

## Customers
- A named customer is `SUPPLIER_OF` from the filer, with the supply_type for what the filer sells.
- Unnamed customers with an exact revenue share become `Customer N (FILER FYyyyy)` with `revenue_share_pct`.
- **Known gap, accepted:** threshold-only disclosures ("two customers whose revenues represented 10% or more") are not
  extracted as customer edges. The `CUSTOMER_CONCENTRATION` risk edge is still captured. See README.

## Attribute conventions in the gold
- `supply_type` as a list means "any of these" (a hedge for one purchase). A company's separate roles (Samsung as
  foundry and as memory supplier) are separate gold edges.
- `activity` as a list means one gold edge per activity.
- `PARTNERS_WITH` is symmetric. Edges the gold gives no attribute for are scored without that attribute.

## Held-out discipline
- Headline numbers are always on the original gold. Adjudication lives in separate files and is reported beside it.
- `rule_change` items in an adjudication are gold edges added because a rule was adopted after the gold was written.

## Decision log
| Date | Decision |
|---|---|
| 2026-11-25 | Risk lists: complete-sentence bullets count, fragments completing a lead-in do not. NXPI's FX bullet (set 1) moved from gold error to ambiguous for consistency. |
| 2026-11-27 | OPERATES_IN is countries only. "Asia" (AVGO, both sets) and "North America" (ALAB) are model errors, not gold errors. The three region edges in the pilot gold were removed (`pilot_gold.before_rules2.jsonl` keeps the old file). |
| 2026-11-27 | New supply rule (above). Applied to the earlier sets: ALAB f096 (set 2) and NXPI c0bf9b7a (set 1, a `rule_change` item). Nothing in the pilot qualified. |
| 2026-11-27 | Marvell-style threshold customers: accepted gap. |
| 2026-12-08 | Removed 5 pilot risk edges that came from generic hazard lists, so the pilot follows the same list rule as the held-out sets (`pilot_gold.before_list_rule.jsonl` keeps the old file). |
