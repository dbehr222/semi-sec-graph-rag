# Held-out adjudication: heldout2

Original gold: `heldout2_gold.jsonl` (sha256 `e8559ca2ceb239a4…`, unchanged). 27 adjudicated disagreements (an item can concern one version or both).

## Scores

### claude-sonnet-5-5__v6 (headline)

- **Held-out number (original gold): 0.841 F1.** P 0.773  R 0.921  **F1 0.841**  (58/75 predicted correct, 58/63 gold found)
- Adjudicated, 2 gold corrections (gold errors only): P 0.800  R 0.923  **F1 0.857**  (60/75 predicted correct, 60/65 gold found)
- Sensitivity, ambiguous calls also resolved in this model's favor (7 corrections): P 0.853  R 0.941  **F1 0.895**  (64/75 predicted correct, 64/68 gold found)

| | model error | gold error | ambiguous |
|---|---|---|---|
| False edges (17) | 11 | 2 | 4 |
| Misses (5) | 4 | 0 | 1 |

### claude-sonnet-5-5__v6.1 (secondary)

- **Held-out number (original gold): 0.864 F1.** P 0.826  R 0.905  **F1 0.864**  (57/69 predicted correct, 57/63 gold found)
- Adjudicated, 2 gold corrections (gold errors only): P 0.855  R 0.908  **F1 0.881**  (59/69 predicted correct, 59/65 gold found)
- Sensitivity, ambiguous calls also resolved in this model's favor (9 corrections): P 0.942  R 0.929  **F1 0.935**  (65/69 predicted correct, 65/70 gold found)

| | model error | gold error | ambiguous |
|---|---|---|---|
| False edges (12) | 4 | 2 | 6 |
| Misses (6) | 4 | 0 | 2 |

Reading: the model is judged on the original gold; the adjudicated figure says how much of the gap was labeling. Adjudication covers only the disagreements. Edges where model and gold agree were not re-examined, so shared mistakes are invisible to it.

## Every item

| id | seen in | chunk | edge | verdict | why |
|---|---|---|---|---|---|
| FP1 | v6, v6.1 | `a454873c` | Broadcom Inc. EXPOSED_TO_RISK CYCLICALITY_INVENTORY | **model error** | Fragment item completing the lead-in 'these factors include, among others:' (a list of things that make results fluctuate); by the labeling convention these are list items, not risk statements. Evidence: 'fluctuations in the levels of component or product inventories held by our customers'. |
| FP2 | v6 | `a454873c` | Broadcom Inc. EXPOSED_TO_RISK AI_DEMAND_DEPENDENCE | **model error** | Fragment item completing the lead-in 'these factors include, among others:' (a list of things that make results fluctuate); by the labeling convention these are list items, not risk statements. Evidence: 'the development and availability of AI data centers that could impact our ability to ship our products;'. |
| FP3 | v6, v6.1 | `8fd03c15` | Broadcom Inc. OPERATES_IN Asia (MANUFACTURING) | **model error** | REVISED (was gold error). The text supports it, but OPERATES_IN is labeled with countries only ('Asia' is a region), so an edge to it is a model error.  |
| FP4 | v6, v6.1 | `e229c3d5` | Broadcom Inc. EXPOSED_TO_RISK CYCLICALITY_INVENTORY | **ambiguous** | One sentence, 'The CHIPS Act could also result in an increase in supply leading to excess inventory and a decrease in average selling prices', inside a risk factor about contract manufacturing. The sentence is about excess inventory, but it is a side remark in a supply-chain risk factor. |
| FP5 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK TALENT_RETENTION | **model error** | Fragment bullet ('risks related to our ability to attract, retain and motivate a highly skilled workforce…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP6 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK CYBERSECURITY | **model error** | Fragment bullet ('•cybersecurity risks;…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP7 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK DEBT_LIQUIDITY | **model error** | Fragment bullet ('risks related to our debt obligations;…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP8 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK NATURAL_DISASTER_CLIMATE | **model error** | Fragment bullet ('risks related to the potential impact of significant events or natural disasters or the ef…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP9 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK CYCLICALITY_INVENTORY | **model error** | Fragment bullet ('including seasonality and volatility in the technology sector and semiconductor industry…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP10 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK IP_LITIGATION | **model error** | Fragment bullet ('risks related to failures to protect our intellectual property, particularly outside the U…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP11 | v6 | `095a55de` | Marvell Technology, Inc. EXPOSED_TO_RISK CAPACITY_SUPPLY_CONSTRAINT | **model error** | Fragment bullet ('risks related to the extension of lead time due to supply chain disruptions, component sho…') in a list of factors that make results fluctuate; the lead-in is not in the chunk. Your convention: list items, not risk statements. v6.1 emitted none of the 7. |
| FP12 | v6, v6.1 | `c705663b` | Marvell Technology, Inc. EXPOSED_TO_RISK REGULATORY_ANTITRUST | **gold error** | A dedicated sentence: 'China has responded… by announcing antitrust probes against certain U.S. technology companies. While we are not currently the subject of such an antitrust probe, there can be no assurance that such a probe will not be initiated in the future, which may result in substantial costs'. Exact fit to the category. |
| FP13 | v6, v6.1 | `8388fa74` | Astera Labs, Inc. OPERATES_IN North America (SALES) | **model error** | REVISED (was gold error). The text supports it, but OPERATES_IN is labeled with countries only ('North America' is a region), so an edge to it is a model error. The Israel edge for the same sentence is the labeled one. |
| FP14 | v6, v6.1 | `ac9a3537` | Astera Labs, Inc. EXPOSED_TO_RISK IP_LITIGATION | **ambiguous** | Summary bullet: 'Litigation and other legal proceedings may adversely affect our business;' A complete sentence, so it qualifies as a risk statement, but it is general litigation and the category is IP_LITIGATION; you did not label it. |
| FP15 | v6, v6.1 | `f096969e` | Astera Labs, Inc. EXPOSED_TO_RISK CAPACITY_SUPPLY_CONSTRAINT | **gold error** | A dedicated sentence about supply shortfall: 'if TSMC is unable to supply us with sufficient quantities of wafers to meet all of our requirements, we could have difficulties fulfilling our customer orders and our revenue could decline.' The gold labeled only SUPPLIER_CONCENTRATION for this risk factor. Counts under the new rule: a sentence about not getting enough supply is CAPACITY_SUPPLY_CONSTRAINT. |
| FP16 | v6, v6.1 | `545ec5f4` | CIRRUS LOGIC, INC. OFFERS Audio Products | **ambiguous** | 'The following provides a detailed description of our Audio and HPMS product lines. Audio Products: …' These are named product lines, which the ontology allows, but they are category headings whose contents are generic (amplifiers, codecs, camera controllers). The gold labeled only the brand SoundClear. |
| FP17 | v6, v6.1 | `545ec5f4` | CIRRUS LOGIC, INC. OFFERS HPMS Products | **ambiguous** | 'The following provides a detailed description of our Audio and HPMS product lines. HPMS Products: …' These are named product lines, which the ontology allows, but they are category headings whose contents are generic (amplifiers, codecs, camera controllers). The gold labeled only the brand SoundClear. |
| FN1 | v6, v6.1 | `8fd03c15` | Broadcom Inc. OFFERS FBAR filters | **model error** | '…our proprietary processes, such as our FBAR filters for wireless communications…' names Broadcom's own product line. Missed by both versions. |
| FN2 | v6, v6.1 | `19f9f3e1` | Marvell Technology, Inc. SUPPLIER_OF Customer 1 | **model error** | 'there were two customers (one distributor and one direct customer) whose revenues represented 10% or more of total net revenue.' The v3 rule covers unnamed customers with a revenue share; the share here is a '10% or more' threshold, which the model apparently did not count. (The gold's plain 'Customer 1' would also not match the 'Customer N (FILER FYyyyy)' convention.) |
| FN3 | v6, v6.1 | `19f9f3e1` | Marvell Technology, Inc. SUPPLIER_OF Customer 2 | **model error** | Same sentence as FN2. |
| FN4 | v6 | `ac9a3537` | Astera Labs, Inc. EXPOSED_TO_RISK CAPACITY_SUPPLY_CONSTRAINT | **model error** | The bullet exists and is a complete sentence: 'We generally do not maintain long-term supply contracts with our third-party manufacturing partners, and any disruption in our supply of products could have a material adverse effect…'. v6.1 found it. |
| FN5 | v6, v6.1 | `87959bdb` | Skyworks Solutions, Inc. ACQUIRED Qorvo | **ambiguous** | The chunk says only 'Following the Qorvo combination, our intellectual property portfolio includes…'. It never says who acquired whom; the acquirer comes from outside knowledge (a merger). |
| FP18 | v6.1 | `dd9922e3` | Broadcom Inc. EXPOSED_TO_RISK CYCLICALITY_INVENTORY | **ambiguous** | Heading: 'We are subject to risks associated with our distributors and other channel partners, including product inventory levels and product sell-through.' A complete sentence, about channel inventory; the category fits partly. The gold labeled CUSTOMER_CONCENTRATION for the same risk factor. |
| FP19 | v6.1 | `8388fa74` | Astera Labs, Inc. OPERATES_IN Asia (SALES) | **model error** | The same sentence names 'Asia, including Israel'. Israel is the more specific place and was extracted; the prompt allows a region only when nothing more specific is named. |
| FP20 | v6.1 | `ac9a3537` | Astera Labs, Inc. EXPOSED_TO_RISK TARIFFS_TRADE | **ambiguous** | Same bullet as FN6: 'Adverse changes in the political, regulatory, and economic policies of governments in connection with trade with China and Chinese customers have reduced the demand for our products…'. Both TARIFFS_TRADE and CHINA_GEOPOLITICAL fit; the gold chose the latter. |
| FN6 | v6.1 | `ac9a3537` | Astera Labs, Inc. EXPOSED_TO_RISK CHINA_GEOPOLITICAL | **ambiguous** | Category choice for the bullet in FP20; v6 chose the gold's category, v6.1 chose the other. No gold change (that would penalize v6). |
| FN7 | v6.1 | `8fd03c15` | Broadcom Inc. OFFERS VCF | **model error** | 'VCF provides license portability, which enables customers to purchase subscriptions of VCF software…' VMware Cloud Foundation is a named product. v6 found it, so this is also run-to-run variation. |
