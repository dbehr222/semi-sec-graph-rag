# semi-sec-graph-rag

Knowledge-graph and vector RAG over SEC filings for the semiconductor supply chain. This repo covers the first half:
company universe, 10-K download, section split, chunking, LLM extraction against a closed ontology, and evaluation.
It also has Neo4j loading and hybrid (graph + vector) question answering.

## Pipeline

```bash
python -m ingest.universe                                   # company universe -> data/universe.csv (config/companies.csv is the working copy)
python -m ingest.download --tickers NVDA DIOD AMAT --years 3
python -m ingest.sections --tickers NVDA DIOD AMAT
python -m ingest.chunk    --tickers NVDA DIOD AMAT
python -m extract.run_extraction --chunks 'data/processed/chunks/*.jsonl' --sample-file <ids.txt> \
    --model claude-sonnet-5-5 --prompt-version v7 --input-price 2.00 --output-price 10.00
python -m extract.eval_gold --gold <gold.jsonl> --model claude-sonnet-5-5__v7 -v
python -m extract.adjudicate_heldout --dir heldout2 --models claude-sonnet-5-5__v6   # corrected-gold scores, next to the original
```

Setup (Python 3.12): `pip install -r requirements.txt`. Needs `EDGAR_IDENTITY` and `ANTHROPIC_API_KEY` in `.env`. Tests: `pytest`.

## Graph

```bash
python -m extract.resolve                      # extraction JSON -> data/processed/graph/*.csv
docker compose up -d                           # Neo4j; needs NEO4J_PASSWORD (8+ chars) in .env
python -m extract.load_neo4j --replace         # then open http://localhost:7474
```

One company can have several relationships to another (one per year and per role), so count companies with
`DISTINCT`, never relationships:

```cypher
MATCH (s:Company)-[:SUPPLIER_OF]->(c:Company)
RETURN s.name, count(DISTINCT c) AS customers ORDER BY customers DESC;
```

## Ask questions

```bash
docker compose up -d                  # Neo4j and Postgres (pgvector)
python -m retrieval.index             # embed the graph's chunks with a local model (free, once)
python -m retrieval.ask "How are Applied Materials and NVIDIA connected through the supply chain?"
```

`--no-llm` shows only what was retrieved and `--compare` shows vector-only against vector+graph; both are free.
The written answer uses Claude Haiku by default (about 12k input tokens a question).

Good questions for a demo, with the three companies loaded:
- "Which companies fabricate, assemble or supply memory for NVIDIA?" (try `--compare`)
- "How are Applied Materials and NVIDIA connected through the supply chain?"
- "How do export controls affect Applied Materials compared with NVIDIA?"

Limits: only NVDA, DIOD and AMAT filings are loaded; names in a question are matched literally against the graph;
the citation check confirms an id was retrieved, not that the passage supports the sentence.

## Evaluation sets
| Set | Chunks | Role |
|---|---|---|
| `data/pilot_sample.txt` + `data/gold/pilot_gold.jsonl` | 30 | development |
| `data/gold/heldout/` | 15 | held-out, now development (used to write v6) |
| `data/gold/heldout2/` | 15 | held-out for v6 (headline: 0.841 F1 on the original gold) |

Each held-out folder has a `FROZEN.txt` fingerprinting the prompt and code at freeze time. Labeling conventions are in
[docs/labeling_rules.md](docs/labeling_rules.md). **v7 has not been tested on any clean set**; it needs a new held-out set.

## Known gaps
- **Threshold customers.** A disclosure like "two customers (one distributor and one direct customer) whose revenues
  represented 10% or more of total net revenue" (Marvell) is not extracted as customer edges: there is no exact share, and
  the edge would carry almost no information for the queries this graph is for. The `CUSTOMER_CONCENTRATION` risk edge is
  still captured. Revisit if a query needs it (a naming convention for threshold customers would be required).
- **Unnamed-customer and named-customer rules** cover exact shares and named lists only.
- **Sales-region presence** ("sales teams organized into regions: Japan, South Korea, China…") is only sometimes extracted
  as `OPERATES_IN`.
- **Run-to-run variation** is real on single chunks (an edge can appear or vanish between runs); differences of a few
  points on 15 chunks are noise.
