# semi-sec-graph-rag

Question answering over semiconductor companies' SEC 10-K filings, combining a knowledge graph with vector search.

It downloads filings, splits them into chunks, has Claude extract entities and relationships against a closed ontology,
resolves the names into one graph (Neo4j), embeds the same chunks (pgvector), and answers questions from both with
citations back to the source text.

```
10-K filings -> sections -> chunks --> Claude extraction -> entity resolution -> Neo4j --+
                              |                                                          +--> retrieval -> cited answer
                              +--------------------------> local embeddings -> pgvector -+
```

## Current state

| | |
|---|---|
| Company universe | 42 companies in `config/companies.csv` |
| In the graph | NVIDIA, Diodes and Applied Materials, 3 years each (9 filings, 510 chunks) |
| Extraction | Claude Sonnet 5.5, prompt `v7` (about $5 for those 510 chunks) |
| Graph | 192 entities and 9 filings; 600 extracted relationships plus 9 filing links |
| Accuracy | 0.841 F1 on a held-out set (prompt `v6`); `v7` has no held-out score |
| Not done | Extraction for the other 39 companies, a web UI or API |

## Setup

Needs Python 3.12 and Docker.

```bash
pip install -r requirements.txt
```

Create `.env` (gitignored):

```
EDGAR_IDENTITY="Your Name you@example.com"
ANTHROPIC_API_KEY=...
NEO4J_PASSWORD=...          # 8+ characters; Postgres uses it too unless POSTGRES_PASSWORD is set
```

## Ask questions

With the graph already built:

```bash
docker compose up -d
python -m retrieval.index          # once: embeds the graph's chunks with a local model, free
python -m retrieval.ask "How are Applied Materials and NVIDIA connected through the supply chain?"
```

`--no-llm` shows only what was retrieved and `--compare` shows vector-only against vector+graph; both are free.
The written answer uses Claude Haiku by default (`--model claude-sonnet-5-5` for Sonnet).

Questions that demonstrate it well:
- "Which companies supply NVIDIA, and what do they provide?" (try `--compare`)
- "How are Applied Materials and NVIDIA connected through the supply chain?"
- "How do export controls affect Applied Materials compared with NVIDIA?"

## Build from scratch

```bash
# 1. filings -> chunks (free)
python -m ingest.download --tickers NVDA DIOD AMAT --years 3
python -m ingest.sections --tickers NVDA DIOD AMAT
python -m ingest.chunk    --tickers NVDA DIOD AMAT

# 2. extraction (costs API credits; results are cached)
cat data/processed/chunks/{NVDA,DIOD,AMAT}_*.jsonl \
  | python -c "import sys,json; print(*(json.loads(l)['chunk_id'] for l in sys.stdin), sep='\n')" \
  > data/processed/three_company_ids.txt
python -m extract.run_extraction --chunks 'data/processed/chunks/*.jsonl' \
    --sample-file data/processed/three_company_ids.txt \
    --model claude-sonnet-5-5 --prompt-version v7 --input-price 2.00 --output-price 10.00

# 3. graph and index (free)
python -m extract.resolve                  # -> data/processed/graph/*.csv
docker compose up -d
python -m extract.load_neo4j --replace     # browser at http://localhost:7474
python -m retrieval.index
```

When querying Neo4j, one company can have several relationships to another (one per year and per role), so count
companies with `DISTINCT`, never relationships:

```cypher
MATCH (s:Company)-[:SUPPLIER_OF]->(c:Company)
RETURN s.name, count(DISTINCT c) AS customers ORDER BY customers DESC;
```

## Layout

| Folder | Contents |
|---|---|
| `ingest/` | company universe, EDGAR download, section split, chunking |
| `extract/` | ontology, extraction, entity resolution, Neo4j loader, evaluation |
| `retrieval/` | embeddings, hybrid search, question answering |
| `config/` | company list and name aliases |
| `data/gold/` | hand-labeled evaluation sets |
| `docs/labeling_rules.md` | what counts as a correct edge |
| `tests/` | `pytest` |

## Evaluation

F1 on extracted relationships, Claude Sonnet 5.5:

| Set | Chunks | Prompt | F1 | Role |
|---|---|---|---|---|
| `data/gold/pilot_gold.jsonl` | 30 | v7 | 0.922 | development |
| `data/gold/heldout/` | 15 | v5 | 0.715 | held out, then used for development |
| `data/gold/heldout2/` | 15 | v6 | 0.841 | held out |

Score a run against a gold file with `python -m extract.eval_gold --gold <gold.jsonl> --model claude-sonnet-5-5__v7 -v`.
Each held-out folder has a `FROZEN.txt` with hashes of the prompt and code at freeze time.

## Limits

- Only three companies' filings are loaded, so the supply chain is thin.
- Names in a question are matched literally against the graph; retrieval cannot count or rank across the whole graph.
- The citation check confirms a cited id was retrieved, not that the passage supports the sentence.
- The extraction evidence check confirms a quote is in the text, not that the relationship is right.
- Threshold-only customers ("two customers represented 10% or more") are not extracted as customer edges; the
  customer-concentration risk is.
- Sales-region statements are only sometimes extracted as `OPERATES_IN`.
- Single chunks vary between runs, so a few points of difference on 15 chunks is noise.
