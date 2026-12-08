"""Embed the chunks behind the graph into pgvector. Local model, no API cost.

Only filings that the graph cites are indexed, so both sides cover the same text and share chunk_ids.
Run:  python -m retrieval.index
"""
from __future__ import annotations

import csv
import json

from retrieval.store import EMBED_DIM, ROOT, embedder, postgres


def graph_accessions() -> set[str]:
    with (ROOT / "data" / "processed" / "graph" / "edges.csv").open(newline="") as f:
        return {a for r in csv.DictReader(f) for a in r["accessions"].split()}


def main() -> None:
    wanted = graph_accessions()
    chunks = [c for p in sorted((ROOT / "data" / "processed" / "chunks").glob("*.jsonl"))
              for c in map(json.loads, p.open()) if c["accession"] in wanted]
    print(f"embedding {len(chunks)} chunks from {len(wanted)} filings (first run downloads the model)")
    vectors = embedder().passage_embed([c["text"] for c in chunks], batch_size=16)
    with postgres() as conn:
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(f"CREATE TABLE chunks (chunk_id text PRIMARY KEY, cik text, ticker text, fiscal_year int, "
                     f"section_path text, body text, embedding vector({EMBED_DIM}))")
        for c, v in zip(chunks, vectors):
            conn.execute("INSERT INTO chunks VALUES (%s,%s,%s,%s,%s,%s,%s)",
                         (c["chunk_id"], c["cik"], c["ticker"], c["fiscal_year"], c["section_path"], c["text"], v))
        print("indexed", conn.execute("SELECT count(*) FROM chunks").fetchone()[0])


if __name__ == "__main__":
    main()
