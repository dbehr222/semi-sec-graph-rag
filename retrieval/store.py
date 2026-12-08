"""Connections and the local embedding model shared by indexing and search."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# Reads up to 8k tokens, so a whole ~800-token chunk is embedded (512-token models would cut it off).
EMBED_MODEL = "jinaai/jina-embeddings-v2-small-en"
EMBED_DIM = 512


def _password(*names: str) -> str:
    load_dotenv(ROOT / ".env")
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    raise SystemExit(f"Set {names[-1]} in .env")


def postgres():
    import psycopg
    from pgvector.psycopg import register_vector

    try:
        conn = psycopg.connect(host="localhost", port=5433, user="postgres", dbname="sec_rag", autocommit=True,
                               password=_password("POSTGRES_PASSWORD", "NEO4J_PASSWORD"))
    except psycopg.OperationalError as exc:
        raise SystemExit(f"Cannot reach Postgres on localhost:5433. Run `docker compose up -d`. ({exc})")
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def neo4j_driver():
    from neo4j import GraphDatabase

    password = _password("NEO4J_PASSWORD")
    return GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                                auth=(os.environ.get("NEO4J_USER", "neo4j"), password))


@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBED_MODEL, cache_dir=str(ROOT / "data" / "cache" / "models"))
