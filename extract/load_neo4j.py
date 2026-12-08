"""Load data/processed/graph/{nodes,edges}.csv (written by extract.resolve) into Neo4j.

Graph shape (see the notes at the end of extract/ontology.py):
  (:Company|:Person|:Product|:Geography|:RiskCategory {node_id, name, ...})
  (:Company)-[:FILED]->(:Filing {accession, cik, fiscal_year, form})
  one relationship per (source, type, target, fiscal_year, qualifier), where qualifier is the
  supply_type of SUPPLIER_OF or the activity of OPERATES_IN; source_chunk_ids cite the text.

Loading is idempotent. It only adds and updates, so after changing aliases or re-extracting use
--replace, which deletes the previously loaded graph in the same transaction.

Connection: NEO4J_PASSWORD (required), NEO4J_URI, NEO4J_USER, from the environment or .env.
Run:  python -m extract.load_neo4j --dry-run
      python -m extract.load_neo4j --replace
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

from extract.ontology import NEO4J_LABELS, RISK_CATEGORY_NAMES, RelType

ROOT = Path(__file__).resolve().parent.parent
GRAPH_DIR = ROOT / "data" / "processed" / "graph"
RAW_DIR = ROOT / "data" / "raw"

LABELS = sorted(NEO4J_LABELS.values())
REL_TYPES = {r.value for r in RelType}
QUALIFIER_NAME = {"SUPPLIER_OF": "supply_type", "OPERATES_IN": "activity"}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def node_rows(rows: list[dict]) -> dict[str, list[dict]]:
    """{label: [properties]}. Every risk category is seeded, used or not."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for name in sorted(RISK_CATEGORY_NAMES):
        out["RiskCategory"][f"riskcategory:{name}"] = {"node_id": f"riskcategory:{name}", "name": name}
    for r in rows:
        if r["label"] not in LABELS:          # labels are pasted into Cypher, so only known ones pass
            raise ValueError(f"unknown node label {r['label']!r}")
        props = {"node_id": r["node_id"], "name": r["name"]}
        if r["label"] == "Company":
            props.update(cik=r["cik"] or None, ticker=r["ticker"] or None, anonymous=r["anonymous"] == "True")
        if r["aliases"]:
            props["aliases"] = r["aliases"].split(" | ")
        out[r["label"]][r["node_id"]] = props
    return {label: list(by_id.values()) for label, by_id in out.items()}


def edge_rows(rows: list[dict], labels_by_id: dict[str, str]) -> dict[tuple, list[dict]]:
    """{(source label, rel type, target label): [rows]}."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        rel = r["rel_type"]
        if rel not in REL_TYPES:
            raise ValueError(f"unknown relationship type {rel!r}")
        missing = [i for i in (r["source_id"], r["target_id"]) if i not in labels_by_id]
        if missing:
            raise ValueError(f"edge points at unknown node(s) {missing}; rerun extract.resolve")
        props = {
            "confidence": float(r["confidence"]),
            "evidence": r["evidence"],
            "source_chunk_ids": r["chunks"].split(),
            "accessions": r["accessions"].split(),
            "filer_ciks": r["filers"].split(),
            "revenue_share_pct": float(r["revenue_share_pct"]) if r["revenue_share_pct"] else None,
            "is_sole_source": True if r["is_sole_source"] == "True" else None,
            "title": r["title"] or None,
        }
        if rel in QUALIFIER_NAME:
            props[QUALIFIER_NAME[rel]] = r["qualifier"] or None
        out[(labels_by_id[r["source_id"]], rel, labels_by_id[r["target_id"]])].append({
            "source_id": r["source_id"], "target_id": r["target_id"], "fiscal_year": int(r["fiscal_year"]),
            "qualifier": r["qualifier"], "props": props})
    return dict(out)


def filing_rows(edges: list[dict], raw_dir: Path = RAW_DIR) -> list[dict]:
    """Filing nodes for every accession an edge cites, from the downloader's metadata.json."""
    wanted = {a for r in edges for a in r["accessions"].split()}
    out = []
    for path in raw_dir.glob("*/*/metadata.json"):
        m = json.loads(path.read_text())
        if m["accession"] in wanted:
            out.append({k: m[k] for k in ("accession", "cik", "fiscal_year", "form", "filing_date", "source_url")})
    return sorted(out, key=lambda r: r["accession"])


def constraints() -> list[str]:
    return [f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.node_id IS UNIQUE"
            for label in LABELS] + [
        "CREATE CONSTRAINT filing_accession IF NOT EXISTS FOR (f:Filing) REQUIRE f.accession IS UNIQUE"]


def write_graph(tx, nodes: dict, edges: dict, filings: list[dict], replace: bool) -> None:
    if replace:
        for label in [*LABELS, "Filing"]:
            tx.run(f"MATCH (n:{label}) DETACH DELETE n")
    for label, rows in nodes.items():
        tx.run(f"UNWIND $rows AS row MERGE (n:{label} {{node_id: row.node_id}}) SET n = row", rows=rows)
    for (src, rel, dst), rows in edges.items():
        tx.run(f"UNWIND $rows AS row "
               f"MATCH (s:{src} {{node_id: row.source_id}}) MATCH (t:{dst} {{node_id: row.target_id}}) "
               f"MERGE (s)-[r:{rel} {{fiscal_year: row.fiscal_year, qualifier: row.qualifier}}]->(t) "
               f"SET r += row.props", rows=rows)
    tx.run("UNWIND $rows AS row MERGE (f:Filing {accession: row.accession}) SET f += row "
           "WITH f, row MATCH (c:Company {cik: row.cik}) MERGE (c)-[:FILED]->(f)", rows=filings)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph-dir", type=Path, default=GRAPH_DIR)
    ap.add_argument("--replace", action="store_true", help="delete the previously loaded graph first")
    ap.add_argument("--dry-run", action="store_true", help="check the files and print counts; no database")
    args = ap.parse_args()

    raw_nodes = read_csv(args.graph_dir / "nodes.csv")
    raw_edges = read_csv(args.graph_dir / "edges.csv")
    nodes = node_rows(raw_nodes)
    labels_by_id = {n["node_id"]: label for label, rows in nodes.items() for n in rows}
    edges = edge_rows(raw_edges, labels_by_id)
    filings = filing_rows(raw_edges)

    print("nodes:", {label: len(rows) for label, rows in sorted(nodes.items())}, "Filing:", len(filings))
    per_type = Counter()
    for (_, rel, _), rows in edges.items():
        per_type[rel] += len(rows)
    print("edges:", sum(per_type.values()), dict(per_type.most_common()))
    if args.dry_run:
        return

    load_dotenv()
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("NEO4J_PASSWORD is not set. Add it to .env (the same value docker compose uses).")
    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    try:
        with GraphDatabase.driver(uri, auth=(os.environ.get("NEO4J_USER", "neo4j"), password)) as driver:
            driver.verify_connectivity()
            with driver.session() as session:
                for statement in constraints():
                    session.run(statement).consume()
                session.execute_write(write_graph, nodes, edges, filings, args.replace)
                n = session.run("MATCH (n) RETURN count(n)").single()[0]
                r = session.run("MATCH ()-[r]->() RETURN count(r)").single()[0]
    except ServiceUnavailable as exc:
        raise SystemExit(f"Cannot reach Neo4j at {uri}. Is it running? ({exc})")
    except AuthError:
        raise SystemExit("Neo4j rejected the password.")
    print(f"database now holds {n} nodes and {r} relationships")


if __name__ == "__main__":
    main()
