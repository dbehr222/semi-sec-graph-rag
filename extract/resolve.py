"""Entity resolution: extraction JSON -> one node per real-world entity, one edge per graph key.

Merge keys follow the notes in extract/ontology.py:
  Company       CIK when the name matches a company in config/companies.csv, else normalized name
  Anonymous     filer CIK + fiscal year + label ("Direct Customer A" means nothing outside its filing)
  Person        filer CIK + normalized name; a surname-only mention joins the one full name that ends in it
  Product       owning company + normalized name
  Geography     name            RiskCategory   name
  Edge          (source, rel_type, target, fiscal_year, supply_type | activity)

Company names merge when they normalize the same, when config/aliases.csv says so, or when one entity's
canonical name is another's alias in the filing text. Never when the two are joined by SUBSIDIARY_OF or
ACQUIRED, because those say they are different things.

Writes data/processed/graph/{nodes,edges,merges,review}.csv. Nothing touches a database.
Run:  python -m extract.resolve --model claude-sonnet-5-5__v7
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from extract.ontology import normalize_name

ROOT = Path(__file__).resolve().parent.parent
EXTRACTIONS = ROOT / "data" / "processed" / "extractions"
OUT = ROOT / "data" / "processed" / "graph"

HONORIFIC = re.compile(r"^(mr|ms|mrs|dr|prof)\.?\s+", re.I)
GENERIC_ALIASES = {"we", "us", "our", "company", "the company", "registrant", "foreign borrower"}
FACILITY = re.compile(r"\b(facility|fab|plant|operations|division|business)\b", re.I)


def company_key(name: str) -> str:
    return normalize_name(re.sub(r"/[A-Za-z]{2,4}/?", " ", name))


def load_aliases(path: Path = ROOT / "config" / "aliases.csv") -> dict[tuple[str, str], str]:
    with path.open() as f:
        return {(r["type"], company_key(r["alias"])): company_key(r["canonical"]) for r in csv.DictReader(f)}


def load_filers(path: Path = ROOT / "config" / "companies.csv") -> dict[str, dict]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(int(r.cik)).zfill(10): {"name": r.name, "ticker": r.ticker} for r in df.itertuples()}


LABELED_CUSTOMER = re.compile(r"(?:direct )?customer ([a-z])", re.I)
NUMBERED_CUSTOMER = re.compile(r"customer (\d+) \(.*\)", re.I)


def same_customer(records: list[dict]) -> dict[tuple, str]:
    """{(cik, fy, "Customer 1 (...)"): "Direct Customer A"}. A filing that labels its customers is sometimes
    also read as unlabeled in an overlapping chunk. Merge only when position (A=1) and revenue share agree."""
    shares: dict[tuple, set] = defaultdict(set)
    for r in records:
        for e in r["relationships"]:
            if e["rel_type"] == "SUPPLIER_OF" and e.get("revenue_share_pct") is not None:
                shares[(r["cik"], r["fiscal_year"], e["target"])].add(e["revenue_share_pct"])
    labeled: dict[tuple, list] = defaultdict(list)
    for (cik, fy, name), pct in sorted(shares.items()):
        if m := LABELED_CUSTOMER.fullmatch(name):
            labeled[(cik, fy, ord(m[1].lower()) - ord("a") + 1)].append((len(name), name, pct))
    out = {}
    for (cik, fy, name), pct in shares.items():
        if m := NUMBERED_CUSTOMER.fullmatch(name):
            for _, other, other_pct in sorted(labeled.get((cik, fy, int(m[1])), []), reverse=True):
                if pct & other_pct:
                    out[(cik, fy, name)] = other      # longest label wins ("Direct Customer A")
                    break
    return out


class Groups:
    """Union-find over company keys that refuses to join keys declared distinct."""

    def __init__(self, distinct: set[frozenset[str]]):
        self.parent: dict[str, str] = {}
        self.distinct = distinct

    def find(self, k: str) -> str:
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        for pair in self.distinct:
            if {self.find(x) for x in pair} == {ra, rb}:
                return False
        self.parent[ra] = rb
        return True


def resolve(records: list[dict], filers: dict[str, dict], aliases: dict) -> tuple[list, list, list, list]:
    """Returns (nodes, edges, merges, review) as lists of dicts."""
    alias_of = lambda t, k: aliases.get((t, k), k)
    filer_cik = {alias_of("COMPANY", company_key(f["name"])): cik for cik, f in filers.items()}

    # ---- companies: decide which keys are the same company -----------------
    entity = lambda r: {(e["type"], e["canonical_name"]): e for e in r["entities"]}
    distinct, anonymous, seen_keys, text_aliases = set(), set(), set(), []
    for r in records:
        ents = entity(r)
        for e in r["relationships"]:
            if e["rel_type"] in ("SUBSIDIARY_OF", "ACQUIRED"):
                distinct.add(frozenset(alias_of("COMPANY", company_key(e[s])) for s in ("source", "target")))
        for (etype, name), ent in ents.items():
            if etype != "COMPANY":
                continue
            if ent.get("is_anonymous"):
                anonymous.add((r["cik"], r["fiscal_year"], name))
                continue
            key = alias_of("COMPANY", company_key(name))
            seen_keys.add(key)
            text_aliases += [(key, m) for m in ent.get("mentioned_as", []) if m.lower() not in GENERIC_ALIASES]
    groups = Groups({p for p in distinct if len(p) == 2})
    review = []
    for key, mention in sorted(set(text_aliases)):
        other = alias_of("COMPANY", company_key(mention))
        if other != key and other in seen_keys and not groups.union(other, key):
            review.append({"issue": "alias not merged (subsidiary/acquisition link)", "a": other, "b": key})
    root_cik = {groups.find(k): cik for k, cik in filer_cik.items()}

    nodes: dict[str, dict] = {}
    names: dict[str, Counter] = defaultdict(Counter)
    merges: Counter = Counter()

    def node(node_id: str, label: str, raw: str, **extra) -> str:
        nodes.setdefault(node_id, {"node_id": node_id, "label": label, **extra})
        names[node_id][raw] += 1
        merges[(label, raw, node_id)] += 1
        return node_id

    # ---- people: map a bare surname to the one full name at that company ----
    full_names = defaultdict(set)
    for r in records:
        for e in r["relationships"]:
            if e["source_type"] == "PERSON" and len(HONORIFIC.sub("", e["source"]).split()) > 1:
                full_names[r["cik"]].add(normalize_name(HONORIFIC.sub("", e["source"])))

    def company(name: str, r: dict) -> str:
        if (r["cik"], r["fiscal_year"], name) in anonymous:
            name = renamed.get((r["cik"], r["fiscal_year"], name), name)
            return node(f"anon:{r['cik']}:{r['fiscal_year']}:{company_key(name)}", "Company", name,
                        cik="", anonymous=True)
        root = groups.find(alias_of("COMPANY", company_key(name)))
        cik = root_cik.get(root, "")
        return node(f"cik:{cik}" if cik else f"company:{root}", "Company", name, cik=cik, anonymous=False)

    def endpoint(e: dict, side: str, r: dict, owner: str | None = None) -> str:
        etype, name = e[f"{side}_type"], e[side]
        if etype == "COMPANY":
            return company(name, r)
        if etype == "PERSON":
            key = normalize_name(HONORIFIC.sub("", name))
            if len(key.split()) == 1:
                hits = [f for f in full_names[r["cik"]] if f.split()[-1] == key]
                if len(hits) == 1:
                    key = hits[0]
                else:
                    review.append({"issue": "surname-only person", "a": name, "b": r["ticker"]})
            return node(f"person:{r['cik']}:{key}", "Person", name)
        if etype == "PRODUCT":
            key = normalize_name(name)
            brand = company_key(filers.get(owner.removeprefix("cik:"), {}).get("name", "")) if owner else ""
            if brand and key.startswith(brand + " "):
                key = key[len(brand) + 1:]     # "NVIDIA DRIVE" and "DRIVE" are one product
            key = alias_of("PRODUCT", key)
            return node(f"product:{owner}:{key}", "Product", name)
        label = {"GEOGRAPHY": "Geography", "RISK_CATEGORY": "RiskCategory"}[etype]
        return node(f"{label.lower()}:{name}", label, name)

    renamed = same_customer(records)

    # ---- edges ----------------------------------------------------------------
    edges: dict[tuple, dict] = {}
    for r in records:
        for e in r["relationships"]:
            src = endpoint(e, "source", r)
            dst = endpoint(e, "target", r, owner=src)
            if src == dst:
                review.append({"issue": f"self-loop dropped ({e['rel_type']})", "a": e["source"], "b": e["target"]})
                continue
            if e["rel_type"] == "PARTNERS_WITH" and dst < src:
                src, dst = dst, src
            qualifier = e.get("supply_type") or e.get("activity") or ""
            key = (src, e["rel_type"], dst, e["fiscal_year"], qualifier)
            row = edges.setdefault(key, {
                "source_id": src, "rel_type": e["rel_type"], "target_id": dst, "fiscal_year": e["fiscal_year"],
                "qualifier": qualifier, "confidence": 0.0, "evidence": "", "revenue_share_pct": "",
                "is_sole_source": "", "title": "", "chunks": set(), "accessions": set(), "filers": set()})
            row["chunks"].add(r["chunk_id"])
            row["accessions"].add(r["accession"])
            row["filers"].add(r["cik"])
            if e["confidence"] > row["confidence"]:
                row["confidence"], row["evidence"] = e["confidence"], e["evidence"]
            share = e.get("revenue_share_pct")
            if share is not None:
                if row["revenue_share_pct"] not in ("", share):
                    review.append({"issue": "conflicting revenue_share_pct", "a": f"{key}", "b": f"{row['revenue_share_pct']} vs {share}"})
                row["revenue_share_pct"] = share
            row["is_sole_source"] = True if e.get("is_sole_source") else row["is_sole_source"]
            row["title"] = e.get("title") or row["title"]

    for node_id, n in nodes.items():
        # filers use the registry name; everyone else the most frequent spelling (longest on a tie)
        acronym = any(" " in raw for raw in names[node_id])      # prefer a spelled-out name over "JCP"
        best = max(names[node_id].items(), key=lambda kv: (
            (n["label"].upper(), company_key(kv[0])) not in aliases,   # a listed alias ("Kyrocera") comes last
            not (acronym and kv[0].isupper() and len(kv[0]) <= 5), kv[1], len(kv[0])))[0]
        n["name"] = filers[n["cik"]]["name"] if n.get("cik") else best
        n["ticker"] = filers[n["cik"]]["ticker"] if n.get("cik") else ""
        n["aliases"] = " | ".join(sorted(names[node_id]))
        if n["label"] == "Company" and not n["anonymous"] and FACILITY.search(n["name"]):
            review.append({"issue": "looks like a facility, not a company", "a": n["name"], "b": node_id})

    # possible missed merges: one company name starting with another
    keys = sorted((i.split(":", 1)[1], i) for i in nodes if i.startswith("company:"))
    for a, _ in keys:
        for b, _ in keys:
            if b.startswith(a + " "):
                review.append({"issue": "similar names, kept separate", "a": a, "b": b})

    edge_rows = [{**v, "chunks": " ".join(sorted(v["chunks"])), "accessions": " ".join(sorted(v["accessions"])),
                  "filers": " ".join(sorted(v["filers"]))} for _, v in sorted(edges.items(), key=lambda kv: str(kv[0]))]
    merge_rows = [{"label": l, "raw_name": raw, "node_id": i, "mentions": n} for (l, raw, i), n in sorted(merges.items())]
    unique_review = list({tuple(x.values()): x for x in review}.values())
    return sorted(nodes.values(), key=lambda n: n["node_id"]), edge_rows, merge_rows, unique_review


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="claude-sonnet-5-5__v7", help="folder under data/processed/extractions/")
    args = ap.parse_args()
    records = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(EXTRACTIONS / args.model / "*.json")))]
    if not records:
        raise SystemExit(f"No extraction results in {EXTRACTIONS / args.model}")
    nodes, edges, merges, review = resolve(records, load_filers(), load_aliases())
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "nodes.csv", nodes, ["node_id", "label", "name", "ticker", "cik", "anonymous", "aliases"])
    write_csv(OUT / "edges.csv", edges, ["source_id", "rel_type", "target_id", "fiscal_year", "qualifier", "confidence",
                                          "revenue_share_pct", "is_sole_source", "title", "evidence", "chunks",
                                          "accessions", "filers"])
    write_csv(OUT / "merges.csv", merges, ["label", "raw_name", "node_id", "mentions"])
    write_csv(OUT / "review.csv", review, ["issue", "a", "b"])
    print(f"nodes {len(nodes)} {dict(Counter(n['label'] for n in nodes))}")
    print(f"edges {len(edges)}; review items {len(review)} -> {OUT}")


if __name__ == "__main__":
    main()
