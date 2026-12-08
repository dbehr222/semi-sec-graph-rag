"""Hybrid retrieval: graph facts from Neo4j plus passages from pgvector, joined on chunk_id.

1. Link names in the question to graph nodes (companies, products, countries, risk categories).
2. Fetch the relationships around those nodes; rank those that connect several of them first.
3. Search passages by embedding similarity.
4. Fuse the passages the graph cites with the similar ones (reciprocal rank fusion).
No LLM is involved here, so retrieval costs nothing and is repeatable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from extract.ontology import normalize_name

# question wording -> relationship types worth fetching
INTENTS = {
    "SUPPLIER_OF": r"suppl|foundr|fabricat|customer|sells? to|buys?\b|source[sd]?\b|manufactures? for",
    "COMPETES_WITH": r"compet|rival",
    "EXPOSED_TO_RISK": r"risk|exposed|exposure|threat",
    "ACQUIRED": r"acqui|bought|merger",
    "OPERATES_IN": r"operat|located|facilit|headquarter|manufactur\w* in|where\b",
    "PARTNERS_WITH": r"partner|joint venture|alliance",
    "OFFERS": r"product|offer",
    "OFFICER_OF": r"officer|\bceo\b|\bcfo\b|executive|who (runs|leads)",
}
RISK_WORDS = {
    "EXPORT_CONTROLS": r"export (control|restriction|licens)", "CHINA_GEOPOLITICAL": r"china risk|geopolitic",
    "TAIWAN_CONCENTRATION": r"taiwan (risk|concentration)", "TARIFFS_TRADE": r"tariff|trade war",
    "CUSTOMER_CONCENTRATION": r"customer concentration", "SUPPLIER_CONCENTRATION": r"single.source|sole.source|supplier concentration",
    "CAPACITY_SUPPLY_CONSTRAINT": r"shortage|capacity constraint|supply constraint", "CYBERSECURITY": r"cyber",
    "NATURAL_DISASTER_CLIMATE": r"earthquake|natural disaster|climate", "IP_LITIGATION": r"litigation|patent",
    "AI_DEMAND_DEPENDENCE": r"\bai demand", "TALENT_RETENTION": r"talent|retain employees",
    "FX_INTEREST_RATES": r"currency|exchange rate|interest rate", "CYCLICALITY_INVENTORY": r"cyclical|inventory",
}
MAX_FACTS = 30
MAX_PASSAGES = 8


@dataclass
class Fact:
    source: str
    rel: str
    target: str
    qualifier: str
    years: list
    evidence: str
    chunk_ids: list
    share: float | None = None
    share_year: int | None = None
    touched: int = 0          # how many of the question's nodes it connects to

    def line(self) -> str:
        detail = ", ".join(x for x in (self.qualifier.lower(), f"{self.share:g}% of revenue in FY{self.share_year}" if self.share else "") if x)
        years = ", ".join(f"FY{y}" for y in self.years)
        return f"{self.source} -[{self.rel}{f' ({detail})' if detail else ''}]-> {self.target}  [{years}]"


@dataclass
class Result:
    linked: list = field(default_factory=list)
    facts: list = field(default_factory=list)
    passages: list = field(default_factory=list)    # dicts with chunk_id, ticker, section_path, body, via


def link(question: str, nodes: list[dict]) -> list[dict]:
    """Graph nodes named in the question. Tickers match case-sensitively; names ignore case and legal suffixes."""
    found = []
    for n in nodes:
        if n.get("anonymous"):
            continue
        if n["label"] == "RiskCategory":
            if re.search(RISK_WORDS.get(n["name"], r"(?!)"), question, re.I):
                found.append(n)
            continue
        if n.get("ticker") and re.search(rf"\b{re.escape(n['ticker'])}\b", question):
            found.append(n)
            continue
        names = {n["name"], *(n.get("aliases") or [])}
        if n["label"] == "Company":
            names |= {normalize_name(re.sub(r"/[A-Za-z]{2,4}/?", " ", x)) for x in names}
        if any(len(x) >= 4 and re.search(rf"(?<!\w){re.escape(x)}(?!\w)", question, re.I) for x in names):
            found.append(n)
    return found


def rank_facts(rows: list[dict], ids: set[str], intents: set[str]) -> list[Fact]:
    """One fact per (source, type, target, qualifier) with its years; best first."""
    grouped: dict[tuple, Fact] = {}
    for r in sorted(rows, key=lambda r: -r["year"]):          # newest first, so its evidence is kept
        key = (r["sid"], r["rel"], r["tid"], r["qualifier"])
        fact = grouped.get(key)
        if not fact:
            fact = grouped[key] = Fact(r["source"], r["rel"], r["target"], r["qualifier"], [], r["evidence"], [],
                                       r.get("share"), len({r["sid"], r["tid"]} & ids))
        if r.get("share") and not fact.share_year:            # the newest year that states a share
            fact.share, fact.share_year = r["share"], r["year"]
        fact.years = sorted({*fact.years, r["year"]})
        fact.chunk_ids += [c for c in r["chunk_ids"] if c not in fact.chunk_ids]
    # Order: asked-for relationship types; facts joining two asked-about nodes; then companies that link
    # several of them ("what connects A and B"). Within a tier, take turns so one company can't fill the list.
    reach: dict[str, set] = {}
    for sid, _, tid, _ in grouped:
        for asked, other in ((sid, tid), (tid, sid)):
            if asked in ids:
                reach.setdefault(other, set()).add(asked)

    def tier(key: tuple) -> tuple:
        sid, rel, tid, _ = key
        bridge = any(len(reach.get(x, ())) > 1 and x.startswith(("cik:", "company:")) for x in (sid, tid) if x not in ids)
        return rel in intents, grouped[key].touched, bridge

    ordered: list[Fact] = []
    for level in sorted({tier(k) for k in grouped}, reverse=True):
        queues: dict[str, list] = {}
        for k in sorted((k for k in grouped if tier(k) == level), key=lambda k: -max(grouped[k].years)):
            queues.setdefault(k[0] if k[0] in ids else k[2], []).append(grouped[k])
        ordered += interleave(list(queues.values()))
    return ordered


def interleave(lists: list[list]) -> list:
    """First of each, then second of each, and so on."""
    return [lst[i] for i in range(max(map(len, lists), default=0)) for lst in lists if i < len(lst)]


def fuse(*rankings: list[str], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1 / (k + position)
    return sorted(scores, key=lambda i: (-scores[i], i))


NODE_QUERY = """MATCH (n) WHERE NOT n:Filing
RETURN n.node_id AS id, labels(n)[0] AS label, n.name AS name, n.ticker AS ticker, n.cik AS cik,
       n.aliases AS aliases, n.anonymous AS anonymous"""
FACT_QUERY = """MATCH (a)-[r]->(b) WHERE type(r) <> 'FILED' AND (a.node_id IN $ids OR b.node_id IN $ids)
  AND (size($types) = 0 OR type(r) IN $types) AND (size($years) = 0 OR r.fiscal_year IN $years)
RETURN a.node_id AS sid, a.name AS source, type(r) AS rel, b.node_id AS tid, b.name AS target,
       r.qualifier AS qualifier, r.fiscal_year AS year, r.evidence AS evidence,
       r.source_chunk_ids AS chunk_ids, r.revenue_share_pct AS share"""


def search(question: str, driver, conn, use_graph: bool = True) -> Result:
    from retrieval.store import embedder

    nodes = [r.data() for r in driver.execute_query(NODE_QUERY).records]
    result = Result(linked=link(question, nodes))
    years = sorted({int(y) for y in re.findall(r"\b(?:FY)?(20\d\d)\b", question)})
    ciks = [n["cik"] for n in result.linked if n.get("cik")]
    filers = [r[0] for r in conn.execute("SELECT DISTINCT cik FROM chunks").fetchall()]
    ciks = [c for c in ciks if c.zfill(10) in filers]

    vector = next(iter(embedder().query_embed(question)))
    def nearest(companies: list[str]) -> list[str]:
        return [r[0] for r in conn.execute(
            "SELECT chunk_id FROM chunks WHERE (cardinality(%s::text[]) = 0 OR cik = ANY(%s)) "
            "AND (cardinality(%s::int[]) = 0 OR fiscal_year = ANY(%s)) ORDER BY embedding <=> %s LIMIT 20",
            (companies, companies, years, years, vector)).fetchall()]

    # naming two companies means wanting both, so each is searched separately
    similar = interleave([nearest([c]) for c in ciks]) if len(ciks) > 1 else nearest(ciks)

    cited: list[str] = []
    if use_graph and result.linked:
        ids = {n["id"] for n in result.linked}
        intents = {rel for rel, pattern in INTENTS.items() if re.search(pattern, question, re.I)}
        if any(n["label"] == "RiskCategory" for n in result.linked):
            intents.add("EXPOSED_TO_RISK")
        rows = [r.data() for r in driver.execute_query(FACT_QUERY, ids=list(ids), types=list(intents),
                                                       years=years).records]
        result.facts = rank_facts(rows, ids, intents)[:MAX_FACTS]
        cited = [f.chunk_ids[0] for f in result.facts]        # newest citation of each fact, in rank order
        cited = list(dict.fromkeys(cited))

    order = fuse(similar, cited)
    rows = conn.execute("SELECT chunk_id, ticker, section_path, body FROM chunks WHERE chunk_id = ANY(%s)",
                        (order,)).fetchall()
    by_id = {r[0]: r for r in rows}
    seen_text = set()
    for cid in order:
        if cid not in by_id:
            continue
        _, ticker, path, body = by_id[cid]
        fingerprint = (ticker, path.rsplit("/", 1)[-1], re.sub(r"\W|\d", "", body)[:200])
        if fingerprint in seen_text:                          # the same passage repeated in another year
            continue
        seen_text.add(fingerprint)
        via = "+".join(name for name, ranking in (("vector", similar[:MAX_PASSAGES]), ("graph", cited)) if cid in ranking)
        result.passages.append({"chunk_id": cid, "ticker": ticker, "section_path": path, "body": body,
                                "via": via or "vector"})
        if len(result.passages) == MAX_PASSAGES:
            break
    return result
