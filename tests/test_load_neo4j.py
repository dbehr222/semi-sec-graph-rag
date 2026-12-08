import pytest

from extract import load_neo4j as nj

NODES = [
    {"node_id": "cik:1", "label": "Company", "name": "NVIDIA CORP", "ticker": "NVDA", "cik": "1", "anonymous": "False", "aliases": "NVIDIA | NVIDIA CORP"},
    {"node_id": "company:samsung", "label": "Company", "name": "Samsung", "ticker": "", "cik": "", "anonymous": "False", "aliases": "Samsung"},
]


def edge(**kw):
    return {"source_id": "company:samsung", "rel_type": "SUPPLIER_OF", "target_id": "cik:1", "fiscal_year": "2025",
            "qualifier": "FOUNDRY", "confidence": "0.9", "revenue_share_pct": "", "is_sole_source": "", "title": "",
            "evidence": "quote", "chunks": "c1 c2", "accessions": "a1", "filers": "1", **kw}


def labels(nodes):
    return {n["node_id"]: label for label, rows in nodes.items() for n in rows}


def test_rows_are_typed_and_qualifier_is_named():
    nodes = nj.node_rows(NODES)
    assert len(nodes["RiskCategory"]) == len(nj.RISK_CATEGORY_NAMES)
    rows = nj.edge_rows([edge()], labels(nodes))[("Company", "SUPPLIER_OF", "Company")]
    assert rows[0]["fiscal_year"] == 2025 and rows[0]["qualifier"] == "FOUNDRY"
    assert rows[0]["props"]["supply_type"] == "FOUNDRY" and rows[0]["props"]["source_chunk_ids"] == ["c1", "c2"]
    assert rows[0]["props"]["revenue_share_pct"] is None


@pytest.mark.parametrize("bad", [{"rel_type": "X]->() DELETE (n"}, {"target_id": "cik:999"}])
def test_unknown_types_and_dangling_edges_are_rejected(bad):
    with pytest.raises(ValueError):
        nj.edge_rows([edge(**bad)], labels(nj.node_rows(NODES)))
    with pytest.raises(ValueError):
        nj.node_rows([{**NODES[0], "label": "Evil) DETACH DELETE (n"}])


def test_delete_happens_only_with_replace_and_merge_key_includes_year_and_qualifier():
    class Tx:
        def __init__(self): self.queries = []
        def run(self, query, **kw): self.queries.append(query)

    nodes = nj.node_rows(NODES)
    edges = nj.edge_rows([edge()], labels(nodes))
    keep, wipe = Tx(), Tx()
    nj.write_graph(keep, nodes, edges, [], replace=False)
    nj.write_graph(wipe, nodes, edges, [], replace=True)
    assert not any("DELETE" in q for q in keep.queries) and any("DETACH DELETE" in q for q in wipe.queries)
    assert any("{fiscal_year: row.fiscal_year, qualifier: row.qualifier}" in q for q in keep.queries)
