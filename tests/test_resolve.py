from extract.resolve import load_aliases, resolve

FILERS = {"0000000001": {"name": "NVIDIA CORP", "ticker": "NVDA"},
          "0000000002": {"name": "DIODES INC /DEL/", "ticker": "DIOD"}}


def ent(name, type_="COMPANY", mentioned=(), anon=False):
    return {"type": type_, "canonical_name": name, "mentioned_as": list(mentioned), "is_anonymous": anon}


def rel(src, rel_type, dst, st="COMPANY", dt="COMPANY", **kw):
    return {"source": src, "source_type": st, "rel_type": rel_type, "target": dst, "target_type": dt,
            "confidence": 0.8, "evidence": "quoted text", "fiscal_year": 2025, **kw}


def record(rels, entities=(), cik="0000000001", chunk="c1", fy=2025):
    ents = list(entities) or [ent(r[s], r[f"{s}_type"]) for r in rels for s in ("source", "target")]
    return {"cik": cik, "ticker": FILERS[cik]["ticker"], "fiscal_year": fy, "accession": f"a-{fy}",
            "chunk_id": chunk, "entities": ents, "relationships": rels}


def run(*records):
    return resolve(list(records), FILERS, load_aliases())


def test_spellings_merge_and_filer_gets_its_cik():
    nodes, edges, _, _ = run(
        record([rel("Samsung", "SUPPLIER_OF", "NVIDIA Corporation", supply_type="FOUNDRY")]),
        record([rel("Samsung Electronics Co., Ltd.", "SUPPLIER_OF", "NVIDIA CORP", supply_type="FOUNDRY")], chunk="c2"))
    assert {n["node_id"] for n in nodes} == {"company:samsung electronics", "cik:0000000001"}
    assert len(edges) == 1 and edges[0]["chunks"] == "c1 c2"


def test_supply_type_keeps_two_roles_apart():
    _, edges, _, _ = run(record([rel("Samsung", "SUPPLIER_OF", "NVIDIA", supply_type=t) for t in ("FOUNDRY", "COMPONENTS")]))
    assert sorted(e["qualifier"] for e in edges) == ["COMPONENTS", "FOUNDRY"]


def test_anonymous_customers_stay_scoped_to_filer_and_year():
    def one(cik, fy):
        name = "Direct Customer A"
        filer = FILERS[cik]["name"]
        return record([rel(filer, "SUPPLIER_OF", name, supply_type="FINISHED_PRODUCTS")],
                      [ent(filer), ent(name, anon=True)], cik=cik, fy=fy, chunk=f"{cik}{fy}")
    nodes, _, _, _ = run(one("0000000001", 2024), one("0000000001", 2025), one("0000000002", 2025))
    assert sum(bool(n["anonymous"]) for n in nodes) == 3


def test_text_alias_merges_but_never_across_an_acquisition():
    nodes, _, _, _ = run(record([rel("Jiyuan Crystal Ltd.", "SUPPLIER_OF", "NVIDIA", supply_type="MATERIALS")],
                                [ent("Jiyuan Crystal Ltd.", mentioned=["JCP"]), ent("NVIDIA")]),
                         record([rel("JCP", "SUPPLIER_OF", "NVIDIA", supply_type="MATERIALS")], chunk="c2"))
    assert len(nodes) == 2
    nodes, edges, _, review = run(record([rel("Acme", "ACQUIRED", "Acme Fab Unit")],
                                         [ent("Acme", mentioned=["Acme Fab Unit"]), ent("Acme Fab Unit")]))
    assert len(nodes) == 2 and len(edges) == 1 and any("not merged" in r["issue"] for r in review)


def test_people_and_products_merge_within_one_company():
    nodes, _, _, _ = run(record([
        rel("Teri Little", "OFFICER_OF", "NVIDIA", st="PERSON"), rel("Ms. Little", "OFFICER_OF", "NVIDIA", st="PERSON"),
        rel("NVIDIA", "OFFERS", "NVIDIA DRIVE", dt="PRODUCT"), rel("NVIDIA", "OFFERS", "DRIVE", dt="PRODUCT")]))
    assert sorted(n["label"] for n in nodes) == ["Company", "Person", "Product"]


def test_numbered_customer_joins_the_labeled_one_only_when_share_and_position_agree():
    def one(name, share, chunk):
        return record([rel("NVIDIA CORP", "SUPPLIER_OF", name, supply_type="FINISHED_PRODUCTS", revenue_share_pct=share)],
                      [ent("NVIDIA CORP"), ent(name, anon=True)], chunk=chunk)
    nodes, edges, _, _ = run(one("Direct Customer A", 12, "c1"), one("Customer 1 (NVIDIA CORP FY2025)", 12, "c2"),
                             one("Customer 2 (NVIDIA CORP FY2025)", 11, "c3"))
    assert sum(bool(n["anonymous"]) for n in nodes) == 2 and len(edges) == 2
    nodes, _, _, _ = run(one("Customer A", 13, "c1"), one("Customer 1 (NVIDIA CORP FY2025)", 22, "c2"))
    assert sum(bool(n["anonymous"]) for n in nodes) == 2
