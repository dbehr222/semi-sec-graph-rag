from retrieval.ask import context
from retrieval.search import Result, fuse, link, rank_facts

NODES = [
    {"id": "cik:1", "label": "Company", "name": "APPLIED MATERIALS INC /DE", "ticker": "AMAT", "aliases": ["Applied Materials"]},
    {"id": "cik:2", "label": "Company", "name": "NVIDIA CORP", "ticker": "NVDA", "aliases": []},
    {"id": "r", "label": "RiskCategory", "name": "EXPORT_CONTROLS"},
    {"id": "anon", "label": "Company", "name": "Customer A", "anonymous": True},
]


def row(sid, tid, year, rel="SUPPLIER_OF", chunk="c"):
    return {"sid": sid, "source": sid, "rel": rel, "tid": tid, "target": tid, "qualifier": "EQUIPMENT",
            "year": year, "evidence": f"quote {year}", "chunk_ids": [f"{chunk}{year}"], "share": None}


def test_linking_handles_suffixes_tickers_and_risk_wording():
    got = {n["id"] for n in link("Do applied materials and NVDA face export controls? What about Customer A?", NODES)}
    assert got == {"cik:1", "cik:2", "r"}
    assert link("What is the nvda-like outlook?", NODES) == []      # tickers are case-sensitive


def test_facts_merge_years_and_shared_neighbours_come_first():
    rows = [row("a", "company:x", 2025), row("a", "company:tsmc", 2024), row("a", "company:tsmc", 2025),
            row("company:tsmc", "b", 2025)]
    facts = rank_facts(rows, {"a", "b"}, {"SUPPLIER_OF"})
    assert facts[-1].target == "company:x"                          # not a link between the two
    both = next(f for f in facts if (f.source, f.target) == ("a", "company:tsmc"))
    assert both.years == [2024, 2025] and both.evidence == "quote 2025" and both.chunk_ids[0] == "c2025"


def test_fusion_rewards_items_in_both_rankings_and_context_lists_citable_ids():
    assert fuse(["a", "b", "c"], ["c", "d"])[0] == "c"
    fact = rank_facts([row("a", "b", 2025)], {"a"}, set())[0]
    text, shown = context(Result(facts=[fact], passages=[
        {"chunk_id": "p1", "ticker": "T", "section_path": "10-K/2025/Item1", "body": "body"}]))
    assert shown == {"p1", "c2025"} and "id c2025" in text


def test_one_busy_company_does_not_fill_the_list():
    rows = [row("a", f"r{i}", 2025, rel="EXPOSED_TO_RISK") for i in range(5)] + [row("b", "r9", 2025, rel="EXPOSED_TO_RISK")]
    assert {f.source for f in rank_facts(rows, {"a", "b"}, set())[:2]} == {"a", "b"}
