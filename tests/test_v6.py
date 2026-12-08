import json
import re
from types import SimpleNamespace as NS

import pytest

from extract import geo, run_extraction as rx
from extract.ontology import RISK_CATEGORY_NAMES, LLMExtraction

FILER = {"cik": "0000000001", "ticker": "TEST", "name": "TEST CORP"}


# -- geography normalization ---------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("Hsinchu, Taiwan", "Taiwan"), ("California", "United States"), ("Boise, ID", "United States"),
    ("Oldham, England", "United Kingdom"), ("Scotland", "United Kingdom"), ("Great Britain", "United Kingdom"),
    ("Korea", "South Korea"), ("Seongnam-si, South Korea", "South Korea"), ("Penang", "Malaysia"),
    ("Hong Kong", "China"), ("China (including Hong Kong)", "China"), ("the U.K.", "United Kingdom"), ("U.S.", "United States"),
    ("Shanghai, Chengdu, and Wuxi, China", "China"), ("San Jose, Costa Rica", "Costa Rica"), ("Santa Clara", "United States"),
    ("Taiwan", "Taiwan"), ("Asia", "Asia"), ("EMEA", "EMEA"),           # countries and broad regions pass through
    ("Atlantis", "Atlantis"), ("", ""),                                   # unknown: never guess
])
def test_normalize_place(name, expected):
    assert geo.normalize_place(name) == expected


def _ext(entities, rels):
    return {"entities": entities, "relationships": rels}


def _geo_rel(target, activity, conf=0.7):
    return {"source": "TEST CORP", "source_type": "COMPANY", "rel_type": "OPERATES_IN", "target": target,
            "target_type": "GEOGRAPHY", "evidence": f"facility in {target}", "confidence": conf, "activity": activity}


COMPANY = {"type": "COMPANY", "canonical_name": "TEST CORP", "mentioned_as": [], "is_anonymous": False}


def _geo_ent(name):
    return {"type": "GEOGRAPHY", "canonical_name": name, "mentioned_as": [], "is_anonymous": False}


def test_normalize_dicts_merges_edges_that_collapse_to_the_same_country_and_activity():
    ents = [COMPANY, _geo_ent("England"), _geo_ent("Scotland"), _geo_ent("Taiwan")]
    rels = [_geo_rel("England", "MANUFACTURING", 0.6), _geo_rel("Scotland", "MANUFACTURING", 0.9),
            _geo_rel("Scotland", "RND"), _geo_rel("Taiwan", "SALES")]
    e, r, log = geo.normalize_dicts(ents, rels)
    uk = [x for x in r if x["target"] == "United Kingdom"]
    assert sorted(x["activity"] for x in uk) == ["MANUFACTURING", "RND"]          # one edge per (country, activity)
    assert [x["confidence"] for x in uk if x["activity"] == "MANUFACTURING"] == [0.9]   # higher confidence kept
    assert [x["canonical_name"] for x in e if x["type"] == "GEOGRAPHY"] == ["United Kingdom", "Taiwan"]
    assert set(next(x for x in e if x["canonical_name"] == "United Kingdom")["mentioned_as"]) == {"England", "Scotland"}
    assert {"from": "England", "to": "United Kingdom"} in log


def test_normalize_extraction_keeps_the_result_valid_and_ignores_non_geography():
    ext = LLMExtraction.model_validate(_ext(
        [COMPANY, _geo_ent("Santa Clara, California")], [_geo_rel("Santa Clara, California", "HEADQUARTERS")]))
    out, log = geo.normalize_extraction(ext)
    assert out.relationships[0].target == "United States" and log
    # a COMPANY whose name looks like a place is never touched
    ext2 = LLMExtraction.model_validate(_ext([{**COMPANY, "canonical_name": "Georgia Pacific"}], []))
    assert geo.normalize_extraction(ext2)[0].entities[0].canonical_name == "Georgia Pacific"


# -- v6 prompt -----------------------------------------------------------------

def test_v6_extends_v5_and_carries_the_three_pattern_rules():
    v5 = rx.system_blocks(FILER, "v5", 2026)[0]["text"]
    v6 = rx.system_blocks(FILER, "v6", 2026)[0]["text"]
    assert v6.startswith(v5) and v6 != v5
    assert "v6-draft1" in rx.PROMPT_ADDENDA and rx.PROMPT_ADDENDA["v6-draft1"] != rx.PROMPT_ADDENDA["v6"]
    added = v6[len(v5):]
    assert "FILER AS SUPPLIER TO NAMED CUSTOMERS" in added and "Acme, Borealis and Cobalt" in added
    assert "four or more different hazards" in added and "nearest-sounding category" in added and "This limit is only about EXPOSED_TO_RISK" in added
    assert "PARTNERS_WITH is only between companies" in added
    assert "FISCAL YEAR OF THIS FILING: FY2026" in rx.system_blocks(FILER, "v6", 2026)[1]["text"]


def test_v6_rules_contain_no_names_from_the_first_held_out_set():
    """The v6 text must come from patterns, not from the 15 chunks it was diagnosed on."""
    added = rx._V6_RULES
    held_out = [json.loads(l) for l in open("data/gold/heldout/heldout_gold.jsonl")]
    tokens = set()
    for row in held_out:
        for e in row["edges"]:
            for end in (e["source"], e["target"]):
                for name in (end if isinstance(end, list) else [end]):
                    if name in RISK_CATEGORY_NAMES:      # ontology vocabulary, shared by every version
                        continue
                    tokens |= {w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", name)}
    stop = {"Inc", "Corporation", "Technology", "Technologies", "Semiconductors", "Holdings", "Company", "Customer", "Limited"}
    leaked = sorted(t for t in tokens - stop if re.search(rf"\b{re.escape(t)}\b", added))
    assert leaked == [], f"v6 rules mention held-out names: {leaked}"
    for name in ("Apple", "Aptiv", "Bosch", "Avnet", "Visteon", "Idaho", "Penang", "Sotomayor", "Kuala"):
        assert name not in added


# -- geography is normalized at run time only for v6 ---------------------------------

class _Resp:
    def __init__(self, payload):
        self.stop_reason = "tool_use"; self.model = "m"; self.stop_details = None
        self.content = [NS(type="tool_use", name=rx.TOOL_NAME, id="t1", input=payload)]
        self.usage = NS(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0)


class _Client:
    def __init__(self, payload): self.payload = payload; self.calls = 0; self.messages = NS(create=self._c); self.beta = NS(messages=NS(create=self._c))
    def _c(self, **kw): self.calls += 1; return _Resp(self.payload)


def _run(tmp_path, monkeypatch, version):
    monkeypatch.setattr(rx, "CACHE_DIR", tmp_path / "cache")
    chunk = {"chunk_id": "c1", "cik": "0000000001", "ticker": "TEST", "accession": "0-0-1", "fiscal_year": 2026,
             "section_path": "10-K/2026/Item1", "text": "We have a facility in Hsinchu, Taiwan and one in Santa Clara, California."}
    rel = lambda t, ev: {**_geo_rel(t, "MANUFACTURING"), "evidence": ev}
    payload = _ext([COMPANY, _geo_ent("Hsinchu, Taiwan"), _geo_ent("Santa Clara, California")],
                   [rel("Hsinchu, Taiwan", "facility in Hsinchu, Taiwan"), rel("Santa Clara, California", "one in Santa Clara, California")])
    args = NS(model="claude-sonnet-5-5", prompt_version=version, effort="medium", max_retries=2, no_fallback=True)
    return rx.process_chunk(_Client(payload), chunk, FILER, args)


def test_v6_normalizes_geography_in_code_but_v5_does_not(tmp_path, monkeypatch):
    v6 = _run(tmp_path / "a", monkeypatch, "v6")
    assert sorted(r["target"] for r in v6["relationships"]) == ["Taiwan", "United States"]
    assert len(v6["geo_normalized"]) == 4          # 2 entities + 2 edge targets
    v5 = _run(tmp_path / "b", monkeypatch, "v5")
    assert sorted(r["target"] for r in v5["relationships"]) == ["Hsinchu, Taiwan", "Santa Clara, California"]
    assert v5["geo_normalized"] == []


# -- v6.1: bulleted risk lists ---------------------------------------------------------

def _ngrams(text, n=5):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def test_v61_is_v6_plus_one_rule_and_v6_is_untouched():
    v6 = rx.system_blocks(FILER, "v6", 2026)[0]["text"]
    v61 = rx.system_blocks(FILER, "v6.1", 2026)[0]["text"]
    assert v61.startswith(v6) and v61 != v6
    added = v61[len(v6):]
    assert "BULLETED RISK LISTS" in added and "complete sentence" in added and "list item, not a risk statement" in added
    assert "FISCAL YEAR OF THIS FILING: FY2026" in rx.system_blocks(FILER, "v6.1", 2026)[1]["text"]
    assert {"v6.1"} <= rx.GEO_NORMALIZED_VERSIONS and {"v6.1"} <= rx.ANNOTATED_VERSIONS


def test_v61_wording_is_not_copied_from_the_second_held_out_chunks():
    added = rx._V61_RULES
    chunks = [json.loads(l)["text"] for l in open("data/gold/heldout2/heldout2_gold.template.jsonl")]
    shared = _ngrams(added) & set().union(*(_ngrams(c) for c in chunks))
    assert shared == set(), f"v6.1 rule shares phrases with held-out #2 chunks: {sorted(shared)[:5]}"
    for word in ("cybersecurity", "risks related to"):
        assert word not in added.lower()


# -- v7: countries only, capacity rule -----------------------------------------------

def test_v7_is_countries_only_in_both_places_and_adds_the_capacity_rule():
    v6 = rx.PROMPT_ADDENDA["v6"]; v61 = rx.PROMPT_ADDENDA["v6.1"]; v7 = rx.PROMPT_ADDENDA["v7"]
    assert "broad region" in v61 and "broad region" not in v7                        # both region allowances are gone
    assert "never a region such as Asia or Europe" in v7 and "Never emit a region" in v7
    assert "a sentence about not getting enough supply" in v7.lower() and "counts as CAPACITY_SUPPLY_CONSTRAINT" in v7
    for later in (rx._V3_RULES, rx._V4_RULES, rx._V6_RULES, rx._V61_RULES):          # everything else is carried over
        assert later in v7
    assert rx.system_blocks(FILER, "v6.1", 2026)[0]["text"] != rx.system_blocks(FILER, "v7", 2026)[0]["text"]
    assert "v7" in rx.COUNTRIES_ONLY_VERSIONS and "v6.1" not in rx.COUNTRIES_ONLY_VERSIONS


def test_v7_added_wording_is_not_copied_from_any_labeled_chunk():
    added = rx._V7_RULES + rx._V5_RULES_COUNTRIES[len(rx._V5_RULES_COUNTRIES) - 400:]
    texts = [json.loads(l)["text"] for f in ("data/gold/pilot_gold.jsonl", "data/gold/heldout/heldout_gold.jsonl",
                                              "data/gold/heldout2/heldout2_gold.jsonl") for l in open(f)]
    shared = _ngrams(rx._V7_RULES) & set().union(*(_ngrams(t) for t in texts))
    assert shared == set(), f"v7 capacity rule shares phrases with labeled chunks: {sorted(shared)[:5]}"


def test_drop_regions_removes_region_edges_and_entities_only_when_asked():
    ents = [COMPANY, _geo_ent("Asia"), _geo_ent("Taiwan")]
    rels = [_geo_rel("Asia", "MANUFACTURING"), _geo_rel("Taiwan", "MANUFACTURING")]
    e, r, log = geo.normalize_dicts(ents, rels, drop_regions=True)
    assert [x["target"] for x in r] == ["Taiwan"] and [x["canonical_name"] for x in e if x["type"] == "GEOGRAPHY"] == ["Taiwan"]
    assert {"dropped": "Asia"} in log
    e2, r2, _ = geo.normalize_dicts(ents, rels)                                      # default keeps regions
    assert [x["target"] for x in r2] == ["Asia", "Taiwan"]


def test_v7_drops_regions_at_run_time_but_v6_keeps_them(tmp_path, monkeypatch):
    def run(version, sub):
        monkeypatch.setattr(rx, "CACHE_DIR", tmp_path / sub)
        chunk = {"chunk_id": "c1", "cik": "0000000001", "ticker": "TEST", "accession": "0-0-1", "fiscal_year": 2026,
                 "section_path": "10-K/2026/Item1", "text": "We manufacture in Asia and operate a fab in Taiwan."}
        rel = lambda t, ev: {**_geo_rel(t, "MANUFACTURING"), "evidence": ev}
        payload = _ext([COMPANY, _geo_ent("Asia"), _geo_ent("Taiwan")],
                       [rel("Asia", "We manufacture in Asia"), rel("Taiwan", "a fab in Taiwan")])
        args = NS(model="claude-sonnet-5-5", prompt_version=version, effort="medium", max_retries=2, no_fallback=True)
        return rx.process_chunk(_Client(payload), chunk, FILER, args)
    assert sorted(r["target"] for r in run("v6.1", "a")["relationships"]) == ["Asia", "Taiwan"]
    assert [r["target"] for r in run("v7", "b")["relationships"]] == ["Taiwan"]
