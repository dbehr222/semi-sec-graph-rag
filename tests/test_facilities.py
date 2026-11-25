import json

from extract import run_extraction as rx
from ingest import chunk, sections
from ingest.facilities import annotate_chunk, facility_headings, strip_annotations

# FY2025 style: blank-line paragraphs. FY2024 style (after the <br> fix): one location per line.
TABLE_PARAS = (
    "We operate from the following locations:\n\n•Corporate Headquarters\n\nPlano, Texas, United States\n\n"
    "•Wafer Fabrication\n\nShanghai and Wuxi, China\n\nOldham, England\n\n"
    "•Sales, Warehouse, and Logistics\n\nHong Kong, Shanghai, and Xiamen, China\n\nMilan, Italy\n\nSingapore\n\n"
    "The Company’s manufacturing facilities have achieved certifications in ISO 9001:2015 standards.")
TABLE_LINES = (
    "We operate from the following locations:\n\n•Corporate Headquarters\nPlano, Texas, United States\n\n"
    "•Wafer Fabrication\nShanghai and Wuxi, China\nOldham, England\n\n"
    "•Sales, Warehouse, and Logistics\nHong Kong, Shanghai, and Xiamen, China\nMilan, Italy\nSingapore\n\n"
    "The Company’s manufacturing facilities have achieved certifications in ISO 9001:2015 standards.")


def _by_line(text, heads):
    return {text[o:text.index("\n", o) if "\n" in text[o:] else None]: h for o, h in heads.items()}


def test_headings_attach_to_every_location_in_both_layouts():
    for text in (TABLE_PARAS, TABLE_LINES):
        got = _by_line(text, facility_headings(text))
        assert got["Plano, Texas, United States"] == "Corporate Headquarters"
        assert got["Oldham, England"] == "Wafer Fabrication"
        assert got["Singapore"] == "Sales, Warehouse, and Logistics"
        assert got["Milan, Italy"] == "Sales, Warehouse, and Logistics"
        assert len(got) == 6  # six location lines; the closing sentence is not one


def test_no_false_positives_on_other_bullets():
    text = ("•Less than 10%\n\nCompetition\n\n"                       # numeric heading
            "•Failure to meet the evolving needs of our industry may harm results.\n\nRisks Related to Demand\n\n"  # sentence bullet
            "•Semiconductor Systems\n\nThis segment designs and sells equipment to chipmakers worldwide.\n\n")
    assert facility_headings(text) == {}


def test_annotation_keeps_text_and_offsets_and_survives_chunk_starting_mid_list():
    heads = facility_headings(TABLE_PARAS)
    start = TABLE_PARAS.index("Milan, Italy")           # chunk begins in the middle of the list
    body = TABLE_PARAS[start:]
    ann = annotate_chunk(body, start, heads)
    assert "⟦Facility type: Sales, Warehouse, and Logistics⟧ Milan, Italy" in ann
    assert strip_annotations(ann) == body                # annotation is purely additive
    assert annotate_chunk("No lists here.", 0, heads) is None


def test_chunk_records_keep_ids_and_text_but_add_annotated_copy():
    rec = {"cik": "1", "ticker": "T", "accession": "0-0-0", "fiscal_year": 2025, "form": "10-K",
           "sections": {"Item1": {"text": TABLE_PARAS * 1}}}
    plain = chunk.chunk_filing({**rec, "sections": {"Item1": {"text": TABLE_PARAS}}})
    assert plain and "text_annotated" in plain[0]
    assert strip_annotations(plain[0]["text_annotated"]) == plain[0]["text"]
    assert plain[0]["chunk_id"] == chunk.make_chunk_id("0-0-0", "Item1", plain[0]["start_char"])


def test_br_tags_become_line_breaks_before_parsing():
    html = "<span>Sales, Warehouse, and Logistics<br/></span><span>Milan, Italy<br/>Tokyo, Japan<br>Singapore</span>"
    assert sections.fix_line_breaks(html) == (
        "<span>Sales, Warehouse, and Logistics<br/>\n</span><span>Milan, Italy<br/>\nTokyo, Japan<br/>\nSingapore</span>")


def test_v4_shows_the_tagged_copy_and_checks_evidence_against_it():
    chunk_ = {"chunk_id": "x", "text": "Milan, Italy", "text_annotated": "⟦Facility type: Sales, Warehouse, and Logistics⟧ Milan, Italy",
              "section_path": "10-K/2025/Item1", "fiscal_year": 2025}
    assert rx.model_text(chunk_, "v4") == chunk_["text_annotated"]
    assert rx.model_text(chunk_, "v3") == chunk_["text"]           # older prompts keep the plain text
    assert "Sales, Warehouse, and Logistics⟧ Milan" in rx.user_message(chunk_, rx.model_text(chunk_, "v4"))
    assert "⟦Facility type" in rx.system_blocks({"cik": "1", "ticker": "T", "name": "N"}, "v4", 2025)[0]["text"]
    quote = "⟦Facility type: Sales, Warehouse, and Logistics⟧ Milan, Italy"
    assert quote.lower() in rx.model_text(chunk_, "v4").lower()
