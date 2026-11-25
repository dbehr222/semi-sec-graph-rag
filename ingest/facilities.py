"""Make bulleted facility lists readable for the extractor.

10-Ks often list sites as a bulleted heading followed by locations:

    •Sales, Warehouse, and Logistics
    Hong Kong, Shanghai, ... and Xiamen, China
    Milan, Italy
    Singapore

A chunk can start in the middle of such a list, so a location line may sit far from its
heading. `facility_headings` finds, per section, which heading governs each location line;
`annotate_chunk` returns a model-facing copy of a chunk with a prefix on those lines:

    ⟦Facility type: Sales, Warehouse, and Logistics⟧ Milan, Italy

The stored chunk text, offsets and chunk_ids are never changed: the annotated copy is an extra
`text_annotated` field. The ⟦ ⟧ brackets never occur in filings and are easy to strip.
"""
from __future__ import annotations

import re

BULLET = re.compile(r"^[•·▪◦\-\*]\s*")
MAX_HEADING_CHARS = 60
MAX_LOCATION_CHARS = 110
ANNOTATION = "⟦Facility type: {heading}⟧ "
ANNOTATION_RE = re.compile(r"⟦[^⟧\n]*⟧\s*")


def _is_heading(text: str) -> bool:
    # two+ words, short, no digits ("Less than 10%"), and not a sentence fragment
    return (len(text.split()) >= 2 and len(text) <= MAX_HEADING_CHARS
            and not re.search(r"\d", text) and not re.search(r"[.;:,]$", text))


def facility_headings(text: str) -> dict[int, str]:
    """{start offset of a location line: heading it is listed under}, for one section's text."""
    result: dict[int, str] = {}
    heading: str | None = None
    pos = 0
    for raw in text.split("\n"):
        start, pos = pos, pos + len(raw) + 1
        line = raw.strip()
        if not line:
            continue
        m = BULLET.match(line)
        if m:
            candidate = line[m.end():].strip()
            heading = candidate if _is_heading(candidate) else None
            continue
        if heading and len(line) <= MAX_LOCATION_CHARS and not re.search(r"[.;]$", line):
            result[start + (len(raw) - len(raw.lstrip()))] = heading
        else:
            heading = None  # a sentence or a long line ends the list
    return result


def annotate_chunk(chunk_text: str, chunk_start: int, headings: dict[int, str]) -> str | None:
    """Chunk text with a facility-type prefix on each location line, or None if nothing to add."""
    inserts = [(off - chunk_start, h) for off, h in headings.items()
               if chunk_start <= off < chunk_start + len(chunk_text)]
    if not inserts:
        return None
    out = chunk_text
    for rel, heading in sorted(inserts, reverse=True):
        out = out[:rel] + ANNOTATION.format(heading=heading) + out[rel:]
    return out


def strip_annotations(text: str) -> str:
    return ANNOTATION_RE.sub("", text)
