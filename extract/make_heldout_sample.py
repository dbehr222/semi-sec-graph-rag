"""Pick a held-out evaluation set: 12-15 chunks from companies the prompt was never tuned on.

Writes (all under data/gold/heldout/):
  heldout_gold.template.jsonl   same schema as pilot_gold.template.jsonl, "edges": [] to label
  heldout_sample.txt            chunk ids, one per line (the --sample-file for run_extraction)
  selection_report.md           seed, per-company counts, why each chunk was chosen
  FROZEN.txt                    prompt/ontology fingerprints so later edits are detectable

Selection (per company; fixed seed breaks ties and picks the boilerplate chunk):
  a. 2 Item 1 chunks with the most hits for the "outside parties" grep
  b. 1 Item 1A chunk with the most hits for the "concentration / geopolitics" grep
  c. 1 Item 1A chunk with zero hits for both greps (prefers boilerplate topics)
Coverage extras (max 3 extras in total): a customer-revenue-percentage chunk and an
executive-officer listing if the base set has none, then "rich" Item 7 chunks.
Chunks in the pilot sample or the pilot gold are always excluded.

Run:  python -m extract.make_heldout_sample --tickers MU NXPI AVGO
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks"
OUT = ROOT / "data" / "gold" / "heldout"

OUTSIDE = re.compile(r"foundry|supplier|sole source|distributor|compete|competitors|customer|joint venture|acquired", re.I)
GEO = re.compile(r"export|Taiwan|China|tariff|concentrat|single source", re.I)
BOILERPLATE_TOPIC = re.compile(r"cyber|litigation|lawsuit|stock price|share price|dividend|tax|insurance|indemnif", re.I)
CUSTOMER_PCT = re.compile(r"accounted for[^.]{0,80}\d+(\.\d+)?%|\d+(\.\d+)?%[^.]{0,60}of (our |total )?(net )?(revenue|sales)"
                          r"|represented[^.]{0,40}\d+%", re.I)
OFFICER_LIST = re.compile(r"\bage[d]?\s+\d{2}\b|\b\d{2}\s+(President|Chief|Senior Vice|Executive Vice)|information about our executive officers"
                          r"|our executive officers", re.I)
TITLES = re.compile(r"Chief [A-Z][a-z]+ Officer|Senior Vice President|Executive Vice President|President", re.I)
RICH_ITEM7_MIN_HITS = 10
MAX_EXTRAS = 3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hits(rx: re.Pattern, text: str) -> int:
    return len(rx.findall(text))


def terms(rx: re.Pattern, text: str, n: int = 6) -> str:
    c = Counter(m.group(0).lower() for m in rx.finditer(text))
    return ", ".join(f"{t}×{k}" for t, k in c.most_common(n)) or "none"


def section(c: dict) -> str:
    return c["section_path"].rsplit("/", 1)[1]


def load_excluded() -> set[str]:
    ids = {l.split("#")[0].strip() for l in (ROOT / "data" / "pilot_sample.txt").read_text().splitlines()
           if l.strip() and not l.startswith("#")}
    ids |= {json.loads(l)["chunk_id"] for l in (ROOT / "data" / "gold" / "pilot_gold.jsonl").read_text().splitlines() if l.strip()}
    return ids


def pick_top(pool: list[dict], key, k: int, rng: random.Random) -> list[dict]:
    """Highest `key` first; ties broken by a seeded shuffle of a sorted pool (deterministic)."""
    pool = sorted(pool, key=lambda c: c["chunk_id"])
    rng.shuffle(pool)
    return sorted(pool, key=key, reverse=True)[:k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    excluded = load_excluded()
    by_ticker: dict[str, list[dict]] = {t: [] for t in args.tickers}
    for path in sorted(CHUNKS.glob("*.jsonl")):
        for line in path.open():
            c = json.loads(line)
            if c["ticker"] in by_ticker and c["chunk_id"] not in excluded:
                by_ticker[c["ticker"]].append(c)

    chosen: list[dict] = []          # each: chunk dict + "why" + "role"
    taken: set[str] = set()

    def take(c: dict, role: str, why: str) -> None:
        taken.add(c["chunk_id"])
        chosen.append({**c, "role": role, "why": why})

    # ---- base set -------------------------------------------------------------
    for t in args.tickers:
        pool = by_ticker[t]
        item1 = [c for c in pool if section(c) == "Item1"]
        for c in pick_top(item1, lambda c: hits(OUTSIDE, c["text"]), 2, rng):
            take(c, "base", f"(a) Item 1 naming outside parties: {hits(OUTSIDE, c['text'])} hits ({terms(OUTSIDE, c['text'])})")
        item1a = [c for c in pool if section(c) == "Item1A" and c["chunk_id"] not in taken]
        for c in pick_top(item1a, lambda c: hits(GEO, c["text"]), 1, rng):
            take(c, "base", f"(b) Item 1A concentration/geopolitics: {hits(GEO, c['text'])} hits ({terms(GEO, c['text'])})")
        quiet = [c for c in item1a if c["chunk_id"] not in taken and not OUTSIDE.search(c["text"]) and not GEO.search(c["text"])]
        topical = [c for c in quiet if BOILERPLATE_TOPIC.search(c["text"])]
        pool_c = sorted(topical or quiet, key=lambda c: c["chunk_id"])
        if pool_c:
            c = rng.choice(pool_c)
            topic = terms(BOILERPLATE_TOPIC, c["text"], 3)
            take(c, "base", f"(c) Item 1A near-empty boilerplate: 0 hits for both greps; topic terms: {topic}"
                            f"{'' if topical else ' (no topical match; random zero-hit chunk)'}")

    extras = 0
    notes: list[str] = []
    all_pool = [c for t in args.tickers for c in by_ticker[t] if c["chunk_id"] not in taken]

    # ---- coverage extras ---------------------------------------------------------
    has_pct = any(CUSTOMER_PCT.search(c["text"]) for c in chosen)
    if has_pct:
        notes.append("Customer revenue percentage: covered by base chunks "
                     + ", ".join(c["chunk_id"][:8] for c in chosen if CUSTOMER_PCT.search(c["text"])))
    else:
        cand = pick_top([c for c in all_pool if CUSTOMER_PCT.search(c["text"])], lambda c: hits(CUSTOMER_PCT, c["text"]), 1, rng)
        if cand:
            take(cand[0], "extra", f"(extra, coverage) customer revenue percentage: {CUSTOMER_PCT.search(cand[0]['text']).group(0)[:60]!r}")
            extras += 1
    has_officers = any(len(OFFICER_LIST.findall(c["text"])) >= 3 and len(TITLES.findall(c["text"])) >= 3 for c in chosen)
    if has_officers:
        notes.append("Officer/director listing: covered by base chunks")
    else:
        def officer_score(c):
            return (len(re.findall(r"\bage[d]?\s+\d{2}\b|\s\d{2}\s{2,}", c["text"], re.I)), len(TITLES.findall(c["text"])))
        cand = pick_top([c for c in all_pool if len(OFFICER_LIST.findall(c["text"])) >= 2 and len(TITLES.findall(c["text"])) >= 3],
                        officer_score, 1, rng)
        if cand:
            c = cand[0]
            take(c, "extra", f"(extra, coverage) executive officer listing: {len(TITLES.findall(c['text']))} title mentions, "
                             f"{officer_score(c)[0]} ages")
            extras += 1
        else:
            notes.append("No executive-officer listing found in the candidate chunks.")

    # ---- rich extras: Item 7 (MD&A) chunks that name many outside parties -----------
    rich = pick_top([c for c in all_pool if section(c) == "Item7" and c["chunk_id"] not in taken
                     and hits(OUTSIDE, c["text"]) >= RICH_ITEM7_MIN_HITS], lambda c: hits(OUTSIDE, c["text"]), MAX_EXTRAS, rng)
    for c in rich:
        if extras >= MAX_EXTRAS:
            break
        take(c, "extra", f"(extra, rich filing) Item 7 naming outside parties: {hits(OUTSIDE, c['text'])} hits ({terms(OUTSIDE, c['text'])})")
        extras += 1

    # ---- section-path rule ---------------------------------------------------------
    for t in args.tickers:
        counts = Counter(c["section_path"] for c in chosen if c["ticker"] == t)
        for sp, n in counts.items():
            if n > 2:
                notes.append(f"{t}: {n} chunks from {sp} (limit is 2) — the officer listing is only found in Item 1, so there was no alternative.")

    chosen.sort(key=lambda c: (args.tickers.index(c["ticker"]), section(c), c["start_char"]))
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- template + sample file --------------------------------------------------------
    with (OUT / "heldout_gold.template.jsonl").open("w") as f:
        for c in chosen:
            f.write(json.dumps({"chunk_id": c["chunk_id"], "ticker": c["ticker"], "section_path": c["section_path"],
                                "text": c["text"], "edges": []}, ensure_ascii=False) + "\n")
    (OUT / "heldout_sample.txt").write_text(
        f"# held-out sample: {len(chosen)} chunks, seed={args.seed}, tickers={','.join(args.tickers)}\n"
        + "".join(f"{c['chunk_id']}  # {c['ticker']} {c['section_path']} {c['role']}\n" for c in chosen))

    # ---- selection report ------------------------------------------------------------------
    lines = [f"# Held-out evaluation set: selection report", "",
             f"- Seed: `{args.seed}` (`random.Random(seed)`; used for tie-breaks and the boilerplate pick)",
             f"- Generated: {date.today().isoformat()} by `extract/make_heldout_sample.py`",
             f"- Excluded: every chunk_id in `data/pilot_sample.txt` and `data/gold/pilot_gold.jsonl` ({len(excluded)} ids)",
             f"- Total chunks: **{len(chosen)}** ({sum(c['role']=='base' for c in chosen)} base + {sum(c['role']=='extra' for c in chosen)} extra)", "",
             "## Chunks per company", ""]
    for t in args.tickers:
        n = [c for c in chosen if c["ticker"] == t]
        fy = n[0]["fiscal_year"] if n else "?"
        lines.append(f"- {t} (FY{fy}): {len(n)} chunks ({sum(1 for c in n if c['role']=='base')} base, {sum(1 for c in n if c['role']=='extra')} extra)")
    lines += ["", "## Coverage", ""] + [f"- {n}" for n in notes]
    lines += ["", "## Chosen chunks", "", "| # | chunk_id | ticker | section path | tokens | why |", "|---|---|---|---|---|---|"]
    for i, c in enumerate(chosen, 1):
        lines.append(f"| {i} | `{c['chunk_id']}` | {c['ticker']} | {c['section_path']} | {c['token_count']} | {c['why']} |")
    (OUT / "selection_report.md").write_text("\n".join(lines) + "\n")

    # ---- freeze ---------------------------------------------------------------------------------
    from extract.ontology import build_ontology_prompt
    from extract.run_extraction import PROMPT_ADDENDA
    assembled = build_ontology_prompt() + PROMPT_ADDENDA["v5"]
    frozen = [
        "HELD-OUT SET FROZEN",
        f"date: {date.today().isoformat()}",
        "prompt version: v5",
        f"sha256 of the assembled v5 system prompt (build_ontology_prompt() + PROMPT_ADDENDA['v5']): {hashlib.sha256(assembled.encode()).hexdigest()}",
        f"sha256 of extract/run_extraction.py (holds the v5 addendum and the request logic): {sha256_file(ROOT / 'extract' / 'run_extraction.py')}",
        f"sha256 of extract/ontology.py: {sha256_file(ROOT / 'extract' / 'ontology.py')}",
        "models used in the pilot: claude-sonnet-5-5 (primary), claude-haiku-5-5",
        f"sha256 of data/pilot_sample.txt: {sha256_file(ROOT / 'data' / 'pilot_sample.txt')}",
        f"sha256 of data/gold/pilot_gold.jsonl: {sha256_file(ROOT / 'data' / 'gold' / 'pilot_gold.jsonl')}",
        f"sha256 of data/gold/heldout/heldout_gold.template.jsonl: {sha256_file(OUT / 'heldout_gold.template.jsonl')}",
        "",
        "Run extraction once on this set. No prompt or ontology edits after labels are written.",
    ]
    (OUT / "FROZEN.txt").write_text("\n".join(frozen) + "\n")
    print(f"selected {len(chosen)} chunks (seed {args.seed}) -> {OUT}")


if __name__ == "__main__":
    main()
