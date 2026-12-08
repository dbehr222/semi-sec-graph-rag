"""Second held-out evaluation set (12 chunks) for prompt v6, built AFTER v6 was frozen.

Order of operations inside this script (and the reason for it): the fingerprints of v6, geo.py,
ontology.py and the pipeline are written to FROZEN.txt first; only then are chunks chosen, so the
selection cannot have influenced the prompt.

Per company (AVGO, MRVL, ALAB; latest 10-K), 4 chunks:
  S x2  supplier / foundry / OSAT chunks, ranked by distinct named foundries & OSATs, then generic terms
  C x1  names customers or distributors (largest customers, end customers, % of revenue ...)
  R x1  Item 1A chunk made of bulleted lists of risks: exercises the stricter risk rule
  N x3  (from --customer-tickers) chunks that name a company as the filer's customer, because the
        three main companies are fabless and name almost none; ranked by named customers, no overlapping chunks
Excluded: every chunk id in the pilot sample, the pilot gold, and held-out set #1.

Writes to data/gold/heldout2/: FROZEN.txt, heldout2_gold.template.jsonl, heldout2_sample.txt,
selection_report.md.

Run:  python -m extract.make_heldout2_sample --tickers AVGO MRVL ALAB --customer-tickers CRUS SWKS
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
OUT = ROOT / "data" / "gold" / "heldout2"

NAMED_PARTY = re.compile(
    r"TSMC|Taiwan Semiconductor|Samsung|GlobalFoundries|United Microelectronics|\bUMC\b|\bSMIC\b|Intel Foundry|Tower Semiconductor|"
    r"Vanguard|Amkor|\bASE\b|Advanced Semiconductor Engineering|\bSPIL\b|Siliconware|JCET|Powertech|\bKYEC\b|King Yuan|Hon Hai|"
    r"Foxconn|Fabrinet|\bFlex\b|Jabil|Wistron|Quanta|Celestica|Sanmina|Micron|SK hynix|Kioxia", re.I)
SUPPLY = re.compile(r"foundr|wafer|\bOSAT\b|assembly|subcontract|outsourc|supplier|sole source|single source|substrate|packaging|"
                    r"testing|third-party manufactur|manufacturing partner", re.I)
CUSTOMER = re.compile(r"largest customers|end customers|customers include|direct customers|top (five|ten|\d+)|accounted for|distributor|"
                      r"\bOEMs?\b|\bODMs?\b|hyperscal|customers?,? (such as|including)|key customers|significant customers", re.I)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section(c: dict) -> str:
    return c["section_path"].rsplit("/", 1)[1]


def terms(rx: re.Pattern, text: str, n: int = 5) -> str:
    c = Counter(m.group(0).lower() for m in rx.finditer(text))
    return ", ".join(f"{t}×{k}" for t, k in c.most_common(n)) or "none"


def distinct_named(text: str) -> int:
    return len({m.group(0).lower() for m in NAMED_PARTY.finditer(text)})


def top(pool: list[dict], key, k: int, rng: random.Random) -> list[dict]:
    pool = sorted(pool, key=lambda c: c["chunk_id"])
    rng.shuffle(pool)                       # seeded tie-break
    return sorted(pool, key=key, reverse=True)[:k]


def excluded_ids() -> set[str]:
    ids = set()
    for f in (ROOT / "data" / "pilot_sample.txt", OUT.parent / "heldout" / "heldout_sample.txt"):
        ids |= {l.split("#")[0].strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")}
    for f in (ROOT / "data" / "gold" / "pilot_gold.jsonl", OUT.parent / "heldout" / "heldout_gold.jsonl"):
        ids |= {json.loads(l)["chunk_id"] for l in f.read_text().splitlines() if l.strip()}
    return ids


NAMED_CUSTOMER = re.compile(r"\b(Amazon|Microsoft|Google|Alphabet|Meta|Apple|Cisco|Dell|HP|Nvidia|NVIDIA|Huawei|Samsung|Lenovo|Xiaomi|Oppo|vivo|"
                            r"Honor|Transsion|Motorola|Tesla|Bosch|Continental|Denso|Hyundai|Aptiv|Valeo|Luxshare|Pegatron|Quanta|Wistron|"
                            r"Inventec|Delta Electronics|Lite-On|Visteon|Sony|Panasonic)\b")
CUSTOMER_CUE = re.compile(r"customers include|largest customers|end customer|our customers|top customers|key customers|sales to [A-Z]|"
                          r"purchased through|net (revenue|sales)", re.I)


def write_frozen(seed: int, tickers: list[str]) -> None:
    from extract.ontology import build_ontology_prompt
    from extract.run_extraction import PROMPT_ADDENDA

    assembled = build_ontology_prompt() + PROMPT_ADDENDA["v6"]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "HELD-OUT SET #2 FROZEN",
        f"date: {date.today().isoformat()}",
        "prompt version: v6 (final; draft 1 is kept as 'v6-draft1' and was superseded before this set existed)",
        f"sha256 of the assembled v6 system prompt (build_ontology_prompt() + PROMPT_ADDENDA['v6']): {hashlib.sha256(assembled.encode()).hexdigest()}",
        f"sha256 of extract/run_extraction.py: {sha(ROOT / 'extract' / 'run_extraction.py')}",
        f"sha256 of extract/geo.py (place-name table): {sha(ROOT / 'extract' / 'geo.py')}",
        f"sha256 of extract/ontology.py: {sha(ROOT / 'extract' / 'ontology.py')}",
        f"sha256 of extract/eval_gold.py (scorer): {sha(ROOT / 'extract' / 'eval_gold.py')}",
        "models: claude-sonnet-5-5 (primary)",
        f"sha256 of data/pilot_sample.txt: {sha(ROOT / 'data' / 'pilot_sample.txt')}",
        f"sha256 of data/gold/pilot_gold.jsonl: {sha(ROOT / 'data' / 'gold' / 'pilot_gold.jsonl')}",
        f"sha256 of data/gold/heldout/heldout_gold.jsonl (set #1, now development data): {sha(OUT.parent / 'heldout' / 'heldout_gold.jsonl')}",
        f"selection seed: {seed}; tickers: {', '.join(tickers)}",
        "",
        "These fingerprints were written BEFORE any chunk of this set was chosen.",
        "Run extraction once on this set. No prompt, ontology or geo-table edits after labels are written.",
        "Report the score on the ORIGINAL gold as the headline. If you adjudicate disagreements, do it in a separate file and report both.",
    ]
    (OUT / "FROZEN.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--customer-tickers", nargs="*", default=[], help="extra companies for the customer-naming category (N)")
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    all_tickers = args.tickers + args.customer_tickers
    write_frozen(args.seed, all_tickers)             # 1. freeze first
    rng = random.Random(args.seed)                    # 2. then select
    excl = excluded_ids()
    pools: dict[str, list[dict]] = {t: [] for t in all_tickers}
    for path in sorted(CHUNKS.glob("*.jsonl")):
        for line in path.open():
            c = json.loads(line)
            if c["ticker"] in pools and c["chunk_id"] not in excl:
                pools[c["ticker"]].append(c)

    chosen: list[dict] = []
    taken: set[str] = set()

    def take(c: dict, role: str, why: str) -> None:
        taken.add(c["chunk_id"])
        chosen.append({**c, "role": role, "why": why})

    for t in args.tickers:
        pool = [c for c in pools[t] if section(c) in ("Item1", "Item1A", "Item7")]
        supply_key = lambda c: (distinct_named(c["text"]), len(SUPPLY.findall(c["text"])))
        picked = []
        for c in top(pool, supply_key, 12, rng):          # best first, but at most 2 per section path overall
            if len(picked) == 2:
                break
            if sum(1 for p in picked if p["section_path"] == c["section_path"]) >= 1 and any(
                    x["section_path"] != c["section_path"] and supply_key(x) >= (1, 3) for x in pool if x["chunk_id"] not in taken and x not in picked):
                continue                                   # prefer two different sections when a second good one exists
            picked.append(c)
        for c in picked:
            take(c, "supplier/foundry", f"(S) supplier/foundry: {distinct_named(c['text'])} named parties ({terms(NAMED_PARTY, c['text'])}); "
                                        f"{len(SUPPLY.findall(c['text']))} supply terms ({terms(SUPPLY, c['text'], 3)})")
        cust = [c for c in pool if c["chunk_id"] not in taken]
        for c in top(cust, lambda c: len(CUSTOMER.findall(c["text"])), 1, rng):
            take(c, "customers", f"(C) names customers/distributors: {len(CUSTOMER.findall(c['text']))} hits ({terms(CUSTOMER, c['text'])})")
        lists = [c for c in pool if section(c) == "Item1A" and c["chunk_id"] not in taken]
        bullets = lambda c: len(re.findall(r"^\s*•", c["text"], re.M)) + c["text"].count(";")
        for c in top(lists, bullets, 1, rng):
            take(c, "risk list", f"(R) Item 1A bulleted risk lists: {bullets(c)} bullets/semicolon items")

    # N: named-customer chunks from the extra companies (no two chunks that overlap in the same section)
    cand = [c for t in args.customer_tickers for c in pools[t]
            if section(c) in ("Item1", "Item1A", "Item7") and NAMED_CUSTOMER.search(c["text"]) and CUSTOMER_CUE.search(c["text"])]
    n_key = lambda c: (len({m.group(0) for m in NAMED_CUSTOMER.finditer(c["text"])}), len(CUSTOMER_CUE.findall(c["text"])))
    picked_n: list[dict] = []
    for c in top(cand, n_key, len(cand), rng):
        if len(picked_n) == 3:
            break
        if any(p["accession"] == c["accession"] and p["section_path"] == c["section_path"]
               and c["start_char"] < p["end_char"] and p["start_char"] < c["end_char"] for p in picked_n):
            continue                                       # overlapping chunks repeat the same sentences
        if sum(1 for p in picked_n if p["ticker"] == c["ticker"] and p["section_path"] == c["section_path"]) >= 2:
            continue
        picked_n.append(c)
    for c in picked_n:
        take(c, "named customers", f"(N) names customers: {sorted({m.group(0) for m in NAMED_CUSTOMER.finditer(c['text'])})}; cue terms ×{len(CUSTOMER_CUE.findall(c['text']))}")

    chosen.sort(key=lambda c: (all_tickers.index(c["ticker"]), c["role"], section(c), c["start_char"]))
    with (OUT / "heldout2_gold.template.jsonl").open("w") as f:
        for c in chosen:
            f.write(json.dumps({"chunk_id": c["chunk_id"], "ticker": c["ticker"], "section_path": c["section_path"],
                                "text": c["text"], "edges": []}, ensure_ascii=False) + "\n")
    (OUT / "heldout2_sample.txt").write_text(
        f"# held-out #2: {len(chosen)} chunks, seed={args.seed}, tickers={','.join(all_tickers)}\n"
        + "".join(f"{c['chunk_id']}  # {c['ticker']} {c['section_path']} {c['role']}\n" for c in chosen))

    named_chunks = [c for c in chosen if NAMED_PARTY.search(c["text"])]
    notes = [f"{len(named_chunks)} of {len(chosen)} chunks name at least one foundry, OSAT or supplier from the watch list.",
             "AVGO named foundry/OSAT parties in chosen chunks: " + (", ".join(sorted({m.group(0) for c in chosen if c["ticker"] == "AVGO"
                                                                             for m in NAMED_PARTY.finditer(c["text"])})) or "none"),
             f"Chunks that name a customer company: {sum(1 for c in chosen if NAMED_CUSTOMER.search(c['text']) and CUSTOMER_CUE.search(c['text']))} "
             f"({', '.join(c['chunk_id'][:8] for c in chosen if c['role'] == 'named customers')} chosen for it)"]
    lines = ["# Held-out evaluation set #2: selection report", "",
             f"- Seed: `{args.seed}` (tie-breaks only). Generated {date.today().isoformat()} by `extract/make_heldout2_sample.py`",
             f"- Excluded {len(excl)} chunk ids: pilot sample, pilot gold, held-out set #1 (sample and gold)",
             f"- Prompt/pipeline fingerprints were written to `FROZEN.txt` before selection.",
             f"- Total chunks: **{len(chosen)}**", "", "## Chunks per company", ""]
    for t in all_tickers:
        n = [c for c in chosen if c["ticker"] == t]
        if n:
            lines.append(f"- {t} (FY{n[0]['fiscal_year']}): {len(n)} chunks (" + ", ".join(Counter(c['role'] for c in n).keys()) + ")")
    lines += ["", "## Coverage", ""] + [f"- {n}" for n in notes]
    lines += ["", "## Chosen chunks", "", "| # | chunk_id | ticker | section path | tokens | why |", "|---|---|---|---|---|---|"]
    for i, c in enumerate(chosen, 1):
        lines.append(f"| {i} | `{c['chunk_id']}` | {c['ticker']} | {c['section_path']} | {c['token_count']} | {c['why']} |")
    (OUT / "selection_report.md").write_text("\n".join(lines) + "\n")
    with (OUT / "FROZEN.txt").open("a") as f:
        f.write(f"sha256 of heldout2_gold.template.jsonl (written after selection): {sha(OUT / 'heldout2_gold.template.jsonl')}\n")
    print(f"selected {len(chosen)} chunks (seed {args.seed}) -> {OUT}")


if __name__ == "__main__":
    main()
