"""Ask a question of the filings.

  python -m retrieval.ask "Who fabricates and assembles NVIDIA's chips?"
  python -m retrieval.ask "..." --no-llm      # retrieval only, free
  python -m retrieval.ask "..." --compare     # vector-only vs vector+graph retrieval, free

The answer step is the only paid one. It uses Claude Haiku by default; --model claude-sonnet-5-5 for better prose.
"""
from __future__ import annotations

import argparse
import re

from retrieval.search import Result, search
from retrieval.store import neo4j_driver, postgres

SYSTEM = """You answer questions about semiconductor companies from their SEC 10-K filings.
Use only the graph facts and passages provided. After each claim, cite the passage id it rests on in square
brackets, exactly as given, for example [0a1b2c3d4e5f6789]. A graph fact is cited with the id listed beside it.
Competitors are not suppliers: report each relationship as its own type. Unnamed customers stay unnamed.
The sources cover only a few companies' filings, so say what is missing instead of filling it in from memory.
Be brief: a short paragraph or a short list."""


def context(result: Result) -> tuple[str, set[str]]:
    shown = {p["chunk_id"] for p in result.passages}
    facts = [f"- {f.line()}  id {f.chunk_ids[0]}\n    quote: \"{f.evidence}\"" for f in result.facts]
    shown |= {f.chunk_ids[0] for f in result.facts}
    passages = [f"<passage id=\"{p['chunk_id']}\" company=\"{p['ticker']}\" section=\"{p['section_path']}\">\n"
                f"{p['body']}\n</passage>" for p in result.passages]
    return "GRAPH FACTS\n" + ("\n".join(facts) or "(none)") + "\n\nPASSAGES\n" + "\n".join(passages), shown


def answer(question: str, result: Result, model: str) -> None:
    import anthropic

    text, shown = context(result)
    kwargs = dict(model=model, max_tokens=4000, system=SYSTEM, output_config={"effort": "low"},
                  messages=[{"role": "user", "content": f"{text}\n\nQUESTION: {question}"}])
    client = anthropic.Anthropic()
    try:
        if model.startswith("claude-sonnet-5-5"):       # server-side refusal fallback
            reply = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            reply = client.messages.create(**kwargs)
    except anthropic.APIStatusError as exc:
        raise SystemExit(f"API error {exc.status_code}: {exc.message}\nRetrieval still works with --no-llm.")
    if reply.stop_reason == "refusal":
        raise SystemExit("The model declined to answer.")
    out = "".join(b.text for b in reply.content if b.type == "text")
    print("\nANSWER\n" + out)
    cited = set(re.findall(r"\b[0-9a-f]{16}\b", out))
    unknown = cited - shown
    print(f"\ncitations: {len(cited - unknown)} point at retrieved text, {len(unknown)} do not"
          + (f" {sorted(unknown)}" if unknown else ""))
    print(f"tokens: {reply.usage.input_tokens} in, {reply.usage.output_tokens} out ({model})")


def show(result: Result, title: str) -> None:
    print(f"\n=== {title}")
    print("linked to graph:", ", ".join(n["name"] for n in result.linked) or "nothing")
    if result.facts:
        print(f"graph facts ({len(result.facts)}):")
        for f in result.facts[:12]:
            print("  " + f.line())
    print(f"passages ({len(result.passages)}):")
    for p in result.passages:
        snippet = " ".join(p["body"].split())[:90]
        print(f"  {p['chunk_id']} {p['section_path'].replace('10-K/', p['ticker'] + ' '):18} {p['via']:12} {snippet}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    conn = postgres()
    with neo4j_driver() as driver:
        if args.compare:
            show(search(args.question, driver, conn, use_graph=False), "VECTOR ONLY")
            show(search(args.question, driver, conn), "VECTOR + GRAPH")
            return
        result = search(args.question, driver, conn)
    show(result, "RETRIEVED")
    if not args.no_llm:
        answer(args.question, result, args.model)


if __name__ == "__main__":
    main()
