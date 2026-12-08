"""Apply a held-out adjudication to COPIES of the gold file and report scores side by side.

The original gold (heldout_gold.jsonl / heldout2_gold.jsonl) is never written. Files in data/gold/<dir>/:
  adjudication.json                      verdict + reason + gold patch for every false edge and miss
  <dir>_gold.adjudicated.jsonl           original + patches for verdict "gold_error"    (the adjudicated number)
  <dir>_gold.adjudicated_lenient[.v].jsonl   ... + patches for "ambiguous" items that concern that model (best case)
  adjudication.md                        verdict table and scores

The headline number stays the one on the ORIGINAL gold; the adjudicated one is reported beside it, never instead.
Gold errors correct the gold for every model; an ambiguous call is resolved in a model's favor only if that model
(its version, listed in the item's "versions") is the one that disagreed with the gold.

Run:  python -m extract.adjudicate_heldout --dir heldout  --models claude-sonnet-5-5__v5
      python -m extract.adjudicate_heldout --dir heldout2 --models claude-sonnet-5-5__v6 claude-sonnet-5-5__v6.1
(the first model is the headline)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

from extract.eval_gold import load_gold, score

ROOT = Path(__file__).resolve().parent.parent
PRED_ROOT = ROOT / "data" / "processed" / "extractions"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version_of(model: str) -> str:
    return model.split("__", 1)[1] if "__" in model else model


def concerns(item: dict, model: str) -> bool:
    return "versions" not in item or version_of(model) in item["versions"]


def apply_patches(rows: list[dict], items: list[dict], take) -> tuple[list[dict], int]:
    rows = copy.deepcopy(rows)
    by_id = {r["chunk_id"]: r for r in rows}
    applied, seen = 0, set()
    for it in items:
        p = it["patch"]
        if not p or not take(it):
            continue
        key = json.dumps(p, sort_keys=True) + it["chunk_id"]
        if key in seen:                      # a pair like FP17/FN16 is one patch
            continue
        seen.add(key)
        edges = by_id[it["chunk_id"]]["edges"]
        if p["op"] == "add":
            edges.append(p["edge"])
        elif p["op"] == "rename_target":
            hit = [e for e in edges if e["rel_type"] == "SUPPLIER_OF" and e["target"] == p["from"]]
            assert len(hit) == 1, f"{it['id']}: expected one edge to rename, found {len(hit)}"
            hit[0]["target"] = p["to"]
        elif p["op"] == "remove":
            keep = [e for e in edges if not (e["rel_type"] == p["edge"]["rel_type"] and e["target"] == p["edge"]["target"])]
            assert len(keep) == len(edges) - 1, f"{it['id']}: expected to remove exactly one edge"
            by_id[it["chunk_id"]]["edges"] = keep
        applied += 1
    return rows, applied


def run_score(gold_path: Path, model: str) -> dict:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        score(load_gold(gold_path), PRED_ROOT / model, verbose=False)
    out = buf.getvalue()
    num = lambda label: float(re.search(rf"{label}:\s+([\d.]+)", out).group(1))
    m = re.search(r"\((\d+)/(\d+) predicted edges correct\)", out)
    g = re.search(r"\((\d+)/(\d+) gold edges found\)", out)
    return {"precision": num("Precision"), "recall": num("Recall"), "f1": num("F1"),
            "tp": int(m.group(1)), "pred": int(m.group(2)), "gold": int(g.group(2))}


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="heldout", help="folder under data/gold/ (heldout or heldout2)")
    ap.add_argument("--models", nargs="+", default=["claude-sonnet-5-5__v5"])
    args = ap.parse_args()
    D = ROOT / "data" / "gold" / args.dir
    orig_path = D / f"{args.dir}_gold.jsonl"
    before = sha(orig_path)
    rows = [json.loads(l) for l in orig_path.read_text().splitlines() if l.strip()]
    items = json.loads((D / "adjudication.json").read_text())

    strict, n_strict = apply_patches(rows, items, lambda it: it["verdict"] in ("gold_error", "rule_change"))
    strict_path = D / f"{args.dir}_gold.adjudicated.jsonl"
    write_rows(strict_path, strict)

    results = {}
    for model in args.models:
        v = version_of(model)
        lenient, n_len = apply_patches(rows, items, lambda it: it["verdict"] in ("gold_error", "rule_change")
                                       or (it["verdict"] == "ambiguous" and concerns(it, model)))
        lpath = D / (f"{args.dir}_gold.adjudicated_lenient.jsonl" if len(args.models) == 1
                     else f"{args.dir}_gold.adjudicated_lenient.{v}.jsonl")
        write_rows(lpath, lenient)
        results[model] = {"orig": run_score(orig_path, model), "strict": run_score(strict_path, model),
                          "lenient": run_score(lpath, model), "n_len": n_len}
    assert sha(orig_path) == before, "original held-out gold was modified!"

    fmt = lambda s: f"P {s['precision']:.3f}  R {s['recall']:.3f}  **F1 {s['f1']:.3f}**  ({s['tp']}/{s['pred']} predicted correct, {s['tp']}/{s['gold']} gold found)"
    head = args.models[0]
    lines = [f"# Held-out adjudication: {args.dir}", "",
             f"Original gold: `{orig_path.name}` (sha256 `{before[:16]}…`, unchanged). {len(items)} adjudicated disagreements "
             f"(an item can concern one version or both).", "", "## Scores", ""]
    for model in args.models:
        r = results[model]
        mine = [i for i in items if concerns(i, model) and i["kind"] != "rule"]
        c = Counter((i["kind"], i["verdict"]) for i in mine)
        tag = " (headline)" if model == head else " (secondary)"
        lines += [f"### {model}{tag}", "",
                  f"- **Held-out number (original gold): {r['orig']['f1']:.3f} F1.** {fmt(r['orig'])}",
                  f"- Adjudicated, {n_strict} gold corrections (gold errors only): {fmt(r['strict'])}",
                  f"- Sensitivity, ambiguous calls also resolved in this model's favor ({r['n_len']} corrections): {fmt(r['lenient'])}", "",
                  "| | model error | gold error | ambiguous |", "|---|---|---|---|"]
        for k, label in (("fp", f"False edges ({sum(1 for i in mine if i['kind']=='fp')})"), ("fn", f"Misses ({sum(1 for i in mine if i['kind']=='fn')})")):
            lines.append(f"| {label} | {c[(k,'model_error')]} | {c[(k,'gold_error')]} | {c[(k,'ambiguous')]} |")
        lines.append("")
    n_rule = sum(1 for i in items if i["kind"] == "rule")
    if n_rule:
        lines += [f"{n_rule} rule-change correction(s) (verdict `rule_change`) are included in every adjudicated score: gold edges added because a labeling "
                  "rule was adopted after the gold was written. They are not model disagreements.", ""]
    lines += ["Reading: the model is judged on the original gold; the adjudicated figure says how much of the gap was labeling. "
              "Adjudication covers only the disagreements. Edges where model and gold agree were not re-examined, "
              "so shared mistakes are invisible to it.", "",
              "## Every item", "", "| id | seen in | chunk | edge | verdict | why |", "|---|---|---|---|---|---|"]
    for i in items:
        lines.append(f"| {i['id']} | {', '.join(i.get('versions', ['all']))} | `{i['chunk_id'][:8]}` | {i['edge']} | **{i['verdict'].replace('_', ' ')}** | {i['why']} |")
    (D / "adjudication.md").write_text("\n".join(lines) + "\n")

    print(f"original gold unchanged (sha256 {before[:16]}…)")
    for model in args.models:
        r = results[model]
        print(f"\n{model}{'  <- headline' if model == head else ''}")
        print(f"  ORIGINAL           : {fmt(r['orig']).replace('**','')}")
        print(f"  ADJUDICATED        : {fmt(r['strict']).replace('**','')}   [{n_strict} gold corrections]")
        print(f"  AMBIGUOUS-TO-MODEL : {fmt(r['lenient']).replace('**','')}   [{r['n_len']} corrections]")


if __name__ == "__main__":
    main()
