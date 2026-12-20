"""How well routing does on the labelled questions. The rules need no model and no DuckDB.

Run: python tests/routing_report.py [--held-out] [--show] [--judge ollama:qwen2.5:7b]

Tune the words and weights on the tuning half only. ``--held-out`` adds the other half: use it to
measure a finished set of rules, not to improve one. ``--show`` lists the tuning questions that
are not right. ``--judge`` also asks that model about the questions the rules are unsure about,
as ``ask()`` does; it needs Ollama. Change its prompt on the tuning half only, too.
"""

import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from chatboxrag.catalog import describe
from chatboxrag.models import build_chat_model, parse_model_name, resolve_url
from chatboxrag.recommend import NUM_CTX
from chatboxrag.routing import (
    ROUTE_MAX_TOKENS,
    THRESHOLD,
    choose_route,
    find_matches,
    judge_route,
    score,
)
from chatboxrag.store import DocumentInfo
from chatboxrag.tables import TableRecord
from chatboxrag.types import TableInfo

DATA = Path(__file__).parent / "data"
HALVES = ("tuning", "held_out")


def load_questions(half: str) -> list[dict[str, str]]:
    raw = json.loads((DATA / "routing_questions.json").read_text("utf-8"))
    return [question for question in raw["questions"] if question["half"] == half]


def load_tables() -> list[TableRecord]:
    """The fixture tables as ``add_table`` would describe them, read without DuckDB."""
    tables = []
    for name in ("sales", "shops"):
        with open(DATA / "routing" / f"{name}.csv", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        kinds = {
            c: "BIGINT" if v.isdigit() else "DATE" if v.replace("-", "").isdigit() else "VARCHAR"
            for c, v in rows[0].items()
        }
        values = {c: sorted({r[c] for r in rows}) for c, k in kinds.items() if k == "VARCHAR"}
        sidecar = DATA / "routing" / f"{name}.columns.json"
        meanings = json.loads(sidecar.read_text("utf-8")) if sidecar.exists() else {}
        columns = list(kinds.items())
        info = TableInfo(
            *(name, f"{name}.csv", None, "0" * 64, len(rows), columns, 1), meanings=meanings
        )
        tables.append(TableRecord(info, values))
    return tables


def load_documents() -> list[DocumentInfo]:
    raw = json.loads((DATA / "routing" / "documents.json").read_text("utf-8"))
    return [
        DocumentInfo(file, str(number) * 64, 1, n_pages=len(pages), description=describe(pages))
        for number, (file, pages) in enumerate(raw.items())
    ]


def verdict(points: float) -> str:
    if abs(points) < THRESHOLD:
        return "unsure"
    return "table" if points > 0 else "documents"


def measure(half: str, *, followups: str = "rewritten") -> dict[str, Any]:
    """Counts for one half. ``followups="combined"``: as when the rewrite failed."""
    tables, documents = load_tables(), load_documents()
    result: dict[str, Any] = {
        "n": 0, "right": 0, "wrong_side": 0, "unsure": 0, "final": 0, "clear": 0, "misses": [],
        "by_group": defaultdict(Counter), "fired": Counter(), "helped": Counter(),
    }  # fmt: skip
    for item in load_questions(half):
        texts = [item["question"]]
        if "previous" in item:
            combined = f"{item['previous']} {item['question']}"
            texts = [item["rewritten"]] if followups == "rewritten" else [*texts, combined]
        for text in texts:
            matches = find_matches(text, tables, documents)
            got = verdict(score(matches))
            if got != "unsure":
                break
        expected = item["expected"]
        result["n"] += 1
        result["unsure"] += got == "unsure"
        result["right"] += got == expected
        if expected != "unsure":
            result["clear"] += 1
            result["wrong_side"] += got not in ("unsure", expected)
            result["final"] += ("documents" if got == "unsure" else got) == expected
        for group in (item["category"], f"language {item['language']}"):
            result["by_group"][group][got == expected] += 1
        for rule in {match.rule for match in matches}:
            result["fired"][rule] += 1
            result["helped"][rule] += got == expected
        if got != expected:
            result["misses"].append((text, expected, got, score(matches), matches))
    return result


def report(half: str, *, show: bool = False) -> None:
    for followups in ("rewritten", "combined"):
        got = measure(half, followups=followups)
        print(
            f"{half}, follow-ups {followups}: right {got['right']}/{got['n']}, "
            f"unsure {got['unsure']}/{got['n']}, wrong side {got['wrong_side']}/{got['clear']}, "
            f"right after the guess {got['final']}/{got['clear']}"
        )
    got = measure(half)
    for group, counts in got["by_group"].items():
        print(f"  {group:<14} right {counts[True]}/{counts.total()}")
    print("  rule                fired  right when it fired")
    for rule, count in got["fired"].most_common():
        print(f"  {rule:<20}{count:>4}  {got['helped'][rule]} ({got['helped'][rule] / count:.0%})")
    if show:
        for text, expected, verdict_, points, matches in got["misses"]:
            print(f"- {text!r}: {expected}, got {verdict_} ({points:+g})")
            print(f"    {', '.join(f'{m.rule} {m.text} {m.points:g}' for m in matches)}")


def report_judge(half: str, name: str, *, show: bool = False) -> None:
    """Rules, then the model for the unsure ones. Follow-ups count with their rewritten text."""
    tables, documents = load_tables(), load_documents()
    llm = build_chat_model(
        parse_model_name(name),
        resolve_url(),
        temperature=0.0,
        num_ctx=NUM_CTX,
        max_tokens=ROUTE_MAX_TOKENS,
        seed=None,
        keep_alive=300,
    )
    rows, seconds = [], []
    for item in load_questions(half):
        text = item.get("rewritten", item["question"])
        route = choose_route(text, tables, documents)
        if route.guessed:
            started = time.perf_counter()
            route = judge_route(text, tables, documents, llm, num_ctx=NUM_CTX)
            seconds.append(time.perf_counter() - started)
        rows.append((item, text, route))
    clear = [row for row in rows if row[0]["expected"] != "unsure"]
    print(f"{half}, rules and {name}: right {_right(clear)}, the others on the wrong side")
    for decided_by in ("rules", "llm", "guess"):
        part = [row for row in clear if row[2].decided_by == decided_by]
        print(f"  decided by {decided_by:<6} right {_right(part)}")
    for expected in ("table", "documents"):
        part = [row for row in clear if row[0]["expected"] == expected]
        print(f"  expected {expected:<10} right {_right(part)}")
    for category in dict.fromkeys(row[0]["category"] for row in clear):
        print(
            f"  {category:<14} right {_right([r for r in clear if r[0]['category'] == category])}"
        )
    open_ones = Counter((r.source, r.decided_by) for i, _, r in rows if i["expected"] == "unsure")
    print(f"  questions without one right source went to: {dict(open_ones)}")
    first, *later = seconds
    print(
        f"  {len(seconds)} judge calls: first {first:.2f} s, then median "
        f"{statistics.median(later):.2f} s, slowest {max(later):.2f} s"
    )
    print(f"  Indonesian: right {_right([r for r in clear if r[0]['language'] == 'id'])}")
    for item, text, route in rows:
        wrong = item["expected"] not in ("unsure", route.source)
        if item["language"] == "id" or (show and wrong):
            print(f"  - {text!r}: {item['expected']}, got {route.source} ({route.reason})")


def _right(rows: list[Any]) -> str:
    return f"{sum(item['expected'] == route.source for item, _, route in rows)}/{len(rows)}"


if __name__ == "__main__":
    show = "--show" in sys.argv
    judge = sys.argv[sys.argv.index("--judge") + 1] if "--judge" in sys.argv else None
    for half in HALVES if "--held-out" in sys.argv else HALVES[:1]:
        report(half, show=show and half == "tuning")
        if judge:
            report_judge(half, judge, show=show and half == "tuning")
