"""Run the reference questions through the RAG pipeline and save the results for manual review.

Usage: python -m eval.run_eval [Q01 U03 ...]
Writes eval/results.json (raw) and eval/results.md (table for manual grading).
With question IDs given, only those entries are replaced in the existing results.
"""

import json
import sys
import time
from pathlib import Path

import backend

EVAL_DIR = Path(__file__).resolve().parent


def expected_pages(q: dict) -> set[tuple[str, int]]:
    return {(s["document"], p) for s in q["sources"] for p in s["pages"]}


def run_one(q: dict) -> dict:
    start = time.time()
    result = backend.answer(q["question"])
    expected = expected_pages(q)
    retrieved = [(s.document, s.page) for s in result.retrieved]
    cited = [(s.document, s.page) for s in result.sources]
    return {
        "id": q["id"],
        "question": q["question"],
        "answerable": q["answerable"],
        "expected_answer": q["expected_answer"],
        "key_facts": q.get("key_facts", []),
        "expected_sources": sorted(expected),
        "answer": result.text,
        "refused": not result.found,
        "warnings": result.warnings,
        "retrieved": [{"document": s.document, "page": s.page, "score": round(s.score, 3)}
                      for s in result.retrieved],
        "cited": [{"number": s.number, "document": s.document, "page": s.page} for s in result.sources],
        "retrieval_hit": bool(expected & set(retrieved)) if expected else None,
        "citation_hit": bool(expected & set(cited)) if expected else None,
        "seconds": round(time.time() - start, 1),
    }


def to_markdown(results: list[dict]) -> str:
    lines = ["# Wyniki ewaluacji", "",
             "| ID | Odpowiedź w dok. | Odmowa | Retrieval trafił | Cytat trafił | Ostrzeżenia | Czas [s] |",
             "|---|---|---|---|---|---|---|"]
    yn = {True: "tak", False: "**nie**", None: "—"}
    for r in results:
        lines.append(f"| {r['id']} | {yn[r['answerable']]} | {yn[r['refused']]} | {yn[r['retrieval_hit']]} "
                     f"| {yn[r['citation_hit']]} | {len(r['warnings'])} | {r['seconds']} |")
    for r in results:
        lines += ["", f"## {r['id']}: {r['question']}", "",
                  f"**Oczekiwane:** {r['expected_answer']}", ""]
        if r["key_facts"]:
            lines += [f"**Kluczowe fakty:** {'; '.join(r['key_facts'])}", ""]
        lines += ["**Odpowiedź systemu:**", "", *[f"> {l}" for l in r["answer"].splitlines()], ""]
        if r["cited"]:
            lines.append("**Cytowane:** " + ", ".join(f"[{c['number']}] {c['document']} s. {c['page']}" for c in r["cited"]))
        lines.append("**Pobrane (top-k):** " + ", ".join(
            f"{h['document']} s. {h['page']} ({h['score']})" for h in r["retrieved"]) if r["retrieved"] else "**Pobrane:** brak")
        for w in r["warnings"]:
            lines.append(f"- ⚠ {w}")
    return "\n".join(lines) + "\n"


def main() -> None:
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    if sys.argv[1:]:
        questions = [q for q in questions if q["id"] in sys.argv[1:]]
    if not backend.index_is_current():
        backend.build_index()
    results = []
    for q in questions:
        r = run_one(q)
        results.append(r)
        print(f"{r['id']}: refused={r['refused']} retrieval_hit={r['retrieval_hit']} "
              f"citation_hit={r['citation_hit']} warnings={len(r['warnings'])} ({r['seconds']} s)", flush=True)
    results_path = EVAL_DIR / "results.json"
    if sys.argv[1:] and results_path.exists():       # partial run: update those questions only
        new = {r["id"]: r for r in results}
        old = json.loads(results_path.read_text(encoding="utf-8"))
        results = [new.pop(r["id"], r) for r in old] + list(new.values())
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (EVAL_DIR / "results.md").write_text(to_markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
