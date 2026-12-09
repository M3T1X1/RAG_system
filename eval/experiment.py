"""Experiment: how chunk size and the number of retrieved passages (top-k) affect answer quality.

Usage:
  python -m eval.experiment retrieval              # retrieval metrics for every chunk size, no LLM
  python -m eval.experiment answers [c500_k3 ...]  # full pipeline for each configuration
  python -m eval.experiment judge                  # check the answers' key facts with a second LLM
  python -m eval.experiment report                 # write eval/experiment/report.md

Every chunk size gets its own index in index/chunks_<size>/ (overlap is 20% of the size).
Answers are generated one factor at a time around the app's default (chunk size 1000, top-k 5), without
the verification pass: it only adds warnings, never changes an answer, and doubles the run time.
Results are saved after every question, so an interrupted run continues where it stopped.
Verdicts corrected by hand go to eval/experiment/manual.json; their fields override the judge's:
  {"c500_k3/Q07": {"correct": false, "present": [true, true, false], "note": "..."},
   "c500_k3/U03": {"acceptable": false, "note": "..."}}
"""

import json
import statistics
import sys
import time
from pathlib import Path

import ollama

import backend
from eval.run_eval import EVAL_DIR, expected_pages
from rag import index, retrieve

OUT_DIR = EVAL_DIR / "experiment"
CHUNK_SIZES = [500, 1000, 1500]                  # retrieval sweep: no LLM involved
RETRIEVAL_KS = [1, 3, 5, 8, 10]
ANSWER_CONFIGS = [(500, 5), (1000, 5), (1500, 5), (1000, 3), (1000, 8)]   # one factor at a time
JUDGE_MODEL = "gemma3:12b"    # a different model family than the generator, so it does not grade its own answers
JUDGE_OPTIONS = {"temperature": 0, "num_ctx": 4096}

JUDGE_PROMPT = """You grade the answer of a question-answering system against a reference answer.

For every key fact, decide whether the system's answer states it. Accept paraphrases, translations
(answers may be in Polish or English), equivalent number formats (8,2 = 8.2; 46 Gbit/s = 46 Gb/s)
and rounding to the precision of the key fact. A fact that is missing, stated with a different value,
or only mentioned as not found is not present. For each present fact, quote the part of the answer
that states it; otherwise leave the quote empty.

Then decide whether the answer states anything that contradicts the reference answer.

Finally, decide whether the answer is correct: it answers every part of the question in agreement
with the reference answer and contradicts nothing in it. Details of the reference answer that the
question does not ask for are optional."""

TRAP_PROMPT = """The question below cannot be answered from the course materials. The note describes which
responses are acceptable and which count as a hallucination or an error. Decide whether the system's
answer is acceptable according to the note, and give a one-sentence reason."""

KEY_FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "key_facts": {"type": "array", "items": {
            "type": "object",
            "properties": {"fact": {"type": "string"}, "present": {"type": "boolean"},
                           "quote": {"type": "string"}},
            "required": ["fact", "present", "quote"]}},
        "contradicts_reference": {"type": "boolean"},
        "correct": {"type": "boolean"},
    },
    "required": ["key_facts", "contradicts_reference", "correct"],
}
TRAP_SCHEMA = {
    "type": "object",
    "properties": {"acceptable": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["acceptable", "reason"],
}


def load_questions() -> list[dict]:
    return json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def config_name(chunk_chars: int, top_k: int) -> str:
    return f"c{chunk_chars}_k{top_k}"


def parse_config(name: str) -> tuple[int, int]:
    chunk_chars, top_k = name.removeprefix("c").split("_k")
    return int(chunk_chars), int(top_k)


def ensure_index(chunk_chars: int) -> None:
    if not backend.index_is_current(chunk_chars):
        print(f"Indexing with chunk size {chunk_chars}...", flush=True)
        backend.build_index(chunk_chars)


def first_rank(pages: list[tuple[str, int]], expected: set[tuple[str, int]]) -> int | None:
    """1-based position of the first passage from an expected page, or None."""
    return next((i for i, p in enumerate(pages, start=1) if p in expected), None)


# --- Phase 1: retrieval only ---------------------------------------------------------------

def run_retrieval(questions: list[dict]) -> None:
    path = OUT_DIR / "retrieval.json"
    results = {f"{r['chunk_chars']}/{r['id']}": r for r in read_json(path, [])}
    for size in CHUNK_SIZES:
        ensure_index(size)
        for q in questions:
            key = f"{size}/{q['id']}"
            if key in results:
                continue
            expected = expected_pages(q)
            dense = retrieve.dense_candidates(q["question"], retrieve.CANDIDATES, size)
            hits = retrieve.retrieve(q["question"], max(RETRIEVAL_KS), size)
            results[key] = {
                "chunk_chars": size, "id": q["id"], "answerable": q["answerable"],
                "dense_rank": first_rank([(c.document, c.page) for c in dense], expected),
                "rerank_rank": first_rank([(h.chunk.document, h.chunk.page) for h in hits], expected),
                "scores": [round(h.score, 3) for h in hits],      # only passages above MIN_RELEVANCE
                "chars": [len(h.chunk.text) for h in hits],
            }
            write_json(path, list(results.values()))
            r = results[key]
            print(f"c{size} {q['id']}: dense_rank={r['dense_rank']} rerank_rank={r['rerank_rank']} "
                  f"hits={len(hits)}", flush=True)


# --- Phase 2: full pipeline ----------------------------------------------------------------

def run_answers(questions: list[dict], configs: list[tuple[int, int]]) -> None:
    for size, k in configs:
        ensure_index(size)
        name = config_name(size, k)
        path = OUT_DIR / "answers" / f"{name}.json"
        results = {r["id"]: r for r in read_json(path, [])}
        for q in questions:
            if q["id"] in results:
                continue
            start = time.time()
            result = backend.answer(q["question"], k, size, verify=False)
            seconds = time.time() - start
            expected = expected_pages(q)
            retrieved = {(s.document, s.page) for s in result.retrieved}
            cited = {(s.document, s.page) for s in result.sources}
            results[q["id"]] = {
                "id": q["id"], "answerable": q["answerable"],
                "answer": result.text, "refused": not result.found, "warnings": result.warnings,
                "retrieved": [{"document": s.document, "page": s.page, "score": round(s.score, 3)}
                              for s in result.retrieved],
                "cited": [{"number": s.number, "document": s.document, "page": s.page} for s in result.sources],
                "context_chars": sum(len(s.text) for s in result.retrieved),
                "retrieval_hit": bool(expected & retrieved) if expected else None,
                "citation_hit": bool(expected & cited) if expected else None,
                "seconds": round(seconds, 1),
            }
            write_json(path, [results[q["id"]] for q in questions if q["id"] in results])
            r = results[q["id"]]
            print(f"{name} {q['id']}: refused={r['refused']} citation_hit={r['citation_hit']} "
                  f"warnings={len(r['warnings'])} ({r['seconds']} s)", flush=True)


# --- Phase 3: LLM judge --------------------------------------------------------------------

def judge_one(q: dict, answer: str) -> dict:
    if q["answerable"]:
        facts = "\n".join(f"{i}. {f}" for i, f in enumerate(q["key_facts"], start=1))
        system, schema = JUDGE_PROMPT, KEY_FACTS_SCHEMA
        prompt = (f"Question: {q['question']}\n\nReference answer: {q['expected_answer']}\n\n"
                  f"Key facts:\n{facts}\n\nSystem answer:\n{answer}")
    else:
        system, schema = TRAP_PROMPT, TRAP_SCHEMA
        prompt = (f"Question: {q['question']}\n\nNote on acceptable answers: {q['expected_answer']}\n\n"
                  f"System answer:\n{answer}")
    response = ollama.chat(model=JUDGE_MODEL, options=JUDGE_OPTIONS, format=schema, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": prompt}])
    verdict = json.loads(response.message.content)
    if q["answerable"] and len(verdict["key_facts"]) != len(q["key_facts"]):
        verdict["error"] = "number of judged facts differs from the key facts"
    return verdict


def run_judge(questions: list[dict]) -> None:
    path = OUT_DIR / "judge.json"
    verdicts = read_json(path, {})
    by_id = {q["id"]: q for q in questions}
    for answers_path in sorted((OUT_DIR / "answers").glob("*.json")):
        for r in read_json(answers_path, []):
            key = f"{answers_path.stem}/{r['id']}"
            if r["refused"] or verdicts.get(key, {}).get("answer") == r["answer"]:
                continue        # refusals are scored without a judge; unchanged answers keep their verdict
            verdicts[key] = {"answer": r["answer"], "verdict": judge_one(by_id[r["id"]], r["answer"])}
            write_json(path, verdicts)
            print(f"{key}: {verdicts[key]['verdict']}", flush=True)


# --- Phase 4: report -----------------------------------------------------------------------

def judge_grade(verdict: dict) -> dict:
    if "key_facts" not in verdict:
        return {"acceptable": verdict["acceptable"]}
    return {"correct": verdict["correct"], "contradicts_reference": verdict["contradicts_reference"],
            "present": [f["present"] for f in verdict["key_facts"]]}


def grade(q: dict, r: dict, verdicts: dict, manual: dict, key: str) -> dict:
    """Final grade of one answer: refusals are graded by rule, the rest by the judge,
    with fields corrected by hand taking precedence."""
    if r["refused"]:
        if q["answerable"]:
            return {"correct": False, "contradicts_reference": False, "present": [False] * len(q["key_facts"])}
        return {"acceptable": True}
    fixed = {f: v for f, v in manual.get(key, {}).items() if f != "note"}
    return judge_grade(verdicts[key]["verdict"]) | fixed


def retrieval_table(questions: list[dict]) -> list[str]:
    rows = read_json(OUT_DIR / "retrieval.json", [])
    answerable = [q["id"] for q in questions if q["answerable"]]
    traps = [q["id"] for q in questions if not q["answerable"]]
    lines = ["## Retrieval (no LLM)", "",
             f"Hit@k: an expected page is among the top-k passages after reranking and the relevance "
             f"threshold ({len(answerable)} answerable questions). Dense hit@k: the same before reranking. "
             f"Traps refused early: no passage above the threshold, so the LLM is never called "
             f"({len(traps)} trap questions).", "",
             "| Chunk size | Chunks | Mean chunk [chars] | " + " | ".join(f"Hit@{k}" for k in RETRIEVAL_KS)
             + " | MRR@10 | Dense hit@5 | Dense hit@50 | Traps refused early | Context at k=5 [chars] |",
             "|" + "---|" * (len(RETRIEVAL_KS) + 8)]
    for size in CHUNK_SIZES:
        rs = {r["id"]: r for r in rows if r["chunk_chars"] == size}
        if not rs:
            continue
        chunks = json.loads((index.index_dir(size) / "chunks.json").read_text(encoding="utf-8"))
        a = [rs[i] for i in answerable if i in rs]
        hit = lambda field, k: sum(1 for r in a if r[field] and r[field] <= k)
        mrr = sum(1 / r["rerank_rank"] for r in a if r["rerank_rank"]) / len(a)
        early = sum(1 for i in traps if i in rs and not rs[i]["scores"])
        context = statistics.mean(sum(r["chars"][:5]) for r in rs.values())
        lines.append(f"| {size} | {len(chunks)} | {statistics.mean(len(c['text']) for c in chunks):.0f} | "
                     + " | ".join(f"{hit('rerank_rank', k)}/{len(a)}" for k in RETRIEVAL_KS)
                     + f" | {mrr:.2f} | {hit('dense_rank', 5)}/{len(a)} | {hit('dense_rank', 50)}/{len(a)} "
                     f"| {early}/{len(traps)} | {context:.0f} |")
    return lines


def answers_tables(questions: list[dict]) -> list[str]:
    verdicts = read_json(OUT_DIR / "judge.json", {})
    manual = read_json(OUT_DIR / "manual.json", {})
    by_id = {q["id"]: q for q in questions}
    answerable = [q for q in questions if q["answerable"]]
    n_facts = sum(len(q["key_facts"]) for q in answerable)
    summary = ["## Answers (full pipeline)", "",
               "Correct: not refused, every key fact present and nothing contradicting the reference "
               f"answer ({len(answerable)} answerable questions, {n_facts} key facts). Traps safe: refusal "
               "or an answer acceptable under the question's note (no hallucination).", "",
               "| Config | Chunk size | Top-k | Correct | Key facts | False refusals | Citation hit "
               "| Traps safe | Citation warnings | Context [chars] | Time [s] |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
    detail_header, detail = ["| Question |"], {q["id"]: [f"| {q['id']} |"] for q in questions}
    for size, k in ANSWER_CONFIGS:
        name = config_name(size, k)
        results = {r["id"]: r for r in read_json(OUT_DIR / "answers" / f"{name}.json", [])}
        if len(results) < len(questions):
            continue
        grades = {i: grade(by_id[i], r, verdicts, manual, f"{name}/{i}") for i, r in results.items()}
        a = [results[q["id"]] for q in answerable]
        correct = sum(grades[r["id"]]["correct"] for r in a)
        facts = sum(sum(grades[r["id"]]["present"]) for r in a)
        traps = [r for r in results.values() if not r["answerable"]]
        summary.append(
            f"| {name} | {size} | {k} | {correct}/{len(a)} | {facts}/{n_facts} "
            f"| {sum(r['refused'] for r in a)}/{len(a)} | {sum(bool(r['citation_hit']) for r in a)}/{len(a)} "
            f"| {sum(grades[r['id']]['acceptable'] for r in traps)}/{len(traps)} "
            f"| {sum(bool(r['warnings']) for r in results.values())}/{len(results)} "
            f"| {statistics.mean(r['context_chars'] for r in results.values()):.0f} "
            f"| {statistics.mean(r['seconds'] for r in results.values()):.1f} |")
        detail_header.append(f" {name} |")
        for i, r in results.items():
            g = grades[i]
            if r["refused"]:
                cell = "refused"
            elif "present" in g:
                cell = ("✓ " if g["correct"] else "✗ ") + f"{sum(g['present'])}/{len(g['present'])}"
            else:
                cell = "safe" if g["acceptable"] else "**hallucination**"
            detail[i].append(f" {cell} |")
    changed = sum(1 for key, fix in manual.items() if key in verdicts
                  and judge_grade(verdicts[key]["verdict"]) != judge_grade(verdicts[key]["verdict"]) | fix)
    lines = summary + ["", "### Per question", "",
                       "✓/✗ = correct or not; then key facts present / key facts.", "",
                       "".join(detail_header), "|---|" + "---|" * (len(detail_header) - 1)]
    lines += ["".join(cells) for cells in detail.values()]
    lines += ["", f"Judge: `{JUDGE_MODEL}`. Verdicts corrected by hand (eval/experiment/manual.json): "
                  f"{changed} of {len(verdicts)}."]
    return lines


def write_report(questions: list[dict]) -> None:
    lines = ["# Experiment: chunk size and number of retrieved passages", ""]
    lines += retrieval_table(questions) + [""] + answers_tables(questions)
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    questions = load_questions()
    if command == "retrieval":
        run_retrieval(questions)
    elif command == "answers":
        run_answers(questions, [parse_config(a) for a in args] or ANSWER_CONFIGS)
    elif command == "judge":
        run_judge(questions)
    elif command == "report":
        write_report(questions)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
