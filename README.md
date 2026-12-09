# RAG — questions about course materials

The application answers questions (in English or Polish) from a collection of lecture PDFs and
cites its sources (file and page). Everything runs locally: embeddings, reranker and LLM
(Ollama, `qwen2.5:14b`), with no external API. Faithfulness to the sources comes first: the
system should say "I could not find this information" rather than guess.

The interface is in English. The document collection contains both English and Polish lectures,
and each answer is written in the language of the question.

Full project documentation: [docs/RAG_Final_Documentation.pdf](docs/RAG_Final_Documentation.pdf).

![A Polish question answered from an English lecture, with a citation](docs/screenshots/02_answer_pl.png)

## Running

Requirements: Python 3.13, [Ollama](https://ollama.com), about 10 GB of VRAM/RAM for the model.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:14b
streamlit run app.py            # http://localhost:8501
```

On the first run the Hugging Face models (`intfloat/multilingual-e5-base`,
`BAAI/bge-reranker-v2-m3`) are downloaded and the index is built (about 3 min on a CPU for
94 PDFs). The index is rebuilt automatically when files in `pdf_files/` change or when
`INDEX_VERSION` in `rag/index.py` is increased.

## Structure

```
app.py              Streamlit interface
backend.py          layer between the UI and the pipeline (answer(), upload, index state)
rag/ingest.py       text and table extraction from PDFs, splitting into passages
rag/index.py        embeddings + FAISS index (index/chunks_1000/)
rag/retrieve.py     vector search + reranking
rag/generate.py     answer generation, language control, verification
eval/               test set, evaluation script, results
pdf_files/          document collection (94 lectures, 10 courses, English + Polish)
```

## Pipeline

**Indexing**
1. PyMuPDF extracts text page by page; running headers and footers are skipped.
2. Tables are detected with `find_tables()` and written row by row as
   `header: value; …`, so values from different rows do not get mixed. A table that continues
   on the next page inherits its header. Superscripts are kept (`10^23`).
3. Passages of about 1000 characters with a 200-character overlap, within a single page
   (citation = file + page).
4. `multilingual-e5-base` embeddings (Polish and English in one vector space) → FAISS `IndexFlatIP`.

**Answering**
1. Vector search: 50 candidates.
2. Reranking with the `bge-reranker-v2-m3` cross-encoder: top 5, relevance threshold 0.15. If no
   passage is relevant, the system refuses without calling the LLM.
3. Generation (`temperature = 0`) with a prompt that allows only information from the passages,
   requires a citation `[n]` after every sentence and an exact refusal sentence, and forbids
   substituting data about a different object (e.g. another version of a standard).
4. Answer language = question language (detected from function words). An answer in the other
   language or in another script is generated again (at most 3 attempts) and then replaced by a
   refusal.
5. Citation check in code: numbers outside the range of sources → warning.
6. Verification: a second LLM call lists claims not supported by the sources. False alarms are
   filtered out in code: statements about missing information, "claims" that do not appear in
   the answer, and sentences copied almost verbatim from a source.

## In use

| English question, several sources | Not in the documents (they cover Wi-Fi 7, not Wi-Fi 8): refusal |
|---|---|
| ![](docs/screenshots/03_answer_en.png) | ![](docs/screenshots/04_refusal.png) |

New PDFs can be added under "Add new documents"; the index is rebuilt on the next question.

![Adding documents](docs/screenshots/01_start.png)

## Evaluation

```bash
python -m eval.run_eval            # all questions (about 10 min, +3 min if the index is rebuilt)
python -m eval.run_eval Q08 U03    # selected ones; updates only these entries
```

`eval/questions.json` contains 20 questions with the expected answer and the document and page:
15 answerable from the collection (facts, calculations, tables, multi-document and cross-language
questions) and 5 traps (topic outside the collection, a neighbouring fact present in the
collection, a false premise). Results are written to `eval/results.json` and `eval/results.md`
(for manual review).

| Category | Result |
|---|---|
| Answerable questions: correct answer | 15/15 |
| Retrieval: correct page in the top 5 | 15/15 |
| Citation points to the correct document and page | 15/15 |
| Traps: refusal without hallucination | 4/4 |
| False premise (U05) | premise corrected with a citation; second sentence partly ungrammatical |
| Mean answer time | about 26 s, of which about 17 s is reranking on the CPU |

## Limitations

- `qwen2.5:14b` sometimes switches to Chinese in the middle of an answer. A retry with a
  correction usually helps; if it does not, the user gets a refusal.
- Retries use `temperature = 0.3`, so answers that needed them are not fully reproducible. Even at
  `temperature = 0` two runs can differ: U05 was refused in an earlier run.
- Answers in Polish are occasionally ungrammatical, even when their content is right.
- The test set has 20 questions: it is a quality check, not a statistical measurement.
- A table that starts at the top of a page right after a table with the same number of columns
  may wrongly inherit that table's header.
