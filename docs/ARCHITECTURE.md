# ModuleMate Architecture

ModuleMate is a local-first AI study workspace that combines deterministic document processing, hybrid retrieval, supervised evidence modeling, constrained local/API generation, multi-layer response verification, and transactional SQLite persistence.

## System Pipeline

```mermaid
flowchart TD
    A[User Documents & Images] --> B[Isolated Subprocess Extraction + Local OCR]
    B --> C[SQLite + FTS5 + Digest-Checked Vector Cache]
    C --> D[Hybrid Retrieval: FTS5 + MiniLM + RRF + Reranker]
    D --> E[Context Assembly & 1-Hop File Reference Graph]
    E --> F[Supervised Evidence Heads: Relevance / Answerability / Rank]
    F -->|Weak Part Score| G[Bounded Single-Hop Recovery Search]
    G --> H
    F -->|Sufficient or Broad Overview| H[Two-Stage Generation]
    H --> I[Stage 1: Natural Markdown Writer]
    I --> J[Stage 2: Constrained Evidence-ID Binding]
    J --> K[Verification: Critic, Quote Check, AST Math, Optional NLI]
    K --> L[Source-Bound Answers, Cards & Calendar Events]
```

## Module Map

| Layer | Modules | Responsibility |
|---|---|---|
| **Interface** | `app.py`, `planner_ui.py`, `provider_ui.py` | Single-user Streamlit workspace, session-scoped provider controls, course/document scope persistence, editable drafts |
| **Ingestion & OCR** | `ingest.py`, `extract_worker.py`, `document_parts.py`, `ocr.py` | Subprocess-bounded parsing for PDF/DOCX/PPTX/TXT/MD/IPYNB/images, static Office/notebook parts, Apple Vision / Tesseract OCR |
| **Search & Retrieval** | `search.py`, `retrieval.py`, `local_models.py`, `reader.py`, `intent.py` | SQLite FTS5/BM25, persistent MiniLM embeddings, RRF fusion, optional cross-encoder reranking, SQuAD2 extractive reader, TF-IDF intent classifier |
| **Evidence ML & Context** | `learning.py`, `adaptive.py`, `context.py`, `requests.py` | 30-feature supervised logistic heads, Platt calibration, multi-part decomposition, bounded adaptive recovery, 1-hop uploaded-file reference graph |
| **Generation & Grammars** | `assistant.py`, `conversation.py`, `evidence.py`, `prompts.py`, `schemas.py`, `structured.py`, `generation.py`, `llm_worker.py`, `dialogue.py` | Orchestration, two-stage prose/evidence generation, Outlines Core byte-preserving MLX grammar adapter, isolated MLX worker subprocess, extractive fallback |
| **Verification & Review** | `calculations.py`, `support.py`, `feedback.py` | Bounded AST arithmetic/statistics verifier, opt-in DeBERTa NLI claim checker, entropy-weighted human review queue |
| **Study Workflows** | `cards.py`, `study.py`, `planner.py`, `planner_dates.py`, `calendar_io.py` | Source-bound Q&A/cloze card generation with reader disagreement repair, spaced repetition, hybrid date extraction, RFC 5545 `.ics` export |
| **Storage & Config** | `db.py`, `settings.py` | Transactional SQLite schema v5, pre-migration online backups, foreign-key deletion cascades, `.env` loading |

---

## 1. Ingestion, Static Document Parts, and Local OCR

`ingest.py` runs format extraction inside a bounded subprocess (`extract_worker.py`) to isolate parser memory and runtime failures from the Streamlit process. Uploads are capped at 15 MB per file (5 files / 30 MB per batch) with archive-expansion and character/unit limits (`60 MB` archive expansion, `2,000,000` characters, `500` units). Text is chunked along Markdown and heading boundaries while preserving document names and page, slide, section, cell, or image locators. Original uploaded binaries are discarded after extraction; only extracted text and reading notices are persisted.

`document_parts.py` extracts non-body static content without executing code, macros, workbooks, or external links:
- **Word (`.docx`):** Referenced headers, footers, footnotes, endnotes, text boxes, and embedded pictures.
- **PowerPoint (`.pptx`):** Slide text, speaker notes, grouped pictures, cached native chart values (retaining category/X/Y/series alignment and raw number formats), and referenced SmartArt labels.
- **Notebooks (`.ipynb`):** Static code/markdown cells, saved text outputs, and raster image outputs/attachments. Cells are never executed or recomputed.

`ocr.py` performs local text recognition using Apple Vision on macOS and an installed Tesseract engine on Linux/Windows. PDFium renders raster-containing PDF pages (including mixed native/image pages) and pages without native text (such as outlined-letter vector PDFs), while preserving native text separately. Recognition operates under strict per-session budgets (`24M` pixels, `2,600 px` max side, up to `500` images, `35 s` elapsed time) with request-local duplicate caching. Low-confidence transcriptions remain usable with explicit inspection notices and never function as source-credibility gates.

---

## 2. Hybrid Retrieval and Persistent Vector Cache

`search.py` implements Unicode-normalized SQLite FTS5/BM25 lexical search with heading preference for short topics.

`retrieval.py` layers dense semantic retrieval over FTS5 using pinned local weights managed by `local_models.py`:
- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (384-d normalized mean-pooled window embeddings).
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (optional cross-encoder fusion stage).
- **Extractive reader:** `deepset/minilm-uncased-squad2` (`reader.py`), producing offset-validated source spans and answer-versus-null logit margins.

Embeddings are persisted in SQLite (`embeddings` table) keyed by `(chunk_id, model)` with a SHA-256 digest of `(document_id, text)`. Database write locks are never held during model inference; chunk identities and course/document scopes are revalidated before caching and before returning results. `RetrievalIndex` caches scoped vectors and batches query embeddings only for the lifetime of a single request, validating scope and model identity on every access. Queries containing alphanumeric identifiers (such as document codes) restrict candidate pools to matching documents so semantically similar noise does not displace exact references.

---

## 3. Supervised Evidence Modeling and Adaptive Recovery

`learning.py` runs three original L2-regularized logistic heads—**relevance**, **answerability**, and **pairwise ranking**—loaded from schema-checked, non-executable JSON weight artifacts in `modulemate/models/` (`evidence-lexical.json`, `evidence-semantic.json`, `evidence-reader.json`). Each artifact records its 30-feature schema, feature version (`evidence-features-2`), pretrained encoder/reader revisions, dataset SHA-256 hash, and separate fit/calibration document lists. Separate Platt calibrators map raw relevance and answerability logits to advisory probability estimates. See the [Evidence Model Card](EVIDENCE_MODEL_CARD.md) for feature definitions, splits, and ablations.

`adaptive.py` uses these advisory heads during question answering without ever allowing a classifier score to force a refusal or authorize unselected documents:
1. **Multi-part decomposition:** Complex queries are split into subquestions while preserving the complete request.
2. **Individual & bundle scoring:** Candidate passages and their combined multi-passage context (up to 9,000 characters) are scored with lexical, cosine, and offset-validated SQuAD2 reader features.
3. **Bounded single-hop recovery:** If any question part scores below `0.70` and the selected scope is not already completely read, one wider scoped retrieval pass runs for the weak parts. The expanded context is adopted only under a non-regression rule (`min(Δ) ≥ -0.08` and `max(Δ) ≥ +0.10`), protecting already-covered parts.
4. **Response-driven fallback:** If the initial generation still reports missing information and additional allowed passages exist, `recover_missing_context` permits one second generation attempt over the wider context.
5. **Broad-overview bypass:** Main-idea, takeaway, and whole-presentation requests (`requests.py`, `context.py`) bypass the extractive answerability head and use structural coverage—reading short selections completely or sampling across the beginning, middle, and end with explicit passage-count disclosure (`Read N of M passages`).

`context.py` also resolves document/lecture aliases, expands adjacent same-document passages, preserves both sides of comparisons, maintains a bounded 1-hop uploaded-file reference graph (at most two allowed targets, never guessing duplicate filenames), and manages ordered multi-part lesson cursors.

---

## 4. Two-Stage Grounded Generation and Constrained Decoding

`assistant.py` coordinates turn planning, scope authorization, deterministic calculation fast paths, adaptive context assembly, and generation. When no conversational generator is enabled, `dialogue.py` and `intent.py` (a 4-class word/character TF-IDF logistic router trained on `modulemate/intent_training.json`) provide a clearly labeled **Excerpt mode**.

`generation.py` and `llm_worker.py` manage the local Apple Silicon MLX runtime (`mlx-community/Qwen3.5-9B-4bit`, optional `4B` variant) inside a single bounded subprocess communicating via line-delimited JSON. Keeping MLX isolated makes timeouts recoverable, separates Metal thread state from Streamlit reruns, disables Hub networking/telemetry (`HF_HUB_OFFLINE=1`), bounds allocator caches (`128 MiB`), escapes role delimiters (`<|`) inside task JSON, and clears per-request KV/prompt frames after every turn.

`structured.py` provides a lightweight MLX adapter for **Outlines Core** (`Guide`, `Index`, `Vocabulary`) without disk/pickle caches. Because Qwen uses reversible byte-level BPE, `byte_vocabulary` maps vocabulary entries as raw byte sequences rather than decoded strings, avoiding UTF-8 replacement corruption on partial multi-byte tokens while constraining JSON decoding to the schemas defined in `schemas.py`.

`conversation.py`, `prompts.py`, and `evidence.py` implement a **two-stage grounding contract** for local and local-compatible models:
- **Stage 1 (Natural prose):** The writer generates natural Markdown prefixed by a response-type marker (`[ANSWER]`, `[MISSING]`, `[CLARIFY]`) without formatting JSON or writing inline citation tables. Independent material questions exclude prior assistant prose from writer input to prevent stale-claim contamination; genuine follow-ups retain only the bounded segment starting at the latest independent material answer.
- **Stage 2 (Constrained evidence binding):** `evidence.py` partitions supplied passages into contiguous, whitespace-normalized excerpts with request-local `evidence_id` keys. Under `METADATA_SCHEMA` constrained decoding, the labeler selects `evidence_id` integers rather than regenerating quote text. Application code binds those IDs to literal source spans and owns final inline citation numbering (`[1]`, `[2]`, …). Complete short source bodies (such as `pH = 8`) remain valid evidence. Hosted APIs use a single-call JSON path (`ANSWER_SCHEMA`) subject to identical source-ID and verbatim quote validation.

Additional grounding safeguards in `evidence.py` and `conversation.py` include:
- Dropping unsolicited model-written bibliographies/source footers while preserving fenced code and requested quotations.
- Presenting literal information-gap hints separately from direct negative assertions so *"not specified"* is not conflated with *"does not exist."*
- Emitting per-document stacked-PDF-equation advisories (`source_notation_limits`) when vertical math extraction may have lost fraction grouping.
- Separating procedural preparation requests from institutional permission checks and attaching pure omission notes verbatim beside supported preparation steps.

---

## 5. Multi-Layer Response Verification and Human Review

1. **Bounded factual critic (`conversation.py`, `AUDIT_SCHEMA`):** Targeted factual, policy, and code responses undergo a structured audit pass. Negative verdicts must quote both the erroneous draft span (`12–80` chars) and supporting source span (`12–100` chars) verbatim; unsupported objections are ignored, refusals are never overturned into invented answers, and critic outages never erase a valid primary answer. At most one bounded repair runs.
2. **Attributed-quote verification (`unsupported_attributed_quotes`):** Explicit source attributions (e.g., *"the text states '...'"*) are checked verbatim against supplied passages (ignoring terminal punctuation inside quotation marks). Unmatched attributions trigger one source-only correction pass or remain disclosed in the source panel.
3. **Deterministic numeric verification (`calculations.py`):** A restricted AST arithmetic and descriptive-statistics evaluator executes explicit numerical requests and validates explicit numeric assertions (means, odd/even medians, sample/population variance, counts) without ever running `eval` or uploaded code.
4. **Opt-in independent NLI diagnostic (`support.py`):** A pinned local `cross-encoder/nli-deberta-v3-small` model can evaluate sentence-level claims against focused premise windows and combined cited passages. Disabled by default (`MODULEMATE_SUPPORT=off`) after evaluation showed high false-positive rates on valid paragraph synthesis; diagnostic only, never a silent veto.
5. **Local human-review queue (`feedback.py`):** Combines user answer ratings, error states, rare-term citation-coverage hints (`citation_coverage_hints`), and binary entropy over advisory evidence-head probabilities to rank messages for human review. Feedback is stored in SQLite message metadata and is never automatically used to retrain models.

---

## 6. Source-Bound Learning Cards and Spaced Practice

`cards.py` implements generated Q&A and single-blank cloze cards independently of chat:
- **App-owned spans and clozes:** Passages are sampled across document positions (with optional local semantic topic ranking). Application code extracts literal candidate answer spans; the generator selects an `answer_id` and writes the question (`DECK_SCHEMA`). For clozes, application code masks the selected phrase directly in the literal source sentence, preserving units, operators (`<` vs `<=`), negation, and bounds. Recognized two-column Markdown tables and short labeled numerical facts use dedicated deterministic paths.
- **Dual verification & reader re-binding:** Each draft undergoes individual model review (`CARD_REVIEW_SCHEMA`) checking premise, subject/agent fidelity, conditions, and topic alignment. In parallel, the SQuAD2 extractive reader independently answers each Q&A question against its source passage; a strong, offset-validated disagreement (logit margin `≥ 10` with low overlap) requests a same-passage answer re-binding before review, while weak or no-answer reader outputs never veto a card.
- **Deduplication & atomic persistence:** Lexical and optional embedding checks merge duplicates while preserving distinct values, inequalities, subjects, and table targets. Previews are editable and course-scoped with isolated widget state; `Store.add_cards` reauthorizes every passage, locator, and exact quotation inside a single write transaction.

`study.py` provides offline source-cloze fallback generation, spaced-repetition scheduling (`Again`/`Hard`/`Good`/`Easy`), practice quizzes (which leave schedules unchanged), and deterministic daily capacity-aware study-task planning.

---

## 7. Hybrid Temporal Extraction and Calendar Export

`planner_dates.py`, `planner.py`, `planner_ui.py`, and `calendar_io.py` implement material-based schedule extraction separately from study tasks:
- **Literal temporal candidates (`planner_dates.py`):** Deterministically enumerates literal dates, clock times, time zones, offsets, and durations. Ambiguous numeric formats, missing years (without an unambiguous same-document term heading), unclear clocks/zones, relative dates, and weekday mismatches are flagged as issues rather than guessed from today's date.
- **Hybrid semantic selection & review (`planner.py`):** Scans all selected passages and reviews up to 180 date-bearing sections per request (with a saved continuation cursor for larger selections). Recognized explicit calendar tables (`Event`/`Date`/`Time`/`Location`) map columns directly and undergo AI relevance/source review without a redundant writer call; overlapping chunk splits prefer complete same-context rows. Prose sections select candidate/date/time/duration IDs via `EVENT_SCHEMA`, followed by per-event source review (`REVIEW_SCHEMA`). Uncertain or tentative drafts stay unchecked for human correction.
- **Standards-based calendar export (`calendar_io.py`):** Validates dates, IANA time zones, DST gaps/folds, and bounded weekly recurrence (up to 2 years with `VTIMEZONE` and `EXDATE` exceptions), then serializes RFC 5545 `.ics` snapshots via `icalendar`. All-day end dates are exported exclusively; timed deadlines without an explicit end remain point events; event IDs supply stable `UID` values and saved edits/explicit replacements increment `SEQUENCE`. Eligible single events with a representable end also generate Google Calendar template URLs.

---

## 8. Session-Scoped Provider Transport

`provider_ui.py` and `providers.py` expose three explicit engine modes in the sidebar: **Local model**, **Use my API**, and **Excerpts only**. Supported API protocols are OpenAI Chat Completions, Anthropic Messages, Google Gemini's OpenAI-compatible endpoint, and custom OpenAI-compatible endpoints (including local loopback servers such as Ollama at `http://127.0.0.1:11434/v1`).

Credentials live strictly in the active browser session's server memory—never in SQLite, exports, `.env`, or shared caches. Before activation, a synthetic `{"ok":true}` JSON check validates the key and model without sending study content. Each session owns an isolated `httpx.Client` pool (`follow_redirects=False`, `trust_env=False`), strict request/response byte limits (`160 KB` / `256 KB`), HTTPS enforcement outside loopback, credential reflection checks, and a maximum of two explicit parameter-compatibility adjustments (never retrying rate limits, timeouts, auth failures, or server errors). Local failures never silently fall back to a hosted provider.

---

## 9. Persistence and Schema Migrations

`db.py` manages a single-user local SQLite workspace (`data/modulemate.sqlite3`, overridable via `MODULEMATE_DATA_DIR` in `settings.py`) with `0600` private permissions, WAL mode, `PRAGMA foreign_keys = ON`, and explicit connection closing during startup, migration, and backup. Schema v5 stores courses, documents, chunks, FTS5 indexes, model-versioned embeddings, messages, cards, `card_sources`, reviews, tasks, `planner_events`, and `event_sources`. Deleting any supporting document cascades atomically to passages, vectors, derived cards/reviews, derived events, and that course's chat history. Opening an older schema automatically writes a private online SQLite backup (`pre-v{3,4,5}`) before migrating atomically.
