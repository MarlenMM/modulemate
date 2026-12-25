<p align="center">
  <img src="docs/assets/modulemate-banner.svg" alt="ModuleMate — local AI study workspace with supervised evidence modeling, constrained inference, and source-bound outputs" width="1200">
</p>

# ModuleMate

**A local-first AI study workspace engineered around verifiable source grounding.** ModuleMate pairs a local instruction LLM (or a session-scoped API provider) with original supervised evidence-scoring heads, adaptive multi-part retrieval recovery, byte-preserving constrained JSON decoding, and multi-layer response verification.

[![Quality](https://github.com/MarlenMM/modulemate/actions/workflows/ci.yml/badge.svg)](https://github.com/MarlenMM/modulemate/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%20%E2%80%93%203.13-176B5B?style=flat)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-176B5B?style=flat)](LICENSE)

[AI Architecture](#ai-and-ml-architecture) · [Evaluation](#evaluation-and-engineering-evidence) · [Workspace](#workspace-capabilities) · [Quick Start](#quick-start) · [Full Docs](docs/ARCHITECTURE.md) · [Model Card](docs/EVIDENCE_MODEL_CARD.md)

---

## System Overview

```mermaid
flowchart LR
    A[Documents & Images] --> B[Subprocess Extraction + Local OCR]
    B --> C[SQLite FTS5 + MiniLM Vector Cache]
    C --> D[Hybrid RRF + 1-Hop File Graph]
    D --> E[Supervised Evidence Heads]
    E -->|Weak Part| F[Bounded Recovery Search]
    F --> G
    E -->|Covered| G[Two-Stage Constrained Generation]
    G --> H[Multi-Layer Verification & Repair]
    H --> I[Source-Bound Answers, Cards & .ics Events]
```

![Assistant answering from an OCR-recovered image label with inspectable source passage](docs/screenshots/assistant-ocr.jpg)

*Application screenshot using original fictional material: OCR recovers `"42 degrees"` from an uploaded image, cites the exact `[image 1 · OCR]` passage, and withholds an unstated temperature unit.*

---

## AI and ML Architecture

Rather than wrapping a single prompt around vector search, ModuleMate separates retrieval, evidence estimation, prose generation, citation binding, and verification into inspectable, testable components.

### 1. Supervised Evidence Modeling ([`learning.py`](modulemate/learning.py), [`train_evidence.py`](scripts/train_evidence.py))

Three L2-regularized logistic heads (**relevance**, **answerability**, and **pairwise ranking**) are trained from scratch over **30 engineered features** (`evidence-features-2`) combining lexical/bigram/sentence/title overlap, question-type and answer-shape alignment, absence/condition/negation cues, MiniLM cosine similarity, and offset-validated SQuAD2 extractive-reader span signals:

- **Disjoint document-grouped dataset** (`evaluation/evidence_learning.json`): **22 original documents, 88 passages, 154 questions, and 1,386 candidate/bundle rows** (`12` train / `5` calibration / `5` test documents; `1,376` signed pairwise ranking differences).
- **Separate Platt calibration & safe serialization:** Calibration fits exclusively on the held-out calibration documents; standardization is folded into schema-checked, non-executable JSON weight artifacts (`modulemate/models/evidence-{lexical,semantic,reader}.json`) with dataset hashes and pinned model revisions.

| Frozen test split (315 candidate/bundle rows) | Answerability AP | Brier score | ECE (10 bins) |
|---|---:|---:|---:|
| Lexical-feature head | 0.9028 | 0.0451 | 0.0430 |
| + Pretrained MiniLM cosine | 0.8962 | 0.0426 | 0.0261 |
| + MiniLM cosine & SQuAD2 reader | **0.9100** | **0.0420** | **0.0318** |

Learned scores remain strictly advisory—never forcing refusals or overriding document scope. See the [Evidence Model Card](docs/EVIDENCE_MODEL_CARD.md) for selective precision/coverage tradeoffs and ranking ablations.

### 2. Adaptive Multi-Part Evidence Recovery ([`adaptive.py`](modulemate/adaptive.py), [`context.py`](modulemate/context.py))

- **Query decomposition & bundle scoring:** Multi-part questions are decomposed into subquestions and scored over both individual passages and combined multi-passage bundles (up to 9,000 chars).
- **Non-regression recovery:** Any part scoring below `0.70` triggers at most one wider scoped search, adopted only if `min(Δ) ≥ -0.08` and `max(Δ) ≥ +0.10` across all parts. If generation still reports missing evidence, one response-driven fallback search can run over newly retrieved allowed passages.
- **1-hop file reference graph & structural overviews:** Explicit links between uploaded documents pull at most two allowed targets over one hop. Broad conceptual and main-idea requests bypass the extractive answerability head in favor of full reads or beginning/middle/end structural sampling with explicit coverage disclosure (`Read N of M passages`).

### 3. Two-Stage Grounded Generation & Constrained Decoding ([`conversation.py`](modulemate/conversation.py), [`evidence.py`](modulemate/evidence.py), [`structured.py`](modulemate/structured.py), [`llm_worker.py`](modulemate/llm_worker.py))

- **Decoupled writing and citation binding:** Local models write natural Markdown first (with a stripped `[ANSWER]` / `[MISSING]` / `[CLARIFY]` marker) without mixing prose with JSON escaping. A second constrained-decoding pass selects request-local `evidence_id` integers from app-partitioned contiguous excerpts; application code binds literal spans and owns citation numbering so the model cannot hallucinate or rewrite source quotes.
- **Byte-preserving MLX grammar adapter:** [`structured.py`](modulemate/structured.py) connects **Outlines Core** directly to MLX without disk/pickle caches, preserving raw byte-level BPE tokens to prevent UTF-8 corruption on partial multi-byte sequences.
- **Isolated inference worker:** [`generation.py`](modulemate/generation.py) / [`llm_worker.py`](modulemate/llm_worker.py) run pinned `Qwen3.5-9B-4bit` (or optional `4B`) inside a dedicated subprocess (`HF_HUB_OFFLINE=1`, `128 MiB` cache cap, `<|` delimiter escaping, per-request KV/memory release, recoverable timeouts). Independent questions exclude prior assistant prose to prevent stale-claim contamination across turns.

### 4. Multi-Layer Response Evaluation & Targeted Repair ([`conversation.py`](modulemate/conversation.py), [`cards.py`](modulemate/cards.py), [`reader.py`](modulemate/reader.py), [`calculations.py`](modulemate/calculations.py), [`support.py`](modulemate/support.py), [`feedback.py`](modulemate/feedback.py))

- **Evidence-quoted factual critic (`AUDIT_SCHEMA`):** Targeted factual, policy, and code answers undergo a structured audit. Negative verdicts must quote both the erroneous draft substring (`12–80` chars) and supporting source span (`12–100` chars) verbatim; unsupported objections are ignored and at most one bounded repair runs.
- **Attributed-quote & AST numeric verification:** Explicit source attributions (`the text states "..."`) are verified verbatim against supplied passages. Explicit arithmetic and descriptive statistics execute through a restricted AST evaluator (`calculations.py`), never `eval` or uploaded code.
- **Extractive QA reader round-trip check for cards:** During card generation, `deepset/minilm-uncased-squad2` independently answers each Q&A draft against its source passage; strong offset-validated disagreement (`margin ≥ 10`, low overlap) triggers a same-passage answer re-binding before model review.
- **Opt-in NLI diagnostic & uncertainty review queue:** An independent `cross-encoder/nli-deberta-v3-small` claim checker (`support.py`) is available as an opt-in diagnostic—left off by default after evaluation showed high false-positive rates on valid paragraph synthesis. [`feedback.py`](modulemate/feedback.py) ranks local messages for human review using user ratings, rare-term citation-coverage hints, and binary entropy over evidence-head probabilities.

### 5. Hybrid Retrieval, Safe Multimodal Ingestion & Session-Scoped Providers ([`retrieval.py`](modulemate/retrieval.py), [`ingest.py`](modulemate/ingest.py), [`ocr.py`](modulemate/ocr.py), [`providers.py`](modulemate/providers.py))

- **Hybrid retrieval:** SQLite FTS5/BM25 fused via Reciprocal Rank Fusion with persistent, SHA-256 digest-checked `all-MiniLM-L6-v2` vectors, optional `ms-marco-MiniLM-L-6-v2` reranking, and alphanumeric identifier gating.
- **Bounded extraction & local OCR:** Subprocess-isolated parsing for PDF, DOCX, PPTX, TXT, Markdown, IPYNB, PNG, JPEG, and WebP (15 MB limit per file), extracting referenced Word headers/footers/notes/text boxes, PowerPoint cached charts/SmartArt, and static notebook outputs without executing code. Local OCR uses Apple Vision (macOS) or Tesseract (Linux/Windows), including outlined-letter vector PDFs and stacked-equation advisories.
- **Session-scoped multi-provider transport:** Supports **Local model**, **Use my API** (OpenAI, Anthropic Messages, Google Gemini, or OpenAI-compatible servers such as Ollama), and **Excerpts only**. API keys stay in browser-session server memory—validated via a synthetic `{"ok":true}` JSON check with no study content, never written to SQLite, `.env`, or exports, with HTTPS enforcement outside loopback, disabled redirects, and zero silent cloud fallback.

---

## Evaluation and Engineering Evidence

| Evaluation | Verified Result | Details |
|---|---|---|
| **Automated regression suite** | **571 passed** (base CI) / **587 passed** (full local ML + OCR + 65-page scan) | `ruff` lint/format clean across all 81 Python files; Python 3.12 & 3.13 + Linux Tesseract CI |
| **Supervised evidence heads** | **0.9100 AP**, **0.0420 Brier**, **0.0318 ECE** (reader variant, frozen test) | 22 docs / 154 questions / 1,386 rows; reproducible JSON weights |
| **Hybrid retrieval ablation** | **42/46 hit@1**, **46/46 hit@3**, **0.953 MRR@6**, **8/8** out-of-scope rejected | Paraphrase hit@1 improved from 14/21 (lexical) to 18/21 (hybrid) |
| **Adaptive context policy** | **7/8 → 8/8** checks at `11.6 s` median vs. `5/8` baseline and `17.3 s` full-doc | Same pinned `Qwen3.5-9B-4bit` generator (`evidence_transfer.json`) |
| **Source-bound learning cards** | **22 case/style runs**, **88 inspected cards** | 100% literal answer/excerpt membership, atomic SQLite saves, reader re-binding |
| **Hybrid planner & `.ics` export** | **32 cases**: **53 ready events**, **17 held uncertain drafts**, **26/26** dense table | Structured column binding + AI review cut dense-table runtime from `196.1 s` (24/26) to `73.6 s` (26/26) |
| **Documented negative results** | NLI auto-veto (`33/47` false/mixed flags), thinking-token budgets, free-JSON dates | Measured and deliberately rejected/gated rather than hidden |

**Dependency audit status:** [`scripts/audit_dependencies.py`](scripts/audit_dependencies.py) audits all **131** locked third-party packages across platforms. One unpatched upstream advisory is tracked with an explicit static check: **Pillow 13.0.0** ([GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) / `CVE-2026-137940`, `ImageMath`); ModuleMate contains no `ImageMath` references.

Full ablations, rejected experiments, model revisions, and known limitations are documented in [docs/EVALUATION.md](docs/EVALUATION.md) and [evaluation/README.md](evaluation/README.md).

---

## Workspace Capabilities

| Workspace | Capabilities |
|---|---|
| **Library** | Organize courses, ingest documents/images with local OCR and reading notices, inspect extracted text with page/slide/cell locators, and cascade-delete derived records. |
| **Assistant** | Explain, summarize, compare, follow up, teach ordered lessons, compute bounded statistics, inspect verbatim sources, and rate responses for local review. |
| **Cards** | Generate Q&A and literal single-blank clozes bound to source spans, edit drafts before atomic saving, and practice with spaced repetition or quizzes. |
| **Planner** | Extract schedule events with deterministic date/time binding, hold ambiguous dates for correction, edit/replace saved events, and export RFC 5545 `.ics` files or Google Calendar links alongside daily capacity-planned study tasks. |

<details>
<summary><strong>Screenshots: Learning Cards and Hybrid Planner</strong></summary>

![Generated learning-card preview with editable question, bound answer, and supporting excerpt](docs/screenshots/cards-preview.jpg)

![Planner with saved events, selective iCalendar export, and import instructions](docs/screenshots/planner-export.jpg)

*Actual application screenshots using original fictional material. `.ics` exports are portable snapshots, not live calendar sync.*

</details>

---

## Quick Start

Local generative inference targets **Apple Silicon**, **Python 3.12 or 3.13**, and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/MarlenMM/modulemate.git
cd modulemate
uv sync --locked --extra ml --extra local
uv run --locked --extra ml --extra local python scripts/prepare_models.py
uv run --locked --extra ml --extra local python scripts/prepare_chat_model.py
uv run --locked --extra ml --extra local streamlit run app.py
```

Open **http://127.0.0.1:8501**, create a course, and upload materials or load the bundled [Learning Lab example](examples/learning-lab.md). Asking how long each study session and break lasts returns **25 minutes of study and a 5-minute break** with its supporting excerpt.

Model preparation downloads pinned public weights into `~/.cache/modulemate/` (~5.5 GiB for the default `9B` 4-bit MLX generator). Once prepared, inference runs completely offline. Keep `--extra ml --extra local` on `uv run` commands so `uv` preserves the optional runtimes.

<details>
<summary><strong>Other platforms, session APIs, and the 4B variant</strong></summary>

The library, lexical search, excerpt mode, manual/cloze cards, review, tasks, and calendar tools run on any platform without ML extras:

```sh
uv sync --locked
uv run --locked streamlit run app.py
```

To use an external or local API server (OpenAI, Anthropic, Google Gemini, or a local Ollama server such as `http://127.0.0.1:11434/v1`), select **Answer engine → Use my API** in the sidebar. See [docs/API_PROVIDERS.md](docs/API_PROVIDERS.md) for protocols, limits, and troubleshooting.

To run the smaller `4B` MLX generator, set `MODULEMATE_CHAT_VARIANT=4b` in a local `.env` before running `prepare_chat_model.py` and starting the app. On Linux/Windows, local OCR requires [Tesseract with English data](https://tesseract-ocr.github.io/tessdoc/Installation.html) (`tesseract-ocr` and `tesseract-ocr-eng` on Ubuntu).

</details>

<details>
<summary><strong>Run verification and training scripts</strong></summary>

```sh
# Base tests, lint, release guard, and dependency audit
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked python scripts/check_release.py --history
uv run --locked python scripts/audit_dependencies.py

# Retrain and evaluate the supervised evidence heads
uv run --locked python scripts/train_evidence.py
uv run --locked python scripts/evaluate_evidence.py --split test

# Full local ML + OCR + 65-page scan suite (after prepare_models.py & prepare_support_model.py)
MODULEMATE_TEST_LOCAL_ML=1 MODULEMATE_TEST_OCR=1 MODULEMATE_TEST_OCR_STRESS=1 \
  uv run --locked --extra ml --extra local pytest -q
```

</details>

---

## Data Privacy, Storage, and License

ModuleMate runs as a single-user local workspace bound to `127.0.0.1` with no accounts, passwords, or shared backend. SQLite stores extracted text, vectors, and study records with private filesystem permissions (`0600`, unencrypted at rest) and writes automatic online backups before schema upgrades. Original uploads are discarded after extraction; deleting a document atomically removes its passages, vectors, derived cards/reviews, derived events, and course chat history. See [docs/PRIVACY_AND_DEPLOYMENT.md](docs/PRIVACY_AND_DEPLOYMENT.md) and [docs/MIGRATION.md](docs/MIGRATION.md).

Released under the [MIT License](LICENSE). Original evaluation datasets are CC0; pretrained model weights retain their upstream licenses.

Built with [Streamlit](https://streamlit.io/), [MLX LM](https://github.com/ml-explore/mlx-lm), [Outlines Core](https://github.com/dottxt-ai/outlines-core), [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B), [Sentence Transformers](https://www.sbert.net/), [scikit-learn](https://scikit-learn.org/), and [icalendar](https://icalendar.readthedocs.io/).
