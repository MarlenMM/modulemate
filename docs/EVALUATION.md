# Evaluation and Verification

ModuleMate separates automated engineering regressions, supervised evidence ablations, controlled end-to-end generation evaluations, and documented negative experiments. All public evaluation suites use original CC0 fictional materials so every result is reproducible without private data.

---

## 1. Automated Quality Suite and CI

| Check | Result | Scope |
|---|---|---|
| Base test suite (`uv run --locked pytest -q`) | **571 passed**, 16 opt-in skipped | Parsing, storage/migrations, scope isolation, FTS5, evidence models, conversation contracts, cards, planner, `.ics` export, mocked HTTP providers, Streamlit AppTests |
| Full local suite (ML + native OCR + 65-page OCR stress) | **587 passed** | Adds real offline neural retrieval/reader/NLI checks (`tests/test_local_models.py`) and native OCR + 65-page scanned PDF stress tests (`tests/test_ocr.py`) |
| Static analysis (`ruff check .`, `ruff format --check .`) | **Clean** (81 Python files) | Lint rules (`E`, `F`, `I`, `UP`, `B`) and formatting |
| Release guard (`scripts/check_release.py --history`) | **Passed** | Scans tracked files and reachable Git history/tags for secrets, weights, databases, runtime paths, and home directories |
| Lockfile exports | **In sync** | `requirements.txt`, `requirements-ml.txt`, `requirements-local.txt` match `uv.lock` |
| Cross-platform dependency audit (`scripts/audit_dependencies.py`) | **131 locked packages audited** | Checks all platform and optional `uv.lock` entries via `pip-audit` |

[GitHub Actions CI](https://github.com/MarlenMM/modulemate/actions/workflows/ci.yml) runs lint, formatting, release checks, the base test suite, deterministic evaluation scripts, requirements-export sync, and lockfile auditing across Python 3.12 and 3.13, plus a dedicated Linux Tesseract OCR job (`local-ocr`) and an on-demand `local-models` workflow.

### Dependency Advisory Status

`scripts/audit_dependencies.py` reports one upstream advisory with no published fix as of December 2026: **Pillow 13.0.0** ([GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) / `CVE-2026-137940`, affecting `ImageMath`). Static inspection confirms ModuleMate has no direct references to `ImageMath` or `_imagingmath`. CI emits a warning only while that exact unpatched condition holds; any new advisory, available fix version, or direct `ImageMath` import fails the build.

---

## 2. Supervised Evidence Modeling and Retrieval Ablations

### Frozen Test Partition — Evidence Heads

Evaluated on `evaluation/evidence_learning.json` (22 original documents, 88 passages, 154 questions; disjoint 12/5/5 train/calibration/test document splits; 315 test candidate/bundle rows). Re-training from the public dataset reproduces all three committed JSON weight artifacts (`modulemate/models/evidence-{lexical,semantic,reader}.json`).

| Variant | Answerability AP | Brier score | ECE (10 bins) | Candidate fusion hit@1 (25 test Qs) |
|---|---:|---:|---:|---:|
| Lexical features only | 0.9028 | 0.0451 | 0.0430 | — |
| + MiniLM dense cosine | 0.8962 | 0.0426 | 0.0261 | 22 / 25 (baseline 20 / 25) |
| + MiniLM cosine & SQuAD2 reader | **0.9100** | **0.0420** | 0.0318 | **23 / 25** (100% gold @ 3) |

Average precision measures evidence classification quality, not end-to-end generative accuracy. Even the reader-assisted head makes 18 classification errors at threshold `0.50` (including confident false positives on incomplete compound questions), which is why runtime scores act strictly as advisory recovery signals rather than refusal vetoes. See the [Evidence Model Card](EVIDENCE_MODEL_CARD.md) for selective coverage curves and calibration details.

### Hybrid Retrieval Ablation

Evaluated on `evaluation/retrieval.json` (46 multi-subject questions across 23 passages in 7 documents, including 21 paraphrase questions, multilingual lexical queries, and 8 unrelated out-of-scope queries):

| Retrieval method | Passage hit@1 | Passage hit@3 | MRR@6 | Out-of-scope rejected |
|---|---:|---:|---:|---:|
| Lexical (SQLite FTS5/BM25) | 38 / 46 (82.6%) | 43 / 46 (93.5%) | 0.866 | 8 / 8 |
| Dense only (`all-MiniLM-L6-v2`) | 42 / 46 (91.3%) | 45 / 46 (97.8%) | 0.946 | 8 / 8 |
| **Hybrid RRF (deployed default)** | **42 / 46 (91.3%)** | **46 / 46 (100%)** | **0.953** | **8 / 8** |
| Hybrid + cross-encoder passage rerank | 42 / 46 (91.3%) | 45 / 46 (97.8%) | 0.946 | 8 / 8 |

Paraphrase hit@1 increased from `14/21` (lexical) to `18/21` (hybrid). In the 100-document / 3,700-passage synthetic scale benchmark (`scripts/benchmark.py`), exact alphanumeric identifier queries scored `100/100` hits. On the excerpt-only fallback diagnostic (`scripts/evaluate_answers.py --local-ml`), reference phrases matched on `45/46` development questions and `18/20` challenge questions with `100%` resolvable citations.

### Same-Generator Evidence-Policy Comparison

Evaluated on `evaluation/evidence_transfer.json` (6 original documents, 8 turns including cross-file references, version conflicts, partial preparation help, and unstated attributes) using the same pinned local `Qwen3.5-9B-4bit` generator:

| Context policy | Constraint checks | Median latency (Apple Silicon) | Notes |
|---|---:|---:|---|
| Baseline selection | 5 / 8 | 10.29 s | Missed cross-file reference under keyword narrowing |
| Full selected documents | 7 / 8 | 17.34 s | Higher context cost across all documents |
| **Adaptive evidence + 1-hop links** | **7 / 8** | **11.60 s** | Followed explicit file link; after presentation & topic-focus fixes reached **8 / 8** |

---

## 3. Documented Negative Results and Rejected Designs

Several plausible enhancements were empirically tested and deliberately rejected or gated off after manual inspection of real model outputs:

1. **Broad NLI auto-veto (`cross-encoder/nli-deberta-v3-small`):** Scored `12/15` on short controlled claims (`evaluation/claim_support.json`), but flagged **33 of 47** full recorded paragraph answers (`scripts/evaluate_recorded_support.py`) due to false flags on valid synthesis, dates, and paraphrased explanations. Retained strictly as an opt-in research diagnostic (`MODULEMATE_SUPPORT=off`).
2. **Local thinking/reasoning-token mode:** Testing Qwen3.5 with 4,000-token and 512-token thinking budgets caused severe latency spikes (~93 s on simple lookups) and output-limit truncation failures without reliably fixing negative-vs-unknown confusions. Direct generation (`enable_thinking=False`, temperature `0.7`, top-p `0.8`, top-k `20`, seed `42`) was retained.
3. **Free-form card answer writing:** Allowing the generator to paraphrase card backs altered modal qualifiers (e.g., turning *"can"* into *"will"*). Replacing free answers with app-owned literal spans selected by `answer_id` and app-constructed clozes eliminated paraphrase drift.
4. **Free-JSON timestamp extraction & dense-table writer batches:** Asking the generator for raw ISO timestamps produced invented/mismatched fields (`6` matched, `2` extra/mismatched, `7` missed on the 11-case baseline). For a 26-row overlapping calendar table, a single writer batch hit generation limits (`0` drafts) and row batching recovered `24/26` in `196.1 s`; direct structured column binding plus AI relevance/source review recovered all **`26/26` events in `73.6 s`**.
5. **Automatic citation-gap relabeling & broader critics:** An extra relabeling pass added ~5 s latency without resolving omitted citations; expanding the model critic to comparisons/illustrations approved unsupported details it was meant to catch. Both were reverted in favor of targeted factual auditing and local human-review hints.
6. **Alternative encoder (`multi-qa-MiniLM-L6-cos-v1`) & passage-level reranking default:** `multi-qa-MiniLM` underperformed `all-MiniLM-L6-v2` (`82.6%` reranked hit@1; `7/8` out-of-scope rejections). Cross-encoder passage reranking reduced hit@3 from `46/46` to `45/46`, so hybrid RRF remains the default.

---

## 4. End-to-End Subsystem Verification

All end-to-end local-model evaluations used pinned `mlx-community/Qwen3.5-9B-4bit` against isolated temporary SQLite databases and original fictional material.

### Conversational Understanding and Local OCR

- **Conversation suites:** Evaluated across `general_documents`, `evidence_transfer`, `partial_help`, `synthesis_challenge`, `understanding_transfer`, `source_check_transfer`, `source_scope_transfer`, `overview_transfer`, and `notation_transfer` (covering OCR labels, short `pH = 8` facts, 72-section sampled overviews, independent-turn history isolation, partial preparation steps, unknown-vs-negative scope, and stacked-PDF fraction advisories).
- **OCR stress:** Native Apple Vision / Tesseract parsing recovered native, scanned, mixed, image-upload, and outlined-letter PDF fixtures, including a synthetic **65-page scanned PDF** recovering all 65 locations (`6.36 s` observed on Apple Silicon).

![Assistant answering from an OCR-recovered label with source passage expanded](screenshots/assistant-ocr.jpg)

![Conceptual synthesis connecting multiple passages to explain a presentation's main principle](screenshots/assistant-synthesis.jpg)

![Sampled overview over a 72-passage document with explicit read-coverage disclosure](screenshots/assistant-sampled-overview.jpg)

### Source-Bound Learning Cards

- **Evaluation matrix:** **22 case/style runs** across `card_materials.json`, `card_transfer.json`, and `card_long.json` (72-section repetition stress test) produced **88 retained cards**, every one manually inspected against its supporting excerpt, passing exact answer/quote membership and atomic SQLite saving.
- **Reader disagreement repair:** In the 72-section long-document test, the SQuAD2 extractive reader caught a mismatched answer span on an audit question (`margin ≥ 10` disagreement) and triggered a same-passage answer re-binding while preserving the question.

![Generated learning-card preview with editable question, bound answer, and supporting excerpt](screenshots/cards-preview.jpg)

![Spaced review displaying revealed answer and exact source evidence](screenshots/cards-review.jpg)

### Material-Based Planner and Calendar Export

- **Evaluation matrix:** **32 cases** across `planner_materials.json`, `planner_transfer.json`, `planner_acceptance.json`, and `planner_dense.json` produced **53 ready events** matching all specified fields and **17 held uncertain drafts** (zero extra/mismatched ready events in the matrix). Every ready event passed source membership, saved transactionally, and round-tripped cleanly through RFC 5545 `icalendar` parsing with UTF-8 line folding.
- **DST & revision integrity:** Independent `dateutil` recurrence expansion verified 9 weekly 10:00 local occurrences across a `America/New_York` DST transition with an `EXDATE` exception; saved edits preserved stable `UID` values and incremented `SEQUENCE`.

![Planner extraction preview separating confirmed events from uncertain drafts](screenshots/planner-preview.jpg)

![Saved planner events with selective iCalendar export and import instructions](screenshots/planner-export.jpg)

### Session-Scoped Providers and 2.7.1 SQLite Verification

- Simulated HTTP suites (`tests/test_providers.py`, `tests/test_provider_ui.py`) verify OpenAI, Anthropic Messages, Gemini compatibility, and local loopback endpoints for request formatting, synthetic connection checks, error handling, cooldowns, session isolation, key disposal, and engine switching.
- Python 3.13 verification confirmed zero unclosed SQLite connection warnings during startup, schema migration, and manual backups (`tests/test_storage.py`).

---

## 5. Pinned Pretrained Models

| Role | Model | Pinned Hugging Face revision |
|---|---|---|
| Local generator (default) | `mlx-community/Qwen3.5-9B-4bit` | `8b2b98c00a6b4d291155e4890773ca8f769aee53` |
| Local generator (optional) | `mlx-community/Qwen3.5-4B-4bit` | `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` |
| Semantic encoder | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Cross-encoder reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Extractive QA reader | `deepset/minilm-uncased-squad2` | `934656cdda79824eabf503ed56e15c01ddbdbe3f` |
| Optional NLI diagnostic | `cross-encoder/nli-deberta-v3-small` | `fa2804872c3b4bd748f38c0185cc85775361e735` |

---

## 6. Reproducing Verification

```sh
# 1. Base CI checks (no model downloads required)
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python scripts/check_release.py --history
uv run --locked pytest -q
uv run --locked python scripts/evaluate.py
uv run --locked python scripts/evaluate_intelligence.py
uv run --locked python scripts/evaluate_answers.py
uv run --locked python scripts/evaluate_evidence.py --split test
uv run --locked python scripts/audit_dependencies.py

# 2. Full local ML + OCR + support diagnostic suite
uv sync --locked --extra ml --extra local
uv run --locked --extra ml --extra local python scripts/prepare_models.py
uv run --locked --extra ml --extra local python scripts/prepare_support_model.py
MODULEMATE_TEST_LOCAL_ML=1 MODULEMATE_TEST_OCR=1 MODULEMATE_TEST_OCR_STRESS=1 \
  uv run --locked --extra ml --extra local pytest -q

# 3. Local generative evaluations (requires scripts/prepare_chat_model.py)
uv run --locked --extra ml --extra local python scripts/evaluate_conversations.py --suite general
uv run --locked --extra ml --extra local python scripts/evaluate_cards.py \
  --fixture evaluation/card_materials.json evaluation/card_transfer.json evaluation/card_long.json --semantic
uv run --locked --extra ml --extra local python scripts/evaluate_planner.py \
  --fixture evaluation/planner_dense.json evaluation/planner_materials.json evaluation/planner_transfer.json evaluation/planner_acceptance.json
```

## Scope and Known Limitations

- **Diagnostic benchmarks:** Authored evaluation suites verify concrete failure modes and system contracts; they are not blinded open-domain accuracy benchmarks.
- **Provenance vs. entailment:** Literal span binding guarantees that quoted evidence appears in the source, not that every higher-level inference or synthesis is error-free. Model critics and readers remain fallible.
- **Multimodal bounds:** Local OCR recovers printed text within bounded time/pixel budgets; complex equations, diagram arrows, handwriting, and non-standard table layouts remain limited.
- **Calendar snapshots:** `.ics` exports are portable snapshots; live two-way calendar sync is out of scope. Hosted API tests use simulated HTTP responses rather than live billed accounts.
