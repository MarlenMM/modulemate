# Evaluation Datasets and Harnesses

All files in `evaluation/` are original CC0 fictional datasets authored specifically for ModuleMate's automated tests, supervised evidence training, retrieval ablations, and end-to-end generation evaluations. No private user materials are included.

For measured results, negative experiments, and reproduction details, see [docs/EVALUATION.md](../docs/EVALUATION.md) and [docs/EVIDENCE_MODEL_CARD.md](../docs/EVIDENCE_MODEL_CARD.md).

## Supervised Evidence Modeling & NLI Diagnostics

| File | Description | Script |
|---|---|---|
| `evidence_learning.json` | 22 fictional documents, 88 passages, 154 questions (`12 / 5 / 5` disjoint train/calibration/test splits; 1,386 candidate/bundle rows) | `scripts/train_evidence.py`, `scripts/evaluate_evidence.py` |
| `claim_support.json` | Labeled supported, contradicted, and neutral claim pairs for the optional NLI verifier | `scripts/evaluate_support.py` |
| `recorded_conversations.json` | 47 recorded original-fixture answers with source passages for reproducing retrospective NLI false-positive analysis | `scripts/evaluate_recorded_support.py` |

## Retrieval, Intent & Excerpt Fallback

| File | Description | Script |
|---|---|---|
| `retrieval.json` | 46 multi-subject questions across 23 passages in 7 documents (paraphrases, lexical queries, multilingual terms, and 8 out-of-scope queries) | `scripts/evaluate_intelligence.py` |
| `intents.json` | 32 held-out evaluation utterances for the 4-class TF-IDF router (`modulemate/intent_training.json` holds the 120 training utterances) | `scripts/evaluate_intelligence.py` |
| `answer_checks.json` | Reference fact-phrase diagnostics for the 46 retrieval questions | `scripts/evaluate_answers.py` |
| `answer_challenge.json` | 20 additional holdout fact-phrase checks for the extractive fallback path | `scripts/evaluate_answers.py --challenge` |

## Conversational Generation Suites

Run any suite via `scripts/evaluate_conversations.py --suite <name>` (defaults to the prepared local MLX model; opt in to an API via `--provider OpenAI --model <MODEL_ID>`).

| Suite flag | File | Focus |
|---|---|---|
| `general` | `general_documents.json` | 9 multi-domain documents covering precise facts, version conflicts, partial help, follow-ups, text transformation, and prompt-injection text |
| `probe` | `general_probe.json` | Targeted follow-up probe on fresh fictional facts |
| `evidence` | `evidence_transfer.json` | Cross-file references, version conflicts, and `--policy baseline\|full\|adaptive` comparison |
| `partial` | `partial_help.json` | Preparatory step extraction with missing final inputs vs. missing-result controls |
| `synthesis` | `synthesis_challenge.json` | Main ideas, themes, analogies, short facts (`pH = 7`), and cross-passage synthesis |
| `understanding` | `understanding_transfer.json` | Preparation feasibility, conditional rules, and implicit companion-file recovery |
| `source-check` | `source_check_transfer.json` | Incidental topic words, multi-sentence conditional rules, and conceptual reframing |
| `source-scope` | `source_scope_transfer.json` | Explicit negative assertions vs. unstated information gaps |
| `overview` | `overview_transfer.json` | 72-section long-presentation sampled coverage and closing-principle recall |
| `notation` | `notation_transfer.json` | Embedded native-text PDF with a drawn fraction bar testing stacked-equation grouping |
| `challenge` / `transfer` | `conversation_challenge.json`, `conversation_transfer.json` | Additional multi-turn dialogue fixtures |

## Learning Cards & Planner Suites

| Area | Files | Script |
|---|---|---|
| **Learning cards** | `card_materials.json`, `card_transfer.json`, `card_long.json` (72-section repetition stress case) | `scripts/evaluate_cards.py --semantic` (supports `--style` and `--approach legacy`) |
| **Planner & calendars** | `planner_materials.json`, `planner_transfer.json`, `planner_acceptance.json`, `planner_dense.json` (26-row overlapping table) | `scripts/evaluate_planner.py` (supports `--approach free_json` baseline comparison) |

## Diagnostic Interpretation

Automated phrase and constraint flags in these suites are engineering diagnostics rather than semantic accuracy percentages: a valid negation can trigger a literal forbidden substring, and a matching phrase can still accompany a semantic error. Every runner writes complete prose, source contexts, model calls, and timings to the gitignored `results/` directory for inspection.
