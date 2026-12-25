# Evidence Model and Data Card

ModuleMate pairs a pretrained conversational model with original supervised evidence-scoring heads. The generator, semantic encoder, cross-encoder reranker, and extractive QA reader use pinned pretrained weights. The relevance, answerability, and pairwise ranking heads are trained from scratch on an original document-grouped annotated dataset.

## Tasks and Architecture

Thirty numerical features (`evidence-features-2` in `modulemate/learning.py`) capture lexical overlap, structural coverage, question-type/answer-shape alignment, absence/condition/negation cues, dense semantic cosine similarity, and offset-validated SQuAD2 extractive-reader signals (span presence, bounded answer-versus-null logit margin, and relative span length). Raw cosines and reader margins are never treated as calibrated probabilities.

Three L2-regularized logistic heads are fitted with `C=0.3`, balanced class weights, standardized inputs, and `random_state=2026` (`scripts/train_evidence.py`):

- **Relevance head:** Predicts whether a passage contains any requested information (grade `> 0`, including partial support).
- **Answerability head:** Predicts whether a candidate passage or document bundle supplies the complete annotated answer (grade `== 2`). Partial support counts as negative.
- **Pairwise ranking head:** Trained on signed feature differences (`x_i - x_j` and `x_j - x_i`) across all unequal-grade passage pairs for the same query, distinguishing unrelated (`0`), partial (`1`), and complete (`2`) evidence.

Separate Platt calibrators (`LogisticRegression(C=1)`) fit probability mappings for relevance and answerability exclusively on the disjoint calibration partition. Standardization is folded into the exported linear weights so runtime inference reads bounded, schema-validated JSON numerical artifacts (`modulemate/models/evidence-{lexical,semantic,reader}.json`) with zero pickle/joblib execution. Each artifact stores its feature schema, feature version, pretrained encoder/reader revisions, dataset SHA-256 hash, and fit/calibration document IDs.

## Dataset and Splits

`evaluation/evidence_learning.json` contains **22 original fictional documents, 88 passages, and 154 questions** spanning diverse technical and general domains (4 passages and 7 questions per document). Each question yields 4 same-document passage rows, 4 cross-document peer negative rows (drawn strictly from another document in the same split), and 1 whole-document bundle row—**1,386 candidate/bundle examples** in total.

| Partition | Documents | Questions | Candidate / bundle rows |
|---|---:|---:|---:|
| Training | 12 | 84 | 756 |
| Calibration | 5 | 35 | 315 |
| Test | 5 | 35 | 315 |

Pairwise training generates **1,376 signed pair differences**. Compound questions require all listed gold passages; a single partial passage or an explicit statement that a fact is absent does not receive a complete-answerability label.

All examples are original CC0 content. No private uploads, chat logs, or runtime feedback are ever used for training or calibration. Because the dataset is intentionally small and synthetic, test metrics serve as a controlled engineering diagnostic rather than a blinded estimate of open-domain accuracy.

## Runtime Integration

During adaptive context assembly (`modulemate/adaptive.py`), the evidence model evaluates both individual passages and combined multi-passage context bundles (up to 9,000 characters) across decomposed question parts:
- Weak part estimates (`< 0.70`) can trigger at most one bounded deeper retrieval pass within the active course/document scope.
- Expanded context is adopted only under a conservative non-regression rule (`min(Δ) ≥ -0.08` and `max(Δ) ≥ +0.10`), protecting already-covered parts.
- Learned scores are strictly advisory: they never force a refusal, veto an answer, or expand document permissions. Broad main-idea and overview requests bypass the extractive head in favor of structural document coverage.
- Missing optional neural weights gracefully fall back from `evidence-reader.json` → `evidence-semantic.json` → `evidence-lexical.json` with zero runtime downloads.

## Measured Ablations and Known Limits

| Frozen test partition (315 rows) | Answerability AP | Brier score | ECE (10 bins) |
|---|---:|---:|---:|
| Lexical-feature head | 0.9028 | 0.0451 | 0.0430 |
| + Pretrained MiniLM cosine | 0.8962 | 0.0426 | 0.0261 |
| + MiniLM cosine & SQuAD2 reader | 0.9100 | 0.0420 | 0.0318 |

Calibration development measurements moved answerability AP from `0.8598` (Brier `0.0472`) with encoder features to `0.9464` (Brier `0.0289`) when reader signals were added. On the frozen test split, selective acceptance illustrates the coverage-precision tradeoff: at threshold `0.85`, the reader variant accepts 36 examples with 4 errors while the semantic variant accepts 26 with 1 error; at threshold `0.50`, the reader variant still makes 18 mistakes, including confident false positives on missing concentrations and incomplete compound questions.

Ranking experiments also demonstrated mixed tradeoffs rather than universal gains: on the 25-question test candidate ranking diagnostic, adding a `0.25` learned vote improved lexical/dense candidate fusion hit@1 from `20/25` to `22/25` (semantic) and `23/25` (reader) while preserving 100% gold coverage at rank 3; however, on the 46-question end-to-end retrieval fixture, the same vote traded one rank-1 hit (`42/46` → `41/46`) while keeping `46/46` hit@3. These mixed results are why learned scores remain advisory and configurable.

An optional independent NLI claim verifier (`cross-encoder/nli-deberta-v3-small`) was also evaluated. Although it flagged genuinely unsupported expansions, it produced substantial false positives on valid paragraph synthesis (`33/47` recorded fixture answers flagged). It remains opt-in (`MODULEMATE_SUPPORT=off`) and diagnostic only.

## Reproduction

```sh
# Lexical head (no neural downloads required)
uv run --locked python scripts/train_evidence.py
uv run --locked python scripts/evaluate_evidence.py --split test

# Semantic and reader-assisted heads (requires scripts/prepare_models.py)
uv run --locked --extra ml --extra local python scripts/train_evidence.py --reader
uv run --locked --extra ml --extra local python scripts/evaluate_evidence.py --reader --split test

# Same-generator evidence-policy comparison (requires scripts/prepare_chat_model.py)
uv run --locked --extra ml --extra local python scripts/evaluate_conversations.py --suite evidence --policy baseline
uv run --locked --extra ml --extra local python scripts/evaluate_conversations.py --suite evidence --policy full
uv run --locked --extra ml --extra local python scripts/evaluate_conversations.py --suite evidence --policy adaptive
```

## References

- [Selective Question Answering under Domain Shift](https://aclanthology.org/2020.acl-main.503/) — calibrated uncertainty and selective abstention applied here to bounded evidence recovery rather than hard refusal.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — combining pretrained generation with external retrieved context.
- [`cross-encoder/nli-deberta-v3-small`](https://huggingface.co/cross-encoder/nli-deberta-v3-small) — provenance and label ordering for the optional NLI diagnostic.
