# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is a four-part data, machine learning, and language-model pipeline built to turn messy synthetic subscriber and recharge exports (in INR) into:

1. A cleaned, audited SQLite database (`data/tataplay.db`) with analytical SQL queries (Part A).
2. A leak-free, cost-calibrated churn prediction model (`outputs/churn_model.joblib`) and test predictions (`outputs/test_scores.csv`) (Part B).
3. Subscriber segments (`outputs/segments.csv`), a regularized next-cycle spend model, and a ranked Revenue-at-Risk list (`outputs/retention_priority.csv`) (Part C).
4. A resilient LLM client, ticket classifier (`outputs/ticket_classification.csv`), Pydantic-validated ticket extractor (`outputs/ticket_extractions.jsonl`), cosine-similarity ChromaDB policy assistant (`outputs/rag_eval.csv`), and validated retention briefs (`outputs/retention_briefs.jsonl`) (Part D).

All data is synthetic and fictional; monetary values are in Indian Rupees (INR).

---

## Reproduce

Place the two unmodified supplied files (`generate_data.py` and `mock_llm.py`) in the repository root, then run these commands in order using Python 3.11 or 3.12:

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install allowed libraries and lock requirements.txt
pip install pandas numpy scikit-learn joblib "pydantic>=2,<3" langchain-core chromadb sentence-transformers requests
pip freeze > requirements.txt

# 3. Generate synthetic datasets and policy files
python generate_data.py

# 4. Run Parts A through D in order
python src/part_a_data_foundation.py
python src/part_b_churn_model.py
python src/part_c_segments_revenue.py
python src/part_d_support_copilot.py
```

---

## Part A: Data Foundation — Audit, Clean, Store, Query

*(Run `python src/part_a_data_foundation.py` and paste the printed audit tables, cleaning rule counts, and Q1–Q4 query outputs here.)*

- **Data generation check**: Confirm `generate_data.py` ends with `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.
- **Audit summary**: Record shape, data types, and missing count/percentage for every column of raw `subscribers.csv` and `recharges.csv`.
- **Cleaning rules (no missing values imputed)**:
  - `subscribers.csv`: Drop 15 exact duplicates (2,400 rows remain); map city variants to 7 canonical cities; standardise `auto_renew` to `Yes`/`No`; set ages outside `[10, 100]` to `NaN`.
  - `recharges.csv`: Drop 60 exact duplicates and 10 unknown-subscriber rows (12,985 rows remain); lower-case `status`; rebuild 364 non-numeric text amounts from subscriber `monthly_recharge_inr`; parse dates to ISO format.
- **SQL queries (`sql/queries.sql`)**:
  - **Q1 (Revenue by plan)**: Verify top plan row against pandas.
  - **Q2 (Never recharged)**: Uses `LEFT JOIN ... WHERE r.recharge_id IS NULL`. An `INNER JOIN` would hide these 76 subscribers because they have no matching successful recharge rows.
  - **Q3 (City ranking)**: Compares `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()` partitioned by city.
  - **Q4 (Running total for TP00010)**: 5 successful recharges ending at INR 2,490.

---

## Part B: Churn Prediction You Can Trust

### Problem Framing

| Question | Answer |
| --- | --- |
| Decision driven | Which active subscribers should receive a proactive retention outreach before April 2026 |
| Actor and action | Retention desk contacts flagged subscribers with targeted retention offers |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = retained) |
| Target type | Binary category (514 of 2,400 churned, 21.42%) |
| Error costs | Missed churner (FN) = INR 1,200; needless offer (FP) = INR 300 |

### Leakage Prevention & Evaluation Protocol

- **Leakage columns removed**: `closure_request_logged` and `next_cycle_recharge_inr` (unavailable at prediction time on 2026-03-31).
- **Split order**: Test set (20%, 480 rows) held out first with stratification (`random_state=42`); remaining 1,920 rows split into Train (1,440) and Validation (480).
- **No test leakage**: No test row was used for imputing, scaling, one-hot encoding, hyperparameter tuning, or threshold selection. The test set was evaluated exactly once.

*(Paste the printed leakage comparison, 31-column preprocessor check, baseline & depth-sweep metrics, 5-fold CV mean/std F1, validation cost curve threshold, final test set cost/recall/F1, and top 5 RF features + 3 LR coefficient business interpretations from `python src/part_b_churn_model.py`.)*

---

## Part C: Segments, Spend Model and Revenue at Risk

*(Paste the printed K=2..8 inertia/silhouette table, chosen K justification, segment profile table with `Premium` and `At-Risk` labels, manual vs `predict()` check for `(tenure=4, hours=15, INR 520)`, viewing collinearity pairs > 0.9, Linear/Ridge/Lasso R² and alpha values, Lasso zeroed features explanation, 5-subsample `ddof=0` stability comparison, and top 15 Revenue-at-Risk table from `python src/part_c_segments_revenue.py`.)*

- **Note on Priority List**: The top 15 list in `outputs/retention_priority.csv` is ranked over the 480 held-out test subscribers whose April 2026 churn outcomes are already known in this offline evaluation.

---

## Part D: Support Copilot — Prompts, Validation, Retrieval, Retention Briefs

*(Paste the printed outputs from `python src/part_d_support_copilot.py` for Tasks 1–5 below.)*

- **Task 1 (`call_llm`)**: Demonstrates 401 (missing header), 404 (wrong URL), `finish_reason="length"` (`max_tokens=3`), stateless memory check ("What is my name?"), and 3 rate-limited 429 retries across 30 calls (33 total calls). Supports `LLM_MODE=live` via environment variables with zero hardcoded secrets.
- **Task 2 (Ticket Classifier)**: Compares weak, strong zero-shot, and 13-example few-shot prompts on 146 readable tickets.
  - *Fix for multi-intent tickets*: Support multi-label classification or a primary-intent priority hierarchy (e.g., `cancellation > billing > plan_change > signal`) so tickets mentioning two intents are routed deterministically.
  - *When chain-of-thought (CoT) is worth the cost*: CoT adds token latency and cost, so it is justified only on ambiguous, multi-intent, or high-stakes escalations where single-token classification fails, not on routine high-volume triage.
- **Task 3 (Validated Extraction)**: Demonstrates Pydantic v2 coercion (`"3"` -> `3`) and failure diagnostics (`urgency=9`, `category="refund"`), then processes all 150 tickets with up to 2 validation retries and `manual_review` fallback without crashing.
- **Task 4 (Policy Assistant RAG)**: Compares chunk size 400/60 vs 200/30 in an in-memory cosine ChromaDB store, applies similarity threshold ~0.32 to return the exact fallback sentence without calling the LLM on unanswerable queries, and compares against ungrounded and keyword baselines.
- **Task 5 (Retention Briefs)**: Combines SQL features (Part A), rebuilt features and saved model verification (Part B), top 15 priority subscribers (Part C), and top 3 policy chunks (Part D) to generate and validate 15 `RetentionBrief` JSON records following the deterministic offer rules.

---

## Limitations and Next Steps

1. **Synthetic Data**: All subscriber, recharge, ticket, and policy records are synthetically generated and do not reflect real Tata Play customer behavior, pricing, or operational edge cases.
2. **Single Observation Window**: The churn model is trained and evaluated on one 6-month history window (October 2025 – March 2026) and a single churn month (April 2026), without seasonal or multi-month out-of-time validation.
3. **Deterministic Mock LLM**: All Part D language-model calls use an offline deterministic mock rather than a live LLM, so real-world prompt sensitivity, latency variance, and hallucination modes are not tested.
4. **Known Outcomes in Priority List**: The Revenue-at-Risk top 15 list is computed on the held-out test set whose churn labels are already known; in production, it must run on active, unlabeled subscribers.
5. **Thin Retrieval Similarity Margin**: The cosine-similarity gap between the lowest answerable question (~0.334) and highest unanswerable question (~0.304) is only ~0.03, making the rejection threshold sensitive to phrasing shifts; next steps include hybrid BM25 + dense retrieval and a cross-encoder reranker.
