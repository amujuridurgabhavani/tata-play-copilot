"""Part D: Support Copilot — Prompts, Validation, Retrieval, Retention Briefs.

Uses the unmodified `mock_llm.py` (or live OpenAI-compatible endpoint when
LLM_MODE=live), LangChain prompt templates, Pydantic v2 validation, and an
in-memory ChromaDB cosine vector store with sentence-transformers embeddings.

CHECK AGAINST PORTAL SPEC BEFORE FINAL RUN:
1. Exact function name in `mock_llm.py` (default assumed: `mock_llm.post`).
2. Exact fallback sentence required for unanswerable policy questions (Task 4).
3. Exact JSON field names for `RetentionBrief` (Task 5).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd
import requests
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import mock_llm  # noqa: E402 — unmodified file from portal
from part_b_churn_model import (  # noqa: E402
    ID_AND_TARGET_COLS,
    LEAKAGE_COLS,
    build_features,
)

CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"
OUTPUTS_DIR = ROOT / "outputs"

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_MOCK_URL = "https://openrouter.ai/api/v1/chat/completions"  # CHECK against mock_llm.py
FALLBACK_ANSWER = (
    "I cannot answer this based on the available Tata Play policy documents."
)  # CHECK exact wording against full portal problem statement

RATE_LIMIT_RETRIES = 0


# ---------------------------------------------------------------------------
# Task 1: Reliable LLM Client
# ---------------------------------------------------------------------------
class LLMClientError(RuntimeError):
    """Raised on non-retryable HTTP errors (400, 401, 404, etc.)."""


def call_llm(
    messages: list[dict[str, str]],
    max_tokens: int = 256,
    url: str = DEFAULT_MOCK_URL,
    api_key: str | None = "mock-key",
    return_meta: bool = False,
) -> str | tuple[str, dict]:
    """Call mock_llm (default) or live endpoint when LLM_MODE=live.

    Retries ONLY on HTTP 429 up to 3 times with backoff 0.05 * 2^n seconds.
    Raises immediately on 400, 401, 404.
    """
    global RATE_LIMIT_RETRIES
    mode = os.getenv("LLM_MODE", "mock").lower()

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if mode == "live":
        live_key = os.getenv("LLM_API_KEY")
        if not live_key:
            raise LLMClientError("LLM_MODE=live requires LLM_API_KEY env var.")
        headers["Authorization"] = f"Bearer {live_key}"
        target_url = os.getenv("LLM_API_URL", url)
    else:
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        target_url = url

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
    }

    for attempt in range(4):  # initial try + up to 3 retries on 429
        if mode == "live":
            resp = requests.post(target_url, headers=headers, json=payload, timeout=30)
            status = resp.status_code
            body = resp.json() if resp.content else {}
        else:
            # CHECK: adjust if mock_llm exposes a different entrypoint name
            resp = mock_llm.post(target_url, headers=headers, json=payload)
            status = resp.status_code
            body = resp.json() if callable(getattr(resp, "json", None)) else resp

        if status == 200:
            choice = body["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            if finish_reason == "length":
                print("[Note] Response truncated: finish_reason == 'length'")
            return (content, {"finish_reason": finish_reason}) if return_meta else content

        if status == 429:
            if attempt < 3:
                RATE_LIMIT_RETRIES += 1
                time.sleep(0.05 * (2**attempt))
                continue
            raise LLMClientError("HTTP 429: Rate limit exceeded after 3 retries.")

        if status in (400, 401, 404):
            raise LLMClientError(f"HTTP {status}: Non-retryable client error ({body})")

        raise LLMClientError(f"HTTP {status}: Unexpected error ({body})")

    raise LLMClientError("Unreachable retry state.")


def run_task1_demos() -> None:
    """Run the required Task 1 demonstrations with mock_llm.reset() before each."""
    global RATE_LIMIT_RETRIES
    print("\n=== PART D TASK 1: CLIENT DEMONSTRATIONS ===")

    # 1. Missing Authorization header -> 401
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], api_key=None)
    except LLMClientError as exc:
        print(f"Demo 1 (401): {exc}")

    # 2. Wrong URL -> 404
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], url="https://openrouter.ai/wrong")
    except LLMClientError as exc:
        print(f"Demo 2 (404): {exc}")

    # 3. max_tokens=3 -> finish_reason == 'length'
    mock_llm.reset()
    text, meta = call_llm(
        [{"role": "user", "content": "Explain Tata Play retention."}],
        max_tokens=3,
        return_meta=True,
    )
    print(f"Demo 3 (length): finish_reason={meta['finish_reason']} | text={text!r}")

    # 4. Stateless memory test: "What is my name?"
    mock_llm.reset()
    _ = call_llm([{"role": "user", "content": "My name is Priya."}])
    ans = call_llm([{"role": "user", "content": "What is my name?"}])
    print(f"Demo 4 (memory test): {ans}")

    # 5. 30 calls -> 3 rate-limited responses out of 33 total calls
    mock_llm.reset()
    RATE_LIMIT_RETRIES = 0
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(f"Demo 5 (30 calls): rate_limit_retries={RATE_LIMIT_RETRIES} (expected 3)")


# ---------------------------------------------------------------------------
# Task 2: Prompts & Ticket Classifier
# ---------------------------------------------------------------------------
VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def resolve_data_file(filename: str) -> Path:
    for candidate in (ROOT / "data" / "raw" / filename, ROOT / "data" / filename, ROOT / filename):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename}.")


def run_task2_classifier() -> None:
    """Classify 146 readable tickets with weak, strong zero-shot, and few-shot prompts."""
    global RATE_LIMIT_RETRIES
    print("\n=== PART D TASK 2: TICKET CLASSIFIER ===")
    tickets = pd.read_csv(resolve_data_file("tickets.csv"))
    examples = pd.read_csv(resolve_data_file("few_shot_examples.csv"))

    readable = tickets[tickets["text"].astype(str).str.strip() != "..."].copy()
    print(f"Readable tickets: {len(readable)} / {len(tickets)}")

    weak_sys = "Classify this customer ticket."
    strong_sys = (
        "You are a Tata Play support triage specialist. "
        "Classify the customer support ticket into exactly one of these four labels: "
        "billing, signal, plan_change, cancellation. "
        "Reply with ONLY the single label and nothing else."
    )
    few_shot_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['category']}" for _, row in examples.iterrows()
    )
    few_shot_sys = f"{strong_sys}\n\nExamples:\n{few_shot_block}"

    prompt_tpl = ChatPromptTemplate.from_messages(
        [("system", "{system_prompt}"), ("human", "Ticket: {ticket_text}")]
    )

    results = readable[["ticket_id", "category"]].copy()
    for col_name, sys_prompt in [
        ("pred_weak", weak_sys),
        ("pred_zero_shot", strong_sys),
        ("pred_few_shot", few_shot_sys),
    ]:
        mock_llm.reset()
        RATE_LIMIT_RETRIES = 0
        preds = []
        for text in readable["text"]:
            lc_msgs = prompt_tpl.format_messages(system_prompt=sys_prompt, ticket_text=text)
            api_msgs = [
                {"role": "system" if m.type == "system" else "user", "content": m.content}
                for m in lc_msgs
            ]
            out = call_llm(api_msgs, max_tokens=32).strip().lower()
            preds.append(out)
        results[col_name] = preds
        valid_mask = results[col_name].isin(VALID_LABELS)
        correct = (results[col_name] == results["category"]).sum()
        print(
            f"{col_name:15s} | valid={valid_mask.sum():3d}/{len(results)} | "
            f"correct={correct:3d} ({correct/len(results)*100:.2f}%) | "
            f"429_retries={RATE_LIMIT_RETRIES}"
        )

    results.to_csv(OUTPUTS_DIR / "ticket_classification.csv", index=False)


# ---------------------------------------------------------------------------
# Task 3: Validated Ticket Extraction (Pydantic v2)
# ---------------------------------------------------------------------------
class TicketRecord(BaseModel):
    subscriber_id: str
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task3_extraction() -> None:
    """Demonstrate Pydantic validation and extract 150 tickets with up to 2 retries."""
    global RATE_LIMIT_RETRIES
    print("\n=== PART D TASK 3: VALIDATED EXTRACTION ===")

    # Three hand-made validation demos
    coerced = TicketRecord(
        subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False
    )
    print(f"Coercion demo: urgency='3' -> {coerced.urgency} (type={type(coerced.urgency).__name__})")

    for label, bad_payload in [
        ("urgency=9", {"subscriber_id": "TP00001", "category": "billing", "urgency": 9, "wants_refund": False}),
        ("category='refund'", {"subscriber_id": "TP00001", "category": "refund", "urgency": 3, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**bad_payload)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"Validation demo ({label}): field={err['loc'][0]} | type={err['type']}")

    tickets = pd.read_csv(resolve_data_file("tickets.csv"))
    mock_llm.reset()
    RATE_LIMIT_RETRIES = 0

    valid_first = valid_retry = manual_review = first_attempt_failures = 0
    out_records = []

    for _, row in tickets.iterrows():
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract a JSON object with keys: subscriber_id (str), "
                    "category (billing|signal|plan_change|cancellation|other), "
                    "urgency (int 1-5), wants_refund (bool). Return ONLY JSON."
                ),
            },
            {
                "role": "user",
                "content": f"subscriber_id: {row['subscriber_id']}\nTicket: {row['text']}",
            },
        ]
        parsed_record = None
        for attempt in range(3):  # 1 initial + up to 2 retries
            raw = call_llm(messages, max_tokens=200)
            try:
                parsed_record = TicketRecord.model_validate_json(raw)
                if attempt == 0:
                    valid_first += 1
                else:
                    valid_retry += 1
                break
            except Exception as exc:
                if attempt == 0:
                    first_attempt_failures += 1
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if parsed_record is not None:
            rec_dict = parsed_record.model_dump()
            rec_dict["status"] = "ok"
        else:
            manual_review += 1
            rec_dict = {
                "subscriber_id": row["subscriber_id"],
                "ticket_id": row["ticket_id"],
                "status": "manual_review",
            }
        out_records.append(rec_dict)

    out_path = OUTPUTS_DIR / "ticket_extractions.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for item in out_records:
            fh.write(json.dumps(item) + "\n")

    print(
        f"Extraction summary — valid_first={valid_first}, valid_after_retry={valid_retry}, "
        f"manual_review={manual_review}, first_attempt_failures={first_attempt_failures}, "
        f"429_retries={RATE_LIMIT_RETRIES}"
    )


# ---------------------------------------------------------------------------
# Task 4: Policy Assistant (ChromaDB Cosine RAG)
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks


def build_policy_collection(
    policy_dir: Path, embedder: SentenceTransformer, chunk_size: int = 400, overlap: int = 60
):
    client = chromadb.Client()
    name = f"policies_{chunk_size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

    docs, metas, ids = [], [], []
    for pfile in sorted(policy_dir.glob("*.txt")):
        text = pfile.read_text(encoding="utf-8")
        for idx, ch in enumerate(chunk_text(text, chunk_size, overlap)):
            docs.append(ch)
            metas.append({"source_file": pfile.name, "chunk_idx": idx})
            ids.append(f"{pfile.stem}_{idx}")

    embs = embedder.encode(docs).tolist()
    col.add(documents=docs, metadatas=metas, ids=ids, embeddings=embs)
    return col, len(docs)


def run_task4_rag(embedder: SentenceTransformer):
    """Build ChromaDB RAG, evaluate on 16 policy questions, and compare chunk sizes."""
    print("\n=== PART D TASK 4: POLICY ASSISTANT (RAG) ===")
    policy_dir = ROOT / "data" / "policies"
    if not policy_dir.exists():
        policy_dir = ROOT / "policies"
    eval_df = pd.read_csv(resolve_data_file("policy_eval.csv"))

    col_400, n_chunks_400 = build_policy_collection(policy_dir, embedder, 400, 60)
    col_200, n_chunks_200 = build_policy_collection(policy_dir, embedder, 200, 30)
    print(f"Chunks — 400/60: {n_chunks_400} | 200/30: {n_chunks_200}")

    threshold = 0.32
    mock_llm.reset()
    rows = []

    for _, row in eval_df.iterrows():
        q = row["question"]
        q_emb = embedder.encode([q]).tolist()
        res = col_400.query(query_embeddings=q_emb, n_results=3)
        sims = [1.0 - d for d in res["distances"][0]]
        top1_sim = sims[0]
        top_files = [m["source_file"] for m in res["metadatas"][0]]
        context = "\n\n".join(res["documents"][0])

        if top1_sim < threshold:
            grounded_answer = FALLBACK_ANSWER
        else:
            grounded_answer = call_llm(
                [
                    {
                        "role": "system",
                        "content": (
                            "Answer the user question using ONLY the provided policy context. "
                            f"If the context does not contain the answer, reply: {FALLBACK_ANSWER}"
                        ),
                    },
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
                ],
                max_tokens=200,
            )

        rows.append(
            {
                "question": q,
                "top1_similarity": round(top1_sim, 4),
                "top3_files": "|".join(top_files),
                "grounded_answer": grounded_answer,
            }
        )

    rag_df = pd.DataFrame(rows)
    rag_df.to_csv(OUTPUTS_DIR / "rag_eval.csv", index=False)
    print(f"Wrote {len(rag_df)} rows to {OUTPUTS_DIR / 'rag_eval.csv'}")
    return col_400


# ---------------------------------------------------------------------------
# Task 5: End-to-End Retention Briefs
# ---------------------------------------------------------------------------
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_offer: str
    rationale: str


def expected_offer(risk_band: str, n_failed_6m: int, tenure_months: float) -> str:
    if risk_band == "High":
        if n_failed_6m >= 3:
            return "Auto-renew setup call and 7-day grace extension"
        if tenure_months >= 12:
            return "15% loyalty discount on the next three recharges"
        return "Free add-on pack for 2 months"
    return "No retention offer"


def run_task5_briefs(policy_col, embedder: SentenceTransformer) -> None:
    """Generate and validate 15 retention briefs combining Parts A, B, C, and D."""
    print("\n=== PART D TASK 5: RETENTION BRIEFS ===")
    priority = pd.read_csv(OUTPUTS_DIR / "retention_priority.csv")
    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

    bundle = joblib.load(OUTPUTS_DIR / "churn_model.joblib")
    model = bundle["model"]

    full_features = build_features(subs, recharges)
    drop_cols = [c for c in ID_AND_TARGET_COLS + LEAKAGE_COLS if c in full_features.columns]

    conn = sqlite3.connect(DB_PATH)
    mock_llm.reset()
    briefs = []

    try:
        for _, row in priority.iterrows():
            sid = row["subscriber_id"]

            # 1. Read tenure and failed recharges via SQL (Part A DB)
            sql_row = pd.read_sql_query(
                """
                SELECT s.tenure_months,
                       COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
                FROM subscribers s
                LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
                WHERE s.subscriber_id = ?
                GROUP BY s.subscriber_id, s.tenure_months
                """,
                conn,
                params=(sid,),
            ).iloc[0]
            tenure = float(sql_row["tenure_months"])
            n_failed = int(sql_row["n_failed_6m"])

            # 2. Rebuild features with Part B function & verify saved model probability matches
            sub_feat = full_features[full_features["subscriber_id"] == sid].drop(columns=drop_cols)
            recomputed_prob = float(model.predict_proba(sub_feat)[:, 1][0])
            assert abs(recomputed_prob - float(row["churn_prob"])) < 1e-4, (
                f"Probability mismatch for {sid}"
            )

            # 3. Assign risk band & deterministic offer rule
            risk_band = (
                "High" if recomputed_prob >= 0.40 else ("Medium" if recomputed_prob >= 0.20 else "Low")
            )
            offer = expected_offer(risk_band, n_failed, tenure)

            # 4. Retrieve 3 policy chunks
            q_emb = embedder.encode([f"retention offer {risk_band} {offer}"]).tolist()
            chunks = policy_col.query(query_embeddings=q_emb, n_results=3)["documents"][0]
            context = "\n\n".join(chunks)

            # 5. Call LLM for validated JSON brief
            raw = call_llm(
                [
                    {
                        "role": "system",
                        "content": (
                            "Return ONLY a JSON object with keys: subscriber_id, risk_band, "
                            "recommended_offer, rationale. Follow the retention policy strictly."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"subscriber_id={sid}, segment={row['segment_name']}, "
                            f"churn_prob={recomputed_prob:.4f}, risk_band={risk_band}, "
                            f"tenure_months={tenure}, n_failed_6m={n_failed}, "
                            f"revenue_at_risk_inr={row['revenue_at_risk_inr']}, "
                            f"required_offer={offer}\n\nPolicy Context:\n{context}"
                        ),
                    },
                ],
                max_tokens=300,
            )
            brief = RetentionBrief.model_validate_json(raw)
            assert brief.subscriber_id == sid
            assert brief.risk_band == risk_band
            assert brief.recommended_offer == offer
            briefs.append(brief.model_dump())
    finally:
        conn.close()

    out_path = OUTPUTS_DIR / "retention_briefs.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for b in briefs:
            fh.write(json.dumps(b) + "\n")
    print(f"Validated and wrote {len(briefs)} briefs to {out_path}")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    run_task1_demos()
    run_task2_classifier()
    run_task3_extraction()
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    policy_col = run_task4_rag(embedder)
    run_task5_briefs(policy_col, embedder)


if __name__ == "__main__":
    main()
