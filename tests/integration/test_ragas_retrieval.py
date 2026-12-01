"""RAGAS evaluation of DocuMind AI's *retrieval* part only.

Reuses the shared testset from ``tests/integration/ragas_common.py`` (loaded
from cache or generated on the fly). Only retrieval is evaluated -- no
answer generation. Metrics: Context Precision + Context Recall.

See ``tests/integration/ragas_common.py`` for corpus, testset generation,
and in-memory repository details.

Run manually, e.g.::

    pytest tests/integration/test_ragas_retrieval.py -v -s

Tunables (environment variables)
--------------------------------
* ``RAGAS_TESTSET_LLM_MODEL``   default ``qwen2.5:7b`` (testset generator)
* ``RAGAS_JUDGE_LLM_MODEL``     default ``qwen2.5:7b`` (RAGAS judge)
* ``RAGAS_TESTSET_SIZE``        default ``4``
* ``RAGAS_RETRIEVAL_TOP_K``     default ``5``
* ``RAGAS_MIN_CONTEXT_PRECISION`` default ``0.0`` (no hard floor)
* ``RAGAS_MIN_CONTEXT_RECALL``    default ``0.0`` (no hard floor)
* ``RAGAS_LLM_TIMEOUT``         default ``300`` seconds per request
* ``RAGAS_OPENAI_MAX_RETRIES``  default ``2`` (OpenAI client level)
* ``RAGAS_MAX_RETRIES``         default ``3`` (RAGAS/instructor level)
* ``RAGAS_MAX_WORKERS``         default ``1`` (sequential; safe for local 7B)
* ``LLM_BASE_URL``              default ``http://localhost:11434``
* ``EMBEDDING_MODEL``           read from .env (NOT hardcoded)
* ``LLM_MODEL``                 read from .env (NOT hardcoded; reported only)
* ``RAGAS_TESTSET_OUTPUT``      default ``tests/integration/testsets/ragas_testset.json``
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import asyncio

import pytest

# RAGAS is required for this test; skip cleanly if it is not installed.
ragas = pytest.importorskip("ragas")

from ragas.metrics.collections import ContextPrecision, ContextRecall  # noqa: E402
from ragas.llms.base import llm_factory  # noqa: E402

from tests.integration.ragas_common import (  # noqa: E402
    _embedding_model,
    _judge_llm_model,
    _judge_provider,
    _make_ragas_embeddings,
    _make_ragas_llm,
    _min_context_precision,
    _min_context_recall,
    _ragas_run_config,
    _target_llm_model,
    _testset_llm_model,
    _top_k,
    build_vector_search,
    load_or_generate_testset,
    _mean,
)
from tests.integration.ragas_common import _load_corpus  # noqa: E402


def _retrieved_contexts(vector_search, query: str, top_k: int) -> list[str]:
    results = vector_search.hybrid_search(query=query, top_k=top_k)
    return [r["content"] for r in results if r.get("content")]


async def _score_sample(
    *,
    context_precision: ContextPrecision,
    context_recall: ContextRecall,
    vector_search,
    sample: dict[str, str],
    top_k: int,
) -> dict[str, Any]:
    user_input = sample["user_input"]
    reference = sample.get("reference", "")

    errors: list[str] = []
    try:
        retrieved_contexts = _retrieved_contexts(vector_search, user_input, top_k)
    except Exception as exc:  # noqa: BLE001
        retrieved_contexts = []
        errors.append(f"retrieval failed: {exc}")

    record: dict[str, Any] = {
        "user_input": user_input,
        "reference": reference,
        "num_retrieved_contexts": len(retrieved_contexts),
        "retrieved_contexts": retrieved_contexts,
        "context_precision": None,
        "context_recall": None,
        "errors": errors,
    }

    if not retrieved_contexts:
        record["errors"].append("retrieval returned no contexts")
        return record

    reference_for_scoring = reference or user_input

    try:
        precision = await context_precision.ascore(
            user_input=user_input,
            reference=reference_for_scoring,
            retrieved_contexts=retrieved_contexts,
        )
        record["context_precision"] = float(precision.value)
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"context_precision failed: {exc}")

    try:
        recall = await context_recall.ascore(
            user_input=user_input,
            reference=reference_for_scoring,
            retrieved_contexts=retrieved_contexts,
        )
        record["context_recall"] = float(recall.value)
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"context_recall failed: {exc}")

    return record


async def _run_scoring(
    *,
    vector_search,
    samples: list[dict[str, str]],
    top_k: int,
) -> list[dict[str, Any]]:
    judge_llm = _make_ragas_llm(_judge_llm_model(), provider=_judge_provider())
    context_precision = ContextPrecision(llm=judge_llm)
    context_recall = ContextRecall(llm=judge_llm)

    results: list[dict[str, Any]] = []
    for sample in samples:
        results.append(
            await _score_sample(
                context_precision=context_precision,
                context_recall=context_recall,
                vector_search=vector_search,
                sample=sample,
                top_k=top_k,
            )
        )
    return results


def test_ragas_retrieval_context_precision_and_recall() -> None:
    """Load (or generate) a synthetic testset and score retrieval with RAGAS.

    Only retrieval is evaluated; assertions check that a testset was generated,
    retrieval returned contexts, scores are well-formed in [0, 1], and optional
    minimum thresholds are met.
    """
    top_k = _top_k()

    # --- corpus + real retrieval stack ------------------------------------- #
    corpus_docs = _load_corpus()
    assert corpus_docs, "corpus is empty"
    vector_search = build_vector_search(corpus_docs, top_k=top_k)

    # --- testset (shared cache or on-the-fly generation) ------------------- #
    samples = load_or_generate_testset()
    assert samples, "testset is empty"

    embedding_model = _make_ragas_embeddings()

    start = time.perf_counter()

    per_sample = asyncio.run(
        _run_scoring(
            vector_search=vector_search,
            samples=samples,
            top_k=top_k,
        )
    )

    print(
        f"Retrieval scoring took {time.perf_counter() - start:.2f}s",
        flush=True,
    )

    precisions = [r["context_precision"] for r in per_sample if r["context_precision"] is not None]
    recalls = [r["context_recall"] for r in per_sample if r["context_recall"] is not None]

    summary = {
        "num_generated_samples": len(samples),
        "num_scored_context_precision": len(precisions),
        "num_scored_context_recall": len(recalls),
        "mean_context_precision": _mean(precisions),
        "mean_context_recall": _mean(recalls),
        "testset_llm_model": _testset_llm_model(),
        "judge_llm_model": _judge_llm_model(),
        "target_llm_model": _target_llm_model(),
        "embedding_model": _embedding_model(),
        "retrieval_top_k": top_k,
        "retrieval_method": "hybrid (dense + keyword, RRF)",
    }

    report = {"summary": summary, "per_sample": per_sample}
    print("\n--- RAGAS retrieval evaluation (context precision / recall) ---")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # --- assertions -------------------------------------------------------- #
    assert any(r["num_retrieved_contexts"] > 0 for r in per_sample), (
        "no sample retrieved any context from the retrieval stack"
    )
    assert precisions, "no context-precision scores were produced"
    assert recalls, "no context-recall scores were produced"

    for value in precisions + recalls:
        assert math.isfinite(value)
        assert 0.0 <= value <= 1.0 + 1e-9, f"score out of range: {value}"

    mean_precision = summary["mean_context_precision"]
    mean_recall = summary["mean_context_recall"]
    assert mean_precision is not None and mean_precision >= _min_context_precision(), (
        f"mean context_precision {mean_precision} < required {_min_context_precision()}"
    )
    assert mean_recall is not None and mean_recall >= _min_context_recall(), (
        f"mean context_recall {mean_recall} < required {_min_context_recall()}"
    )
