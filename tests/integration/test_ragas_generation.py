"""RAGAS evaluation of DocuMind AI's *generation* part only.

Reuses the shared testset from ``tests/integration/ragas_common.py`` (loaded
from cache or generated on the fly). For each synthetic question we run the
real DocuMind AI RAG stack:

    1. retrieve contexts via the real VectorSearch (dense + keyword + RRF)
    2. generate an answer via the real GenerationService + Ollama client

then score the answer with RAGAS: Faithfulness + Answer Relevancy.

See ``tests/integration/ragas_common.py`` for corpus, testset generation,
and in-memory repository details.

Run manually, e.g.::

    pytest tests/integration/test_ragas_generation.py -v -s

Tunables (environment variables)
--------------------------------
* ``RAGAS_TESTSET_LLM_MODEL``   default ``qwen2.5:7b`` (testset generator)
* ``RAGAS_JUDGE_LLM_MODEL``     default ``qwen2.5:7b`` (RAGAS judge)
* ``RAGAS_TESTSET_SIZE``        default ``4``
* ``RAGAS_RETRIEVAL_TOP_K``     default ``5``
* ``RAGAS_MIN_FAITHFULNESS``    default ``0.0`` (no hard floor)
* ``RAGAS_MIN_ANSWER_RELEVANCY`` default ``0.0`` (no hard floor)
* ``RAGAS_LLM_TIMEOUT``         default ``300`` seconds per request
* ``RAGAS_OPENAI_MAX_RETRIES``  default ``2`` (OpenAI client level)
* ``RAGAS_MAX_RETRIES``         default ``3`` (RAGAS/instructor level)
* ``RAGAS_MAX_WORKERS``         default ``1`` (sequential; safe for local 7B)
* ``LLM_BASE_URL``              default ``http://localhost:11434``
* ``EMBEDDING_MODEL``           read from .env (NOT hardcoded)
* ``LLM_MODEL``                 read from .env (NOT hardcoded; generation model)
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

from ragas.metrics.collections import AnswerRelevancy, Faithfulness  # noqa: E402
from ragas.llms.base import llm_factory  # noqa: E402

from llm.generation import GenerationService  # noqa: E402

from tests.integration.ragas_common import (  # noqa: E402
    _embedding_model,
    _judge_llm_model,
    _judge_provider,
    _make_ragas_embeddings,
    _make_ragas_llm,
    _min_answer_relevancy,
    _min_faithfulness,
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


def _build_context_result(vector_search, results: list[dict[str, Any]]) -> dict[str, Any]:
    return vector_search.context_builder.build(results=results)


async def _score_sample(
    *,
    faithfulness: Faithfulness,
    answer_relevancy: AnswerRelevancy,
    vector_search,
    generation_service: GenerationService,
    sample: dict[str, str],
    top_k: int,
) -> dict[str, Any]:
    user_input = sample["user_input"]
    reference = sample.get("reference", "")

    errors: list[str] = []
    gen_result: dict[str, Any] | None = None

    # 1. Real retrieval (dense + keyword + RRF).
    try:
        search_results = vector_search.hybrid_search(
            query=user_input, top_k=top_k
        )
    except Exception as exc:  # noqa: BLE001
        search_results = []
        errors.append(f"retrieval failed: {exc}")

    retrieved_contexts = [r["content"] for r in search_results if r.get("content")]
    context_result = _build_context_result(vector_search, search_results)

    # 2. Real generation (GenerationService -> Ollama client).
    try:
        gen_result = await generation_service.generate(
            question=user_input,
            context_result=context_result,
        )
        answer = gen_result.get("answer", "")
    except Exception as exc:  # noqa: BLE001
        answer = ""
        errors.append(f"generation failed: {exc}")

    record: dict[str, Any] = {
        "user_input": user_input,
        "reference": reference,
        "answer": answer,
        "model": gen_result.get("model") if gen_result else None,
        "num_retrieved_contexts": len(retrieved_contexts),
        "retrieved_contexts": retrieved_contexts,
        "faithfulness": None,
        "answer_relevancy": None,
        "errors": errors,
    }

    if not retrieved_contexts:
        record["errors"].append("retrieval returned no contexts")

    # Faithfulness needs retrieved contexts; skip gracefully if none.
    if retrieved_contexts and answer.strip():
        try:
            f = await faithfulness.ascore(
                user_input=user_input,
                retrieved_contexts=retrieved_contexts,
                response=answer,
            )
            record["faithfulness"] = float(f.value)
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"faithfulness failed: {exc}")
    elif not answer.strip():
        record["errors"].append("generation returned an empty answer")

    # Answer relevancy needs only question + answer.
    if answer.strip():
        try:
            ar = await answer_relevancy.ascore(
                user_input=user_input,
                response=answer,
            )
            record["answer_relevancy"] = float(ar.value)
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"answer_relevancy failed: {exc}")

    return record


async def _run_scoring(
    *,
    vector_search,
    generation_service: GenerationService,
    samples: list[dict[str, str]],
    top_k: int,
) -> list[dict[str, Any]]:
    judge_llm = _make_ragas_llm(_judge_llm_model(), provider=_judge_provider())
    judge_embeddings = _make_ragas_embeddings()
    faithfulness = Faithfulness(llm=judge_llm)
    answer_relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)

    results: list[dict[str, Any]] = []
    for sample in samples:
        results.append(
            await _score_sample(
                faithfulness=faithfulness,
                answer_relevancy=answer_relevancy,
                vector_search=vector_search,
                generation_service=generation_service,
                sample=sample,
                top_k=top_k,
            )
        )
    return results


def test_ragas_generation_faithfulness_and_answer_relevancy() -> None:
    """Load (or generate) a synthetic testset, run retrieval+generation, and
    score with RAGAS Faithfulness / Answer Relevancy.

    Assertions check that a testset was generated, retrieval returned contexts,
    generation produced answers, scores are well-formed in [0, 1], and optional
    minimum thresholds are met.
    """
    top_k = _top_k()

    corpus_docs = _load_corpus()
    assert corpus_docs, "corpus is empty"
    vector_search = build_vector_search(corpus_docs, top_k=top_k)

    generation_service = GenerationService()

    samples = load_or_generate_testset()
    assert samples, "testset is empty"

    embedding_model = _make_ragas_embeddings()

    start = time.perf_counter()

    per_sample = asyncio.run(
        _run_scoring(
            vector_search=vector_search,
            generation_service=generation_service,
            samples=samples,
            top_k=top_k,
        )
    )

    try:
        asyncio.run(generation_service.close())
    except Exception:  # noqa: BLE001 - best-effort cleanup
        pass

    print(
        f"Generation scoring took {time.perf_counter() - start:.2f}s",
        flush=True,
    )

    faiths = [r["faithfulness"] for r in per_sample if r["faithfulness"] is not None]
    relev = [r["answer_relevancy"] for r in per_sample if r["answer_relevancy"] is not None]

    summary = {
        "num_generated_samples": len(samples),
        "num_scored_faithfulness": len(faiths),
        "num_scored_answer_relevancy": len(relev),
        "mean_faithfulness": _mean(faiths),
        "mean_answer_relevancy": _mean(relev),
        "testset_llm_model": _testset_llm_model(),
        "judge_llm_model": _judge_llm_model(),
        "target_llm_model": _target_llm_model(),
        "embedding_model": _embedding_model(),
        "retrieval_top_k": top_k,
        "retrieval_method": "hybrid (dense + keyword, RRF)",
    }

    report = {"summary": summary, "per_sample": per_sample}
    print("\n--- RAGAS generation evaluation (faithfulness / answer relevancy) ---")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # --- assertions -------------------------------------------------------- #
    assert any(r["num_retrieved_contexts"] > 0 for r in per_sample), (
        "no sample retrieved any context from the retrieval stack"
    )
    assert any(r["answer"] for r in per_sample), (
        "no sample produced a generated answer"
    )
    assert faiths, "no faithfulness scores were produced"
    assert relev, "no answer-relevancy scores were produced"

    for value in faiths + relev:
        assert math.isfinite(value)
        assert 0.0 <= value <= 1.0 + 1e-9, f"score out of range: {value}"

    mean_faithfulness = summary["mean_faithfulness"]
    mean_relevancy = summary["mean_answer_relevancy"]
    assert mean_faithfulness is not None and mean_faithfulness >= _min_faithfulness(), (
        f"mean faithfulness {mean_faithfulness} < required {_min_faithfulness()}"
    )
    assert mean_relevancy is not None and mean_relevancy >= _min_answer_relevancy(), (
        f"mean answer_relevancy {mean_relevancy} < required {_min_answer_relevancy()}"
    )
