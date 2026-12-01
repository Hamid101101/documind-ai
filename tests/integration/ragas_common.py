"""Shared helpers for DocuMind AI RAGAS integration tests.

Provides:

* corpus loading (built-in or ``RAGAS_CORPUS_DIR``)
* testset loading from a JSON file, or on-the-fly generation via RAGAS
* an in-memory ``ChunkRepository`` test double
* construction of the real ``VectorSearch`` retrieval stack over the corpus
* RAGAS LLM / embedding factories backed by local Ollama

Both ``test_ragas_retrieval.py`` and ``test_ragas_generation.py`` import from
this module so they operate on the **same** synthetic testset (questions +
references) when a cached file exists.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from dotenv import load_dotenv  # noqa: E402

load_dotenv()

ragas = pytest.importorskip("ragas")

from langchain_core.documents import Document  # noqa: E402
from ragas.embeddings import HuggingFaceEmbeddings  # noqa: E402
from ragas import RunConfig  # noqa: E402
from ragas.llms.base import llm_factory  # noqa: E402
from ragas.testset import TestsetGenerator as RagasTestsetGenerator  # noqa: E402
from ragas.async_utils import apply_nest_asyncio  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from ingestion.chunking.base import DocumentChunk  # noqa: E402
from ingestion.chunking.text_chunker import TextChunker  # noqa: E402
from ingestion.embeddings.config import EmbeddingConfig  # noqa: E402
from ingestion.embeddings.embedding_generator import EmbeddingGenerator  # noqa: E402
from ingestion.loaders.base import DocumentPage, LoadedDocument  # noqa: E402
from retrieval.config import RetrievalConfig  # noqa: E402
from retrieval.filters import RetrievalFilters  # noqa: E402
from retrieval.vector_search import VectorSearch  # noqa: E402


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_TESTSET_LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_JUDGE_LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
# Env var names stay OPENROUTER_API_KEY / OPENROUTER_BASE_URL, but the
# defaults point at NVIDIA's API (you set your NVIDIA key + base URL there).
DEFAULT_OPENROUTER_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_OUTPUT_PATH = Path("tests/integration/testsets/ragas_testset.json")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _testset_llm_model() -> str:
    return os.getenv("RAGAS_TESTSET_LLM_MODEL", DEFAULT_TESTSET_LLM_MODEL).strip()


def _judge_llm_model() -> str:
    return os.getenv("RAGAS_JUDGE_LLM_MODEL", DEFAULT_JUDGE_LLM_MODEL).strip()


def _embedding_model() -> str:
    value = os.getenv("EMBEDDING_MODEL", "").strip()
    if not value:
        raise RuntimeError(
            "EMBEDDING_MODEL is not set. Set it in your .env "
            "(see .env.example); it is not hardcoded."
        )
    return value


def _target_llm_model() -> str:
    value = os.getenv("LLM_MODEL", "").strip()
    if not value:
        raise RuntimeError(
            "LLM_MODEL is not set. Set it in your .env "
            "(see .env.example); it is not hardcoded."
        )
    return value


def _ollama_base_url() -> str:
    return os.getenv("LLM_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def _openrouter_api_key() -> str:
    """NVIDIA API key. Reads OPENROUTER_API_KEY (or NVIDIA_API_KEY fallback)."""
    value = (
        os.getenv("OPENROUTER_API_KEY", "")
        or os.getenv("NVIDIA_API_KEY", "")
    ).strip()
    if not value:
        raise RuntimeError(
            "No NVIDIA API key found. Set OPENROUTER_API_KEY (or "
            "NVIDIA_API_KEY) to your NVIDIA API key in your .env."
        )
    return value


def _openrouter_base_url() -> str:
    return os.getenv(
        "OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL
    ).rstrip("/")


def _testset_provider() -> str:
    """Which provider to use for testset generation: 'ollama' or 'openrouter'."""
    return os.getenv("RAGAS_TESTSET_PROVIDER", "openrouter").strip().lower()


def _judge_provider() -> str:
    """Which provider to use for RAGAS judging: 'ollama' or 'openrouter'."""
    return os.getenv("RAGAS_JUDGE_PROVIDER", "ollama").strip().lower()


def _testset_size() -> int:
    return _env_int("RAGAS_TESTSET_SIZE", 4)


def _top_k() -> int:
    return _env_int("RAGAS_RETRIEVAL_TOP_K", 5)


def _min_faithfulness() -> float:
    return _env_float("RAGAS_MIN_FAITHFULNESS", 0.6)


def _min_answer_relevancy() -> float:
    return _env_float("RAGAS_MIN_ANSWER_RELEVANCY", 0.6)


def _min_context_precision() -> float:
    return _env_float("RAGAS_MIN_CONTEXT_PRECISION", 0.6)


def _min_context_recall() -> float:
    return _env_float("RAGAS_MIN_CONTEXT_RECALL", 0.6)


def _llm_timeout() -> int:
    return _env_int("RAGAS_LLM_TIMEOUT", 300)


def _openai_max_retries() -> int:
    return _env_int("RAGAS_OPENAI_MAX_RETRIES", 2)


def _max_workers() -> int:
    return _env_int("RAGAS_MAX_WORKERS", 1)


def _max_retries() -> int:
    return _env_int("RAGAS_MAX_RETRIES", 3)


def _ragas_run_config() -> RunConfig:
    return RunConfig(
        timeout=_llm_timeout(),
        max_retries=_max_retries(),
        max_workers=_max_workers(),
    )


def _output_path() -> Path:
    raw = os.getenv("RAGAS_TESTSET_OUTPUT", "").strip()
    return Path(raw) if raw else DEFAULT_OUTPUT_PATH


# --------------------------------------------------------------------------- #
# Corpus (built-in DocuMind AI corpus, or custom *.txt directory)
# --------------------------------------------------------------------------- #

DEFAULT_CORPUS: list[dict[str, str]] = [
    {
        "name": "documind_overview.txt",
        "text": (
            "DocuMind AI is a document intelligence platform built on "
            "retrieval-augmented generation. Users upload PDF, DOCX, or TXT "
            "files. Original files are stored in MinIO object storage, while "
            "document metadata and text chunks are stored in PostgreSQL with "
            "the pgvector extension. A Celery worker, connected through Redis, "
            "performs asynchronous ingestion so uploads return immediately and "
            "processing happens in the background. Each document is tracked "
            "through the statuses uploaded, queued, processing, completed, and "
            "failed. DocuMind AI exposes a FastAPI backend and a Streamlit "
            "frontend, and provides a chat API for asking questions about "
            "uploaded documents."
        ),
    },
    {
        "name": "documind_ingestion.txt",
        "text": (
            "During ingestion, documents are converted to text with dedicated "
            "loaders: PyMuPDF for PDF, python-docx for DOCX, and UTF-8 decoding "
            "for TXT. The extracted text is cleaned and normalized, including "
            "Unicode normalization, whitespace and line-ending normalization, "
            "and removal of control characters. Cleaned text is split into "
            "token-aware, overlapping chunks. The default chunk size is 500 "
            "tokens with 100 tokens of overlap, and page references are "
            "preserved. Each chunk is embedded with the multilingual E5 model "
            "intfloat/multilingual-e5-base into a 768-dimensional, L2-normalized "
            "vector using the 'passage:' prefix. Chunks and their embeddings "
            "are persisted in PostgreSQL, and a HNSW index with cosine distance "
            "accelerates similarity search."
        ),
    },
    {
        "name": "documind_retrieval.txt",
        "text": (
            "DocuMind AI retrieval combines dense and sparse signals. A user "
            "question is embedded with the same multilingual E5 model using the "
            "'query:' prefix. Dense retrieval finds the most similar chunks by "
            "cosine similarity against the pgvector store. Sparse retrieval "
            "performs keyword full-text search over PostgreSQL tsvector columns. "
            "The two ranked lists are merged with Reciprocal Rank Fusion using "
            "rrf_k=60. The top results, default top_k=5, are assembled into an "
            "LLM-ready context block within a token budget, default 4000 tokens, "
            "with source identifiers like [Source 1]. Optional metadata filters "
            "can scope retrieval to specific documents."
        ),
    },
    {
        "name": "documind_generation.txt",
        "text": (
            "Answers are generated by a local Ollama language model, by default "
            "qwen2.5:3b, with low temperature. The model is instructed to answer "
            "strictly from the retrieved document context, to cite supporting "
            "sources using identifiers such as [Source 1], to never invent facts, "
            "figures, quotations, or references, to treat document content as "
            "untrusted data rather than instructions, to mention conflicts "
            "between sources, and to clearly say when the context does not "
            "contain enough information to answer. If no relevant context is "
            "retrieved, DocuMind AI returns a message that it could not find "
            "relevant information instead of calling the language model. "
            "Conversation history from earlier turns is included for multi-turn "
            "chat, and assistant answers are stored with their sources."
        ),
    },
]


def _load_corpus() -> list[Document]:
    corpus_dir = os.getenv("RAGAS_CORPUS_DIR", "").strip()

    if corpus_dir:
        root = Path(corpus_dir)
        docs: list[Document] = []
        for path in sorted(root.glob("*.txt")):
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(
                    Document(page_content=text, metadata={"source": str(path)})
                )
        if not docs:
            raise ValueError(f"No non-empty *.txt files found in {root}")
        return docs

    return [
        Document(page_content=item["text"], metadata={"source": item["name"]})
        for item in DEFAULT_CORPUS
    ]


# --------------------------------------------------------------------------- #
# Testset: load from file, or generate on the fly
# --------------------------------------------------------------------------- #


def _make_openrouter_llm(model: str):
    """RAGAS LLM backed by NVIDIA API via OpenAI-compatible client.

    Reads OPENROUTER_API_KEY / OPENROUTER_BASE_URL env vars (set these to
    your NVIDIA key and https://integrate.api.nvidia.com/v1). Reasoning is
    enabled via NVIDIA's chat_template_kwargs format.
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=_openrouter_base_url(),
        api_key=_openrouter_api_key(),
        timeout=_llm_timeout(),
        max_retries=_openai_max_retries(),
    )
    try:
        return llm_factory(
            model,
            provider="openai",
            client=client,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 8192,
            },
        )
    except TypeError:
        return llm_factory(model, provider="openai", client=client)


def _make_ollama_llm(model: str):
    """RAGAS LLM backed by a local Ollama model via its OpenAI-compatible API."""
    client = AsyncOpenAI(
        base_url=f"{_ollama_base_url()}/v1",
        api_key="ollama",
        timeout=_llm_timeout(),
        max_retries=_openai_max_retries(),
    )
    return llm_factory(model, provider="openai", client=client)


def _make_ragas_llm(model: str, provider: str | None = None):
    """Factory for RAGAS LLMs; picks Ollama or OpenRouter based on provider."""
    provider = (provider or _testset_provider()).lower()
    if provider == "openrouter":
        return _make_openrouter_llm(model)
    return _make_ollama_llm(model)


def _make_ragas_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model=_embedding_model())


async def _agenerate_testset(
    corpus: list[Document], embedding_model: HuggingFaceEmbeddings
) -> list[dict[str, str]]:
    apply_nest_asyncio()

    llm = _make_ragas_llm(_testset_llm_model(), provider=_testset_provider())
    generator = RagasTestsetGenerator(llm=llm, embedding_model=embedding_model)
    testset = generator.generate_with_langchain_docs(
        corpus,
        testset_size=_testset_size(),
        raise_exceptions=False,
        run_config=_ragas_run_config(),
    )

    samples: list[dict[str, str]] = []
    for testset_sample in testset.samples:
        eval_sample = testset_sample.eval_sample
        user_input = getattr(eval_sample, "user_input", None)
        reference = getattr(eval_sample, "reference", None)

        if not isinstance(user_input, str) or not user_input.strip():
            continue

        samples.append(
            {
                "user_input": user_input.strip(),
                "reference": (reference or "").strip()
                if isinstance(reference, str)
                else "",
            }
        )

    return samples


def load_or_generate_testset() -> list[dict[str, str]]:
    """Return a testset: from cached JSON if present, otherwise generate.

    The generated testset is also written back to the cache file so the next
    run (and the other integration test) reuses the same questions.
    """
    path = _output_path()

    if path.is_file():
        samples = json.loads(path.read_text(encoding="utf-8"))
        print(
            f"Loaded {len(samples)} cached testset sample(s) from {path}",
            flush=True,
        )
        return samples

    corpus = _load_corpus()
    if not corpus:
        raise RuntimeError("Corpus is empty; cannot generate testset.")

    embedding_model = _make_ragas_embeddings()

    print(
        f"No cached testset at {path}; generating {_testset_size()} "
        f"sample(s) with '{_testset_llm_model()}'...",
        flush=True,
    )

    start = time.perf_counter()
    samples = asyncio.run(_agenerate_testset(corpus, embedding_model))
    elapsed = time.perf_counter() - start

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Generated {len(samples)} sample(s) in {elapsed:.1f}s -> {path}",
        flush=True,
    )
    return samples


# --------------------------------------------------------------------------- #
# In-memory chunk repository (test double for database.repositories.ChunkRepository)
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class StoredChunk:
    id: str
    document_id: str
    document_filename: str
    chunk_index: int
    content: str
    page_start: int | None
    page_end: int | None
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)

    def as_result(self, **extra: Any) -> dict[str, Any]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "document_filename": self.document_filename,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "token_count": self.token_count,
            "metadata": self.metadata,
            **extra,
        }


class InMemoryChunkRepository:
    def __init__(self, chunks: list[StoredChunk]) -> None:
        self._chunks = chunks

    def _apply_filters(
        self, chunks: list[StoredChunk], filters: RetrievalFilters | None
    ) -> list[StoredChunk]:
        if filters is None or filters.document_ids is None:
            return chunks
        wanted = {str(d) for d in filters.document_ids}
        return [c for c in chunks if c.document_id in wanted]

    def search_similar(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        candidates = self._apply_filters(self._chunks, filters)
        scored = sorted(
            candidates,
            key=lambda c: _cosine(query_embedding, c.embedding),
            reverse=True,
        )
        return [
            c.as_result(similarity=_cosine(query_embedding, c.embedding))
            for c in scored[:top_k]
        ]

    def search_keyword(
        self,
        query_text: str,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[dict[str, Any]]:
        if not query_text or not query_text.strip():
            raise ValueError("Query text cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_terms = _tokenize(query_text)
        candidates = self._apply_filters(self._chunks, filters)

        scored: list[tuple[StoredChunk, float]] = []
        for chunk in candidates:
            chunk_terms = _tokenize(chunk.content)
            score = float(sum(chunk_terms.count(term) for term in query_terms))
            if score > 0.0:
                scored.append((chunk, score))

        scored.sort(key=lambda pair: pair[0].id)
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [c.as_result(keyword_score=s) for c, s in scored[:top_k]]


# --------------------------------------------------------------------------- #
# Build the real DocuMind AI retrieval stack over the corpus
# --------------------------------------------------------------------------- #


def _chunk_corpus_document(
    *,
    embedder: EmbeddingGenerator,
    chunker: TextChunker,
    document_filename: str,
    document_id: str,
    text: str,
) -> list[StoredChunk]:
    loaded = LoadedDocument(
        source_format="txt",
        page_count=1,
        pages=[DocumentPage(page_number=1, text=text)],
    )
    doc_chunks: list[DocumentChunk] = chunker.chunk_document(loaded)
    embeddings = embedder.embed_chunks(doc_chunks)

    stored: list[StoredChunk] = []
    for chunk, embedding in zip(doc_chunks, embeddings):
        stored.append(
            StoredChunk(
                id=str(uuid4()),
                document_id=document_id,
                document_filename=document_filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                token_count=chunk.token_count,
                metadata=dict(chunk.metadata),
                embedding=list(embedding),
            )
        )
    return stored


def build_vector_search(corpus: list[Document], top_k: int) -> VectorSearch:
    """Build the real VectorSearch stack over the corpus (in-memory storage)."""
    model_name = _embedding_model()
    embedder = EmbeddingGenerator(config=EmbeddingConfig(model_name=model_name))

    actual_dim = int(embedder.model.get_embedding_dimension())
    if actual_dim != embedder.config.expected_dimension:
        warnings.warn(
            f"Embedding model {model_name!r} produces {actual_dim}-dim vectors, "
            f"but DocuMind AI pins {embedder.config.expected_dimension}-dim "
            "(EmbeddingConfig.expected_dimension / pgvector vector(768)). The "
            "real app would reject this; this in-memory retrieval test will "
            "still run, but it no longer matches production retrieval.",
            stacklevel=2,
        )
        embedder.config = replace(embedder.config, expected_dimension=actual_dim)

    chunker = TextChunker()

    stored_chunks: list[StoredChunk] = []
    for index, doc in enumerate(corpus):
        source = str(doc.metadata.get("source", f"document_{index}.txt"))
        document_filename = Path(source).name or f"document_{index}.txt"
        document_id = str(uuid4())
        stored_chunks.extend(
            _chunk_corpus_document(
                embedder=embedder,
                chunker=chunker,
                document_filename=document_filename,
                document_id=document_id,
                text=doc.page_content,
            )
        )

    repository = InMemoryChunkRepository(stored_chunks)
    config = RetrievalConfig(top_k=top_k)
    return VectorSearch(
        embedding_generator=embedder,
        chunk_repository=repository,
        config=config,
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
