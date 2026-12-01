"""Generate a RAGAS synthetic testset for DocuMind AI RAG tests.

Run this once to produce a reusable testset JSON, then point both
integration tests at it so they share identical questions/references:

    python scripts/generate_ragas_testset.py

The testset is generated with RAGAS ``TestsetGenerator`` using NVIDIA's API
(default ``nvidia/nemotron-3-ultra-550b-a55b:free``) via an OpenAI-compatible
client. No local model is loaded. No external dataset is required --
questions are synthesized from the built-in DocuMind corpus, or
from ``*.txt`` files in ``RAGAS_CORPUS_DIR`` if set.

Output (default ``tests/integration/testsets/ragas_testset.json``):

    [
      {"user_input": "...", "reference": "..."},
      ...
    ]

Environment variables
---------------------
* RAGAS_TESTSET_LLM_MODEL   default ``nvidia/nemotron-3-ultra-550b-a55b:free``
                            (testset generator LLM via NVIDIA API)
* RAGAS_TESTSET_PROVIDER    default ``openrouter`` (``openrouter`` or ``ollama``)
* OPENROUTER_API_KEY        your NVIDIA API key (or NVIDIA_API_KEY fallback)
* OPENROUTER_BASE_URL       default ``https://integrate.api.nvidia.com/v1``
* RAGAS_CORPUS_DIR          directory of *.txt corpus files (built-in if unset)
* RAGAS_TESTSET_SIZE        default 4
* RAGAS_LLM_TIMEOUT         default 300 seconds per request
* RAGAS_OPENAI_MAX_RETRIES  default 2 (OpenAI client level)
* RAGAS_MAX_RETRIES         default 3 (RAGAS/instructor level)
* EMBEDDING_MODEL           read from .env (required; no default)
* RAGAS_TESTSET_OUTPUT      default ``tests/integration/testsets/ragas_testset.json``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Load project .env (EMBEDDING_MODEL, LLM_BASE_URL, etc.) first.
from dotenv import load_dotenv  # noqa: E402

load_dotenv()

import ragas  # noqa: E402  (importorskip equivalent for a script)
from langchain_core.documents import Document  # noqa: E402
from ragas.embeddings import HuggingFaceEmbeddings  # noqa: E402
from ragas import RunConfig  # noqa: E402
from ragas.llms.base import llm_factory  # noqa: E402
from ragas.testset import TestsetGenerator as RagasTestsetGenerator  # noqa: E402
from ragas.async_utils import apply_nest_asyncio  # noqa: E402

from openai import AsyncOpenAI  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_TESTSET_LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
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


def _testset_llm_model() -> str:
    return os.getenv("RAGAS_TESTSET_LLM_MODEL", DEFAULT_TESTSET_LLM_MODEL).strip()


def _embedding_model() -> str:
    value = os.getenv("EMBEDDING_MODEL", "").strip()
    if not value:
        print(
            "Error: EMBEDDING_MODEL is not set. Set it in your .env "
            "(see .env.example).",
            file=sys.stderr,
        )
        sys.exit(2)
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
        print(
            "Error: No NVIDIA API key found. Set OPENROUTER_API_KEY (or "
            "NVIDIA_API_KEY) to your NVIDIA API key in your .env.",
            file=sys.stderr,
        )
        sys.exit(2)
    return value


def _openrouter_base_url() -> str:
    return os.getenv(
        "OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL
    ).rstrip("/")


def _testset_provider() -> str:
    return os.getenv("RAGAS_TESTSET_PROVIDER", "openrouter").strip().lower()


def _testset_size() -> int:
    return _env_int("RAGAS_TESTSET_SIZE", 4)


def _llm_timeout() -> int:
    return _env_int("RAGAS_LLM_TIMEOUT", 300)


def _openai_max_retries() -> int:
    return _env_int("RAGAS_OPENAI_MAX_RETRIES", 2)


def _max_retries() -> int:
    return _env_int("RAGAS_MAX_RETRIES", 3)


def _max_workers() -> int:
    return _env_int("RAGAS_MAX_WORKERS", 1)


def _output_path() -> Path:
    raw = os.getenv("RAGAS_TESTSET_OUTPUT", "").strip()
    return Path(raw) if raw else DEFAULT_OUTPUT_PATH


def _ragas_run_config() -> RunConfig:
    return RunConfig(
        timeout=_llm_timeout(),
        max_retries=_max_retries(),
        max_workers=_max_workers(),
    )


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
            print(
                f"Error: No non-empty *.txt files found in {root}",
                file=sys.stderr,
            )
            sys.exit(2)
        return docs

    return [
        Document(page_content=item["text"], metadata={"source": item["name"]})
        for item in DEFAULT_CORPUS
    ]


# --------------------------------------------------------------------------- #
# Testset generation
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
    provider = (provider or _testset_provider()).lower()
    if provider == "openrouter":
        return _make_openrouter_llm(model)
    return _make_ollama_llm(model)


def _make_ragas_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model=_embedding_model())


async def _agenerate_testset(
    corpus: list[Document],
    embedding_model: HuggingFaceEmbeddings,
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


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a RAGAS synthetic testset for DocuMind AI tests."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSON path (default: "
            f"{DEFAULT_OUTPUT_PATH} or $RAGAS_TESTSET_OUTPUT)"
        ),
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Number of synthetic QA pairs to generate (default: $RAGAS_TESTSET_SIZE or 4)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model for testset generation (default: $RAGAS_TESTSET_LLM_MODEL or nvidia/nemotron-3-ultra-550b-a55b:free)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider: 'openrouter' or 'ollama' (default: $RAGAS_TESTSET_PROVIDER or openrouter)",
    )
    args = parser.parse_args()

    # Apply CLI overrides to env so the helper functions pick them up.
    if args.size is not None:
        os.environ["RAGAS_TESTSET_SIZE"] = str(args.size)
    if args.model is not None:
        os.environ["RAGAS_TESTSET_LLM_MODEL"] = args.model
    if args.provider is not None:
        os.environ["RAGAS_TESTSET_PROVIDER"] = args.provider

    output_path = args.output or _output_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    corpus = _load_corpus()
    print(
        f"Loaded {len(corpus)} corpus document(s); generating "
        f"{_testset_size()} synthetic question(s) with "
        f"'{_testset_llm_model()}'...",
        flush=True,
    )

    embedding_model = _make_ragas_embeddings()

    start = time.perf_counter()
    samples = __import__("asyncio").run(
        _agenerate_testset(corpus, embedding_model)
    )
    elapsed = time.perf_counter() - start

    output_path.write_text(
        json.dumps(samples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"Generated {len(samples)} sample(s) in {elapsed:.1f}s -> "
        f"{output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
