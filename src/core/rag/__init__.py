"""Motor RAG local con embeddings gratuitos, TTL y citas (Pilar 4)."""

from src.core.rag.store import (
    Embedder,
    HashingNgramEmbedder,
    LocalRagStore,
    RagDocument,
    RagHit,
    SentenceTransformerEmbedder,
    build_default_embedder,
    default_expiry_iso,
    extract_event_context_signals,
    generate_grounded_prematch_brief,
    make_doc_id,
)

__all__ = [
    "Embedder",
    "HashingNgramEmbedder",
    "LocalRagStore",
    "RagDocument",
    "RagHit",
    "SentenceTransformerEmbedder",
    "build_default_embedder",
    "default_expiry_iso",
    "extract_event_context_signals",
    "generate_grounded_prematch_brief",
    "make_doc_id",
]
