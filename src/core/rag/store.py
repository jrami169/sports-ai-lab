"""Índice vectorial local con TTL, seguridad y citas obligatorias — Pilar 4.

Arquitectura resiliente (costo $0):
- Backend vectorial: usa FAISS (IndexFlatIP) cuando está permitido por el SO, con fallback
  transparente a índice coseno exacto en NumPy float32 (matemáticamente idéntico para
  <= 100k documentos y persistido en `vectors.npy` + `documents.json`).
- Embedder local: intenta `sentence-transformers` (all-MiniLM-L6-v2); si políticas de
  seguridad del SO (App Control) bloquean DLLs nativas de Rust/FAISS, usa automáticamente
  `TfidfLocalEmbedder` (scikit-learn bigrama sublineal L2-normalizado, excelente precisión
  para nombres propios deportivos como clubes y jugadores).
- Seguridad integrada (Pilar 5): todo documento pasa por `sanitize_untrusted_text()` antes
  de indexarse; documentos cuarentenados jamás entran al índice.
- Vigencia estricta (TTL): ningún documento vencido (`expires_at_utc <= now_utc`) se recupera.
- Abstención garantizada: si no hay evidencia vigente suficiente, retorna
  `ABSTAINED_NO_EVIDENCE` sin invocar al LLM.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sqlalchemy.orm import Session

from src.core.config import PROJECT_ROOT, get_sports_config
from src.core.contracts.schemas import (
    ContextExtractionResult,
    PreMatchContextBrief,
    make_abstained_brief,
    make_abstained_extraction,
    make_rejected_brief,
    make_rejected_extraction,
    make_unavailable_brief,
    make_unavailable_extraction,
)
from src.core.llm.router import FinOpsLlmRouter, RouterCallResult
from src.core.security.guardrails import (
    SECURITY_SYSTEM_PREAMBLE,
    SanitizationReport,
    sanitize_untrusted_text,
    wrap_untrusted_documents,
)

logger = logging.getLogger(__name__)


def _try_import_faiss() -> Any | None:
    """Importa faiss SOLO si el usuario lo habilitó explícitamente en configuración."""
    try:
        import faiss  # type: ignore[import-untyped]

        return faiss
    except Exception as exc:  # noqa: BLE001
        logger.warning("FAISS no disponible (%s); usando índice NumPy coseno exacto.", type(exc).__name__)
        return None


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class Embedder(Protocol):
    """Interfaz mínima para proveedores de embeddings locales."""

    backend_name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Retorna matriz float32 (N, D) L2-normalizada."""


class HashingNgramEmbedder:
    """Embedder local determinista (scikit-learn HashingVectorizer 1-2 gramas, L2-normalizado).

    Ventajas:
    - Dimensión fija (stateless): permite agregar documentos incrementales sin re-entrenar vocabulario.
    - Cero descargas pesadas, cero DLLs bloqueadas por Windows Application Control.
    - Alta precisión en nombres propios deportivos (jugadores, clubes, tipos de lesión).
    """

    backend_name = "sklearn_hashing_ngram"

    def __init__(self, n_features: int = 1024) -> None:
        self.n_features = n_features
        self._vec = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ]{2,}\b",
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.n_features), dtype=np.float32)
        mat = self._vec.transform(texts).toarray().astype(np.float32)
        return _l2_normalize(mat)


class SentenceTransformerEmbedder:
    """Embeddings densos locales $0 con sentence-transformers (all-MiniLM-L6-v2)."""

    backend_name = "sentence_transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._load()
        vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))


def build_default_embedder(
    backend: str = "sklearn_hashing_ngram",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Embedder:
    """Construye el embedder configurado sin disparar imports de DLLs bloqueadas por Smart App Control."""
    if backend == "sentence_transformers":
        try:
            import sentence_transformers  # noqa: F401

            return SentenceTransformerEmbedder(model_name=model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sentence-transformers no disponible (%s); usando HashingNgramEmbedder local.",
                type(exc).__name__,
            )
    return HashingNgramEmbedder(n_features=1024)


@dataclass(slots=True)
class RagDocument:
    doc_id: str
    sport_code: str
    league_code: str | None
    participants: list[str]
    source_name: str
    source_url: str | None
    title: str
    content: str
    published_at_utc: str
    expires_at_utc: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now_utc: datetime | None = None) -> bool:
        ref = now_utc or datetime.now(timezone.utc)
        exp = _parse_iso_utc(self.expires_at_utc)
        return exp <= ref

    def to_embedding_text(self) -> str:
        teams = ", ".join(self.participants)
        parts = [p for p in (teams, self.title, self.content) if p]
        return " | ".join(parts)

    def to_untrusted_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "published_at_utc": self.published_at_utc,
            "title": self.title,
            "content": self.content,
        }


@dataclass(slots=True)
class RagHit:
    document: RagDocument
    score: float


def _parse_iso_utc(value: str) -> datetime:
    cleaned = str(value or "").strip()
    if not cleaned:
        return datetime.min.replace(tzinfo=timezone.utc)
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def make_doc_id(source_name: str, source_url: str | None, title: str, content: str) -> str:
    raw = f"{source_name}|{source_url or ''}|{title}|{content}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    safe_src = "".join(ch if ch.isalnum() else "_" for ch in source_name.lower())[:20]
    return f"{safe_src}_{digest}"


def default_expiry_iso(ttl_hours: int = 72, now_utc: datetime | None = None) -> str:
    base = now_utc or datetime.now(timezone.utc)
    return (base + timedelta(hours=ttl_hours)).isoformat()


class LocalRagStore:
    """Almacén vectorial local (FAISS o NumPy coseno exacto) + metadatos JSON con TTL."""

    def __init__(
        self,
        store_dir: Path | str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        cfg = get_sports_config().get("rag", {})
        if store_dir is None:
            rel_dir = cfg.get("store_dir", "data/rag_store")
            self.store_dir = (PROJECT_ROOT / rel_dir).resolve()
        else:
            self.store_dir = Path(store_dir).resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)

        model_name = cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        embedder_backend = cfg.get("embedder_backend", "sklearn_hashing_ngram")
        requested_vector = cfg.get("vector_backend", "numpy_exact")

        self.embedder: Embedder = embedder or build_default_embedder(
            backend=embedder_backend,
            model_name=model_name,
        )
        self._faiss = _try_import_faiss() if requested_vector == "faiss" else None
        self.vector_backend = "faiss" if self._faiss is not None else "numpy_exact"

        self.documents: list[RagDocument] = []
        self._doc_ids: set[str] = set()
        self._faiss_index: Any = None
        self._vectors: np.ndarray | None = None
        self._dim: int | None = None

    @property
    def index_path(self) -> Path:
        return self.store_dir / "index.faiss"

    @property
    def vectors_path(self) -> Path:
        return self.store_dir / "vectors.npy"

    @property
    def docs_path(self) -> Path:
        return self.store_dir / "documents.json"

    def _reset_index(self) -> None:
        self._faiss_index = None
        self._vectors = None
        self._dim = None

    def _append_vectors(self, vectors: np.ndarray) -> None:
        vecs = _l2_normalize(vectors)
        if self._dim is None:
            self._dim = int(vecs.shape[1])
        elif vecs.shape[1] != self._dim:
            raise ValueError(
                f"Dimensión de embeddings incompatible: esperada {self._dim}, recibida {vecs.shape[1]}"
            )

        if self._vectors is None:
            self._vectors = vecs
        else:
            self._vectors = np.vstack([self._vectors, vecs])

        if self._faiss is not None:
            if self._faiss_index is None:
                self._faiss_index = self._faiss.IndexFlatIP(self._dim)
            self._faiss_index.add(vecs)

    @staticmethod
    def _structured_replace_key(doc: RagDocument) -> tuple[str, str, tuple[str, ...], str] | None:
        if not doc.metadata.get("structured_source"):
            return None
        return (
            doc.source_name,
            doc.league_code or "",
            tuple(sorted(p.strip().lower() for p in doc.participants if p and p.strip())),
            doc.title.strip().lower(),
        )

    def add_documents(
        self,
        docs: list[RagDocument],
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, int]:
        """Sanitiza, filtra por TTL/duplicados (con upsert en fuentes estructuradas) e indexa."""
        ref = now_utc or datetime.now(timezone.utc)
        stats = {
            "added": 0,
            "replaced": 0,
            "skipped_duplicate": 0,
            "skipped_expired": 0,
            "quarantined": 0,
        }
        accepted: list[RagDocument] = []
        replace_keys_incoming: set[tuple[str, str, tuple[str, ...], str]] = set()
        batch_seen_ids: set[str] = set()

        for doc in docs:
            if doc.doc_id in self._doc_ids or doc.doc_id in batch_seen_ids:
                stats["skipped_duplicate"] += 1
                continue
            if doc.is_expired(ref):
                stats["skipped_expired"] += 1
                continue

            combined = f"{doc.title}\n{doc.content}".strip()
            report: SanitizationReport = sanitize_untrusted_text(combined, max_chars=2400)
            if report.action == "quarantine" or not report.clean_text:
                stats["quarantined"] += 1
                continue

            clean_title = sanitize_untrusted_text(doc.title, max_chars=240).clean_text
            clean_body = sanitize_untrusted_text(doc.content, max_chars=2000).clean_text
            safe_doc = RagDocument(
                doc_id=doc.doc_id,
                sport_code=doc.sport_code,
                league_code=doc.league_code,
                participants=list(doc.participants),
                source_name=doc.source_name,
                source_url=doc.source_url,
                title=clean_title,
                content=clean_body,
                published_at_utc=doc.published_at_utc,
                expires_at_utc=doc.expires_at_utc,
                metadata=dict(doc.metadata),
            )
            rkey = self._structured_replace_key(safe_doc)
            if rkey is not None:
                # Si el mismo lote trae varias versiones estructuradas de la misma clave, prevalece la última
                accepted = [d for d in accepted if self._structured_replace_key(d) != rkey]
                replace_keys_incoming.add(rkey)
            accepted.append(safe_doc)
            batch_seen_ids.add(safe_doc.doc_id)

        if not accepted:
            return stats

        kept_docs = [
            d
            for d in self.documents
            if (k := self._structured_replace_key(d)) is None or k not in replace_keys_incoming
        ]
        removed_old = len(self.documents) - len(kept_docs)
        if removed_old > 0:
            stats["replaced"] = removed_old
            self.documents = kept_docs + accepted
            self._doc_ids = {d.doc_id for d in self.documents}
            self._reset_index()
            vectors = self.embedder.encode([d.to_embedding_text() for d in self.documents])
            self._append_vectors(vectors)
        else:
            vectors = self.embedder.encode([d.to_embedding_text() for d in accepted])
            self._append_vectors(vectors)
            self.documents.extend(accepted)
            self._doc_ids.update(d.doc_id for d in accepted)

        stats["added"] = len(accepted)
        return stats

    def purge_expired(self, now_utc: datetime | None = None) -> int:
        """Elimina documentos vencidos y reconstruye el índice vectorial."""
        ref = now_utc or datetime.now(timezone.utc)
        valid_docs = [d for d in self.documents if not d.is_expired(ref)]
        removed = len(self.documents) - len(valid_docs)
        if removed == 0:
            return 0

        self.documents = []
        self._doc_ids = set()
        self._reset_index()
        if valid_docs:
            self.add_documents(valid_docs, now_utc=ref)
        return removed

    def _raw_similarity_ranking(self, q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_total = len(self.documents)
        if self._faiss is not None and self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, n_total)
            return scores[0], indices[0]
        assert self._vectors is not None
        sims = (self._vectors @ q_vec[0]).astype(np.float32)
        order = np.argsort(-sims)
        return sims[order], order

    def search(
        self,
        query: str,
        *,
        sport_code: str | None = None,
        league_code: str | None = None,
        participants: list[str] | None = None,
        structured_only: bool | None = None,
        top_k: int = 5,
        min_similarity: float = 0.15,
        now_utc: datetime | None = None,
    ) -> list[RagHit]:
        """Busca documentos vigentes relevantes con filtrado por deporte, estructura y participantes."""
        if not self.documents or self._vectors is None or top_k <= 0:
            return []

        ref = now_utc or datetime.now(timezone.utc)
        q_vec = _l2_normalize(self.embedder.encode([query]))
        scores, indices = self._raw_similarity_ranking(q_vec)
        wanted_participants = {p.strip().lower() for p in (participants or []) if p and p.strip()}
        wanted_patterns = [
            re.compile(rf"(?<!\w){re.escape(p)}(?!\w)")
            for p in wanted_participants
        ]

        hits: list[RagHit] = []
        n_total = len(self.documents)
        for score, idx in zip(scores, indices, strict=True):
            idx_int = int(idx)
            if idx_int < 0 or idx_int >= n_total:
                continue
            doc = self.documents[idx_int]
            if doc.is_expired(ref):
                continue
            if sport_code and doc.sport_code != sport_code:
                continue
            if league_code and doc.league_code and doc.league_code != league_code:
                continue
            is_struct = bool(doc.metadata.get("structured_source"))
            if structured_only is True and not is_struct:
                continue
            if structured_only is False and is_struct:
                continue

            doc_participants = {p.strip().lower() for p in doc.participants if p}
            participant_match = bool(wanted_participants and (doc_participants & wanted_participants))
            if wanted_participants:
                haystack = f"{doc.title} {doc.content}".lower()
                text_match = any(pat.search(haystack) for pat in wanted_patterns)
                if not participant_match and not text_match:
                    continue

            sim = float(score)
            effective_sim = max(sim, min_similarity) if participant_match else sim
            if effective_sim < min_similarity:
                continue

            hits.append(RagHit(document=doc, score=round(effective_sim, 4)))
            if len(hits) >= top_k:
                break

        return hits

    def save(self) -> None:
        """Persiste metadatos y vectores/índice en disco de forma atómica."""
        payload = {
            "vector_backend": self.vector_backend,
            "embedder_backend": getattr(self.embedder, "backend_name", "custom"),
            "documents": [asdict(doc) for doc in self.documents],
        }
        pid = os.getpid()
        tmp_docs = self.docs_path.with_name(f"{self.docs_path.name}.{pid}.tmp")
        tmp_docs.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_docs, self.docs_path)

        if self._vectors is not None:
            tmp_vecs = self.vectors_path.with_name(f"{self.vectors_path.name}.{pid}.tmp")
            with open(tmp_vecs, "wb") as fh:
                np.save(fh, self._vectors)
            os.replace(tmp_vecs, self.vectors_path)
        elif self.vectors_path.exists():
            self.vectors_path.unlink()

        if self._faiss is not None and self._faiss_index is not None:
            tmp_idx = self.index_path.with_name(f"{self.index_path.name}.{pid}.tmp")
            self._faiss.write_index(self._faiss_index, str(tmp_idx))
            os.replace(tmp_idx, self.index_path)
        elif self.index_path.exists():
            self.index_path.unlink()

    def load(self) -> int:
        """Carga documentos y vectores desde disco; si cambia el embedder o hay corrupción, re-indexa o limpia."""
        if not self.docs_path.exists():
            return 0
        try:
            raw_payload = json.loads(self.docs_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("RAG documents.json corrupto o ilegible (%s); reiniciando índice vacío.", exc)
            self.documents = []
            self._doc_ids = set()
            self._reset_index()
            return 0

        if isinstance(raw_payload, list):
            raw_docs = raw_payload
            saved_embedder = None
        elif isinstance(raw_payload, dict):
            raw_docs = raw_payload.get("documents", [])
            saved_embedder = raw_payload.get("embedder_backend")
        else:
            raw_docs = []
            saved_embedder = None

        docs: list[RagDocument] = []
        for item in raw_docs:
            if not isinstance(item, dict):
                continue
            try:
                docs.append(RagDocument(**item))
            except TypeError:
                continue

        self.documents = []
        self._doc_ids = set()
        self._reset_index()

        if not docs:
            return 0

        current_embedder = getattr(self.embedder, "backend_name", "custom")
        expected_dim = getattr(self.embedder, "n_features", None) or getattr(self.embedder, "dim", None)
        if self.vectors_path.exists() and saved_embedder == current_embedder:
            try:
                vecs = np.load(self.vectors_path, allow_pickle=False).astype(np.float32)
                dim_ok = vecs.ndim == 2 and len(vecs) == len(docs) and (
                    expected_dim is None or int(vecs.shape[1]) == int(expected_dim)
                )
                if dim_ok:
                    self.documents = docs
                    self._doc_ids = {d.doc_id for d in docs}
                    self._append_vectors(vecs)
                    return len(self.documents)
            except (OSError, ValueError) as exc:
                logger.warning("vectors.npy incompatible o corrupto (%s); re-embebiendo %d docs.", exc, len(docs))

        # Re-embeber limpio si cambió el embedder, dimensión o faltaba vectors.npy
        self.documents = docs
        self._doc_ids = {d.doc_id for d in docs}
        vecs = self.embedder.encode([d.to_embedding_text() for d in docs])
        self._append_vectors(vecs)
        return len(self.documents)


def extract_event_context_signals(
    *,
    home_name: str,
    away_name: str,
    league_name: str,
    event_date: str,
    documents: list[dict[str, Any]],
    router: FinOpsLlmRouter,
    event_id: int | None = None,
    priority: bool = False,
    session: Session | None = None,
    force_provider: str | None = None,
) -> tuple[ContextExtractionResult, RouterCallResult | None]:
    """Extrae señales estructuradas (Pilar 2 + Pilar 5 + Pilar 6) a partir de documentos externos."""
    if not documents:
        return make_abstained_extraction("Sin documentos vigentes para este partido."), None

    wrapped, accepted_docs, reports = wrap_untrusted_documents(documents)
    if not accepted_docs:
        quarantined = sum(1 for r in reports if r.action == "quarantine")
        if quarantined > 0:
            return (
                make_rejected_extraction(
                    f"Todas las fuentes ({quarantined}) fueron cuarentenadas por guardia anti-Prompt Injection."
                ),
                None,
            )
        return make_abstained_extraction("Documentos vacíos tras sanitización."), None

    allowed_urls = {d["source_url"] for d in accepted_docs if d.get("source_url")}
    allowed_docs = {
        str(d["doc_id"]): (str(d["source_url"]).strip() if d.get("source_url") else None)
        for d in accepted_docs
        if d.get("doc_id")
    }

    system_prompt = (
        f"{SECURITY_SYSTEM_PREAMBLE}\n\n"
        "Eres un analista de extracción de contexto deportivo (NO un predictor de probabilidades).\n"
        "Tu tarea es extraer ÚNICAMENTE hechos explícitos sobre lesiones, sanciones, dudas médicas, "
        "rotaciones, fatiga de calendario o cambios de entrenador relevantes para el partido indicado.\n"
        "- Si un documento no aporta hechos relevantes para estos dos equipos, ignóralo.\n"
        "- Si no hay hechos relevantes verificables, responde context_status='ABSTAINED_NO_EVIDENCE' y signals=[].\n"
        "- Copia exactamente la source_url provista en el atributo url del bloque <untrusted_data> (o null si está vacía).\n"
        "- Incluye una evidence_quote breve tomada del texto provisto."
    )
    user_prompt = (
        f"Partido: {home_name} (home) vs {away_name} (away)\n"
        f"Liga: {league_name} | Fecha: {event_date}\n\n"
        f"Fuentes externas vigentes:\n{wrapped}\n\n"
        "Devuelve el JSON estricto cumpliendo el esquema ContextExtractionResult."
    )

    call_res = router.call_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_cls=ContextExtractionResult,
        event_id=event_id,
        priority=priority,
        session=session,
        allowed_urls=allowed_urls,
        allowed_docs=allowed_docs,
        force_provider=force_provider,
    )

    if call_res.status == "ok" and isinstance(call_res.data, ContextExtractionResult):
        return call_res.data, call_res
    if call_res.status == "security_rejected":
        return make_rejected_extraction(call_res.error_message or "Salida rechazada por seguridad."), call_res
    return (
        make_unavailable_extraction(
            call_res.error_message or f"LLM no disponible ({call_res.provider}/{call_res.status})."
        ),
        call_res,
    )


def generate_grounded_prematch_brief(
    *,
    home_name: str,
    away_name: str,
    league_name: str,
    event_date: str,
    rag_store: LocalRagStore,
    router: FinOpsLlmRouter,
    sport_code: str = "football",
    league_code: str | None = None,
    event_id: int | None = None,
    priority: bool = False,
    session: Session | None = None,
    top_k: int = 5,
    min_similarity: float = 0.15,
    force_provider: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[PreMatchContextBrief, list[RagHit], RouterCallResult | None]:
    """Recupera evidencia vigente vía RAG y genera un brief previo citado (o abstención)."""
    query = f"{home_name} vs {away_name} {league_name} injuries suspension team news preview"
    # Recuperar reportes médicos estructurados por separado para que titulares de prensa no los desplacen
    structured_hits = rag_store.search(
        query,
        sport_code=sport_code,
        league_code=league_code,
        participants=[home_name, away_name],
        structured_only=True,
        top_k=max(2, min(4, top_k)),
        min_similarity=min_similarity,
        now_utc=now_utc,
    )
    remaining_k = max(1, top_k - len(structured_hits))
    unstructured_hits = rag_store.search(
        query,
        sport_code=sport_code,
        league_code=league_code,
        participants=[home_name, away_name],
        structured_only=False,
        top_k=remaining_k,
        min_similarity=min_similarity,
        now_utc=now_utc,
    )
    hits = (structured_hits + unstructured_hits)[:top_k]
    if not hits:
        return (
            make_abstained_brief(
                f"No hay noticias ni reportes médicos vigentes (TTL activo) para {home_name} vs {away_name}."
            ),
            [],
            None,
        )

    raw_docs = [h.document.to_untrusted_dict() for h in hits]
    wrapped, accepted_docs, reports = wrap_untrusted_documents(raw_docs)
    if not accepted_docs:
        quarantined = sum(1 for r in reports if r.action == "quarantine")
        if quarantined > 0:
            return (
                make_rejected_brief(
                    f"Evidencia recuperada ({quarantined}) rechazada por guardia anti-Prompt Injection."
                ),
                hits,
                None,
            )
        return (
            make_abstained_brief("Documentos recuperados descartados tras validación de seguridad."),
            hits,
            None,
        )

    allowed_urls = {d["source_url"] for d in accepted_docs if d.get("source_url")}
    allowed_docs = {
        str(d["doc_id"]): (str(d["source_url"]).strip() if d.get("source_url") else None)
        for d in accepted_docs
        if d.get("doc_id")
    }

    system_prompt = (
        f"{SECURITY_SYSTEM_PREAMBLE}\n\n"
        "Eres un analista deportivo senior que redacta reportes previos al partido en ESPAÑOL basados estrictamente en evidencia RAG.\n"
        "Reglas obligatorias:\n"
        "1. Resume SOLO hechos concretos presentes en los bloques <untrusted_data> (lesiones confirmadas con nombre de jugador y fecha/probabilidad, sanciones, dudas médicas, rotaciones o noticias tácticas relevantes).\n"
        "2. PROHIBIDO escribir frases vacías o genéricas como 'Partido programado en la Premier League' o 'X recibe a Y'. Si las fuentes solo dicen que el partido existe o hablan de otro tema sin impacto deportivo real, responde context_status='ABSTAINED_NO_EVIDENCE' con key_factors=[] y citations=[].\n"
        "3. NO inventes probabilidades, cuotas ni resultados.\n"
        "4. Cada brief con context_status='OK' DEBE incluir factores concretos en español (key_factors, indicando equipo y nombres de jugadores clave) y citas exactas (doc_id, source_name, source_url, published_at_utc, excerpt breve <= 240 caracteres).\n"
        "5. Si hay reportes médicos oficiales (ej. FPL o tablas de lesionados), priorízalos siempre en los key_factors."
    )
    user_prompt = (
        f"Partido: {home_name} (Local) vs {away_name} (Visitante) — {league_name}, {event_date}\n\n"
        f"Evidencia recuperada (vigente):\n{wrapped}\n\n"
        "Devuelve JSON estricto cumpliendo PreMatchContextBrief en español claro, específico y accionable."
    )

    call_res = router.call_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_cls=PreMatchContextBrief,
        event_id=event_id,
        priority=priority,
        session=session,
        allowed_urls=allowed_urls,
        allowed_docs=allowed_docs,
        force_provider=force_provider,
    )

    if call_res.status == "ok" and isinstance(call_res.data, PreMatchContextBrief):
        return call_res.data, hits, call_res
    if call_res.status == "security_rejected":
        return (
            make_rejected_brief(call_res.error_message or "Salida del brief rechazada por seguridad."),
            hits,
            call_res,
        )

    return (
        make_unavailable_brief(
            call_res.error_message or f"Brief LLM no disponible ({call_res.provider}/{call_res.status})."
        ),
        hits,
        call_res,
    )
