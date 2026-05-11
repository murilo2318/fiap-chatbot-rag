"""Serviço Qdrant — indexação e busca semântica.

Melhoria de chunking (M3): usa fronteiras de sentença em vez de corte
por caractere bruto. Isso reduz contexto partido no meio de frases e melhora
a qualidade da recuperação semântica no fluxo RAG.

Metadados enriquecidos: cada chunk armazena source, page, chunk_index,
total_chunks e char_count — informações usadas nas citações do ChatService.
"""

import logging
import re
import uuid
from pathlib import Path

from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.core.config import Settings
from src.services.llm_service import LLMService

logger = logging.getLogger(__name__)

DEFAULT_VECTOR_SIZE = 1536  # text-embedding-3-small
DEFAULT_DISTANCE = Distance.COSINE
DEFAULT_CLIENT_TIMEOUT = 60


class QdrantService:
    """Gerencia coleções, indexação de documentos e busca semântica no Qdrant."""

    def __init__(
        self,
        settings: Settings,
        llm_service: LLMService | None = None,
    ) -> None:
        if not settings.qdrant_endpoint:
            raise RuntimeError(
                "QDRANT_ENDPOINT não configurada. Defina no arquivo .env."
            )
        self._settings = settings
        self._llm = llm_service
        self._client = QdrantClient(
            url=settings.qdrant_endpoint,
            api_key=settings.qdrant_api_key,
            timeout=DEFAULT_CLIENT_TIMEOUT,
        )
        logger.info(
            "QdrantService inicializado",
            extra={"endpoint": settings.qdrant_endpoint},
        )

    # ── Gestão de coleções ────────────────────────────────────────────────────

    def list_collections(self) -> list[str]:
        return [c.name for c in self._client.get_collections().collections]

    def collection_exists(self, name: str) -> bool:
        return self._client.collection_exists(collection_name=name)

    def create_collection(
        self,
        name: str,
        vector_size: int = DEFAULT_VECTOR_SIZE,
        distance: Distance = DEFAULT_DISTANCE,
        recreate: bool = False,
    ) -> None:
        if self.collection_exists(name):
            if not recreate:
                return
            self.delete_collection(name)
        self._client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
        logger.info("Coleção criada", extra={"collection": name, "vector_size": vector_size})

    def delete_collection(self, name: str) -> None:
        self._client.delete_collection(collection_name=name)
        logger.info("Coleção removida", extra={"collection": name})

    # ── Indexação ─────────────────────────────────────────────────────────────

    def upsert_points(
        self,
        collection_name: str,
        vectors: list[list[float]],
        payloads: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        payloads = payloads or [{} for _ in vectors]
        ids = ids or [str(uuid.uuid4()) for _ in vectors]
        points = [
            PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads)
        ]
        self._client.upsert(collection_name=collection_name, points=points)

    def upload_texts(
        self,
        collection_name: str,
        texts: list[str],
        metadata: list[dict] | None = None,
    ) -> int:
        self._require_llm()
        vectors = [self._llm.get_embedding(t) for t in texts]  # type: ignore[union-attr]
        payloads: list[dict] = []
        for i, text in enumerate(texts):
            payload: dict = {"text": text}
            if metadata and i < len(metadata):
                payload.update(metadata[i])
            payloads.append(payload)
        self.upsert_points(collection_name, vectors, payloads)
        logger.info(
            "Textos indexados",
            extra={"collection": collection_name, "chunks": len(texts)},
        )
        return len(texts)

    def upload_file(self, collection_name: str, file_path: str) -> int:
        """Extrai texto, divide em chunks e indexa no Qdrant."""
        path = Path(file_path)
        chunk_size = self._settings.chunk_size
        chunk_overlap = self._settings.chunk_overlap

        if path.suffix.lower() == ".pdf":
            chunks, metadata = self._extract_pdf(path, chunk_size, chunk_overlap)
        else:
            text = path.read_text(encoding="utf-8")
            chunks = self._chunk_text(text, chunk_size, chunk_overlap)
            total = len(chunks)
            metadata = [
                {
                    "source": path.name,
                    "chunk_index": i,
                    "total_chunks": total,
                    "char_count": len(c),
                }
                for i, c in enumerate(chunks)
            ]

        if not chunks:
            logger.warning("Nenhum chunk gerado", extra={"file": path.name})
            return 0

        logger.info(
            "Arquivo processado",
            extra={"file": path.name, "chunks": len(chunks)},
        )
        return self.upload_texts(collection_name, chunks, metadata)

    # ── Busca ─────────────────────────────────────────────────────────────────

    def search(
        self,
        collection_name: str,
        query: str,
        limit: int = 5,
    ) -> list[dict]:
        self._require_llm()
        vector = self._llm.get_embedding(query)  # type: ignore[union-attr]
        result = self._client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=limit,
        )
        hits = [
            {"id": p.id, "score": p.score, "payload": p.payload}
            for p in result.points
        ]
        logger.debug(
            "Busca realizada",
            extra={"collection": collection_name, "hits": len(hits)},
        )
        return hits

    # ── Internos ──────────────────────────────────────────────────────────────

    def _require_llm(self) -> None:
        if self._llm is None:
            raise RuntimeError(
                "LLMService é necessário para gerar embeddings. "
                "Passe llm_service no construtor."
            )

    def _extract_pdf(
        self, path: Path, chunk_size: int, chunk_overlap: int
    ) -> tuple[list[str], list[dict]]:
        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
        all_chunks: list[str] = []
        all_meta: list[dict] = []

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if not page_text.strip():
                continue
            page_chunks = self._chunk_text(page_text, chunk_size, chunk_overlap)
            for i, chunk in enumerate(page_chunks):
                all_chunks.append(chunk)
                all_meta.append(
                    {
                        "source": path.name,
                        "page": page_num,
                        "total_pages": total_pages,
                        "chunk_index": i,
                        "total_chunks_in_page": len(page_chunks),
                        "char_count": len(chunk),
                    }
                )
        return all_chunks, all_meta

    @staticmethod
    def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        """Chunking por fronteira de sentença (M3).

        Estratégia:
        1. Divide o texto em sentenças usando pontuação e quebras de parágrafo.
        2. Acumula sentenças até atingir chunk_size.
        3. Ao fechar um chunk, reutiliza as últimas sentenças que cabem em
           `overlap` caracteres para manter contexto entre chunks adjacentes.
        4. Sentenças individuais maiores que chunk_size são subdivididas por
           caractere como fallback (evita chunks infinitos).

        Resultado: chunks que nunca cortam no meio de uma sentença,
        melhorando a coerência semântica e a qualidade da recuperação RAG.
        """
        if chunk_size <= overlap:
            raise ValueError("chunk_size deve ser maior que overlap.")

        # Divide em sentenças: ponto/exclamação/interrogação seguidos de espaço
        # ou dupla quebra de linha (parágrafos)
        sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            s_len = len(sentence)

            # Sentença maior que chunk_size: forçar subdivisão por caractere
            if s_len > chunk_size:
                if current:
                    chunks.append(" ".join(current))
                    current, current_len = [], 0
                for start in range(0, s_len, chunk_size - overlap):
                    sub = sentence[start : start + chunk_size]
                    if sub.strip():
                        chunks.append(sub.strip())
                continue

            # Se adicionar essa sentença ultrapassar chunk_size, fechar chunk atual
            if current_len + s_len + 1 > chunk_size and current:
                chunks.append(" ".join(current))
                # Overlap: reutilizar últimas sentenças que cabem em `overlap` chars
                overlap_buf: list[str] = []
                overlap_len = 0
                for s in reversed(current):
                    if overlap_len + len(s) + 1 <= overlap:
                        overlap_buf.insert(0, s)
                        overlap_len += len(s) + 1
                    else:
                        break
                current = overlap_buf
                current_len = overlap_len

            current.append(sentence)
            current_len += s_len + 1

        if current:
            chunks.append(" ".join(current))

        return [c for c in chunks if c.strip()]
