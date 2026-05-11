"""Testes unitários do ChatService e do algoritmo de chunking."""

import pytest
from unittest.mock import MagicMock

from src.services.chat_service import ChatService
from src.services.llm_service import LLMService
from src.services.qdrant_service import QdrantService


@pytest.fixture
def service(mock_llm: LLMService, mock_qdrant: QdrantService) -> ChatService:
    return ChatService(
        llm_service=mock_llm,
        qdrant_service=mock_qdrant,
        rag_top_k=4,
        history_limit=5,
    )


class TestChatServiceDirectMode:
    def test_resposta_direta(self, service: ChatService, mock_llm: MagicMock) -> None:
        result = service.generate_response("Olá!")
        mock_llm.call_llm.assert_called_once()
        assert result == "Resposta mock do LLM."

    def test_mensagem_vazia_retorna_aviso(self, service: ChatService) -> None:
        result = service.generate_response("   ")
        assert "mensagem válida" in result.lower()

    def test_historico_e_truncado(self, service: ChatService, mock_llm: MagicMock) -> None:
        history = [{"role": "user", "content": f"msg {i}"} for i in range(20)]
        service.generate_response("nova mensagem", history=history)
        _, kwargs = mock_llm.call_llm.call_args
        assert len(kwargs["history"]) <= 5


class TestChatServiceRAGMode:
    def test_rag_consulta_qdrant(
        self, service: ChatService, mock_qdrant: MagicMock
    ) -> None:
        service.generate_response("O que é RAG?", collection="docs")
        mock_qdrant.search.assert_called_once_with("docs", "O que é RAG?", limit=4)

    def test_rag_sem_resultados_retorna_mensagem(
        self, service: ChatService, mock_qdrant: MagicMock
    ) -> None:
        mock_qdrant.search.return_value = []
        result = service.generate_response("Pergunta sem contexto", collection="docs")
        assert "não encontrei" in result.lower()


class TestChunking:
    def test_chunk_simples(self) -> None:
        text = "Sentença um. Sentença dois. Sentença três."
        chunks = QdrantService._chunk_text(text, chunk_size=50, overlap=10)
        assert len(chunks) >= 1
        assert all(len(c) <= 60 for c in chunks)  # tolerância pequena

    def test_chunk_preserva_conteudo(self) -> None:
        text = "A. B. C. D. E. F. G. H. I. J."
        chunks = QdrantService._chunk_text(text, chunk_size=10, overlap=3)
        reconstructed = " ".join(chunks)
        # Todo o conteúdo original deve estar presente em algum chunk
        for letter in ["A", "B", "C", "D"]:
            assert letter in reconstructed

    def test_chunk_overlap_invalido(self) -> None:
        with pytest.raises(ValueError):
            QdrantService._chunk_text("texto qualquer", chunk_size=10, overlap=15)

    def test_chunk_texto_vazio(self) -> None:
        chunks = QdrantService._chunk_text("", chunk_size=100, overlap=10)
        assert chunks == []

    def test_chunk_sentenca_muito_longa(self) -> None:
        """Sentença maior que chunk_size deve ser subdividida sem erro."""
        long_sentence = "palavra " * 200  # ~1400 chars
        chunks = QdrantService._chunk_text(long_sentence, chunk_size=100, overlap=20)
        assert len(chunks) > 1
