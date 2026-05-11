"""Fixtures compartilhadas para os testes.

Os serviços reais (OpenAI e Qdrant) são substituídos por mocks,
garantindo testes rápidos e sem dependência de credenciais externas.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from src.core.config import Settings
from src.main import app
from src.core.dependencies import get_chat_service, get_qdrant_service, get_llm_service
from src.services.chat_service import ChatService
from src.services.llm_service import LLMService
from src.services.qdrant_service import QdrantService


@pytest.fixture
def mock_settings() -> Settings:
    return Settings(
        openai_api_key="test-key",
        qdrant_endpoint="http://localhost:6333",
        llm_chat_model="gpt-4o-mini",
        llm_embedding_model="text-embedding-3-small",
    )


@pytest.fixture
def mock_llm() -> LLMService:
    llm = MagicMock(spec=LLMService)
    llm.call_llm.return_value = "Resposta mock do LLM."
    llm.get_embedding.return_value = [0.1] * 1536
    return llm


@pytest.fixture
def mock_qdrant() -> QdrantService:
    qdrant = MagicMock(spec=QdrantService)
    qdrant.list_collections.return_value = ["docs"]
    qdrant.collection_exists.return_value = True
    qdrant.search.return_value = [
        {
            "id": "abc",
            "score": 0.95,
            "payload": {"text": "Conteúdo relevante.", "source": "doc.pdf", "page": 1},
        }
    ]
    return qdrant


@pytest.fixture
def mock_chat_service(mock_llm: LLMService, mock_qdrant: QdrantService) -> ChatService:
    return ChatService(llm_service=mock_llm, qdrant_service=mock_qdrant)


@pytest.fixture
def client(mock_llm: LLMService, mock_qdrant: QdrantService, mock_chat_service: ChatService) -> TestClient:
    """TestClient com dependências substituídas por mocks."""
    app.dependency_overrides[get_llm_service] = lambda: mock_llm
    app.dependency_overrides[get_qdrant_service] = lambda: mock_qdrant
    app.dependency_overrides[get_chat_service] = lambda: mock_chat_service
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
