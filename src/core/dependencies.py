"""Fábricas de dependências para injeção via FastAPI Depends.

Centralizar aqui garante que:
- Cada serviço é instanciado apenas uma vez (padrão singleton por processo).
- Testes podem substituir qualquer dependência com app.dependency_overrides.
- As rotas nunca importam serviços diretamente, respeitando a inversão de
  dependência (Dependency Inversion Principle).
"""

from fastapi import Depends

from src.core.config import Settings, get_settings
from src.services.chat_service import ChatService
from src.services.llm_service import LLMService
from src.services.qdrant_service import QdrantService

# Singletons por processo — inicializados na primeira requisição
_llm: LLMService | None = None
_qdrant: QdrantService | None = None


def get_llm_service(settings: Settings = Depends(get_settings)) -> LLMService:
    global _llm
    if _llm is None:
        _llm = LLMService(settings=settings)
    return _llm


def get_qdrant_service(
    settings: Settings = Depends(get_settings),
    llm: LLMService = Depends(get_llm_service),
) -> QdrantService:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantService(settings=settings, llm_service=llm)
    return _qdrant


def get_chat_service(
    llm: LLMService = Depends(get_llm_service),
    qdrant: QdrantService = Depends(get_qdrant_service),
) -> ChatService:
    # ChatService é leve e stateless; uma instância por requisição é adequado
    return ChatService(llm_service=llm, qdrant_service=qdrant)
