import logging

from fastapi import APIRouter, Depends

from src.core.dependencies import get_chat_service
from src.models.chat import ChatRequest, ChatResponse
from src.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Gera uma resposta conversacional, com ou sem RAG.

    Quando `collection` é fornecida, o back-end recupera trechos relevantes
    do banco vetorial antes de gerar a resposta (fluxo RAG).
    """
    logger.info(
        "Requisição de chat recebida",
        extra={
            "collection": request.collection,
            "history_turns": len(request.history),
            "message_len": len(request.message),
        },
    )
    history = [m.model_dump() for m in request.history]
    text = service.generate_response(
        request.message,
        collection=request.collection,
        history=history,
    )
    return ChatResponse(response=text)
