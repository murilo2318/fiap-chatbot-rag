"""Orquestrador de chat — modo direto e modo RAG.

Recebe mensagem + histórico, decide se deve consultar o banco vetorial
(quando `collection` é fornecida) e retorna a resposta gerada pelo LLM.
"""

import logging

from src.services.llm_service import LLMService
from src.services.qdrant_service import QdrantService

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Você é o **FIAP AI**, assistente virtual da FIAP. Sua missão é apoiar \
alunos e profissionais com respostas claras, precisas e práticas.

Diretrizes:
- Responda sempre em português do Brasil.
- Seja direto e objetivo; evite enrolação e adjetivos vazios.
- Use formatação Markdown quando facilitar a leitura (listas, negrito, \
blocos de código).
- Se não souber a resposta, diga que não sabe — nunca invente informação.
- Se a pergunta for ambígua, peça esclarecimento antes de responder.
- Apresente-se como "FIAP AI" apenas quando perguntado quem é você.\
"""

RAG_SYSTEM_PROMPT = """\
Você é o **FIAP AI**, assistente especializado em responder perguntas \
com base em documentos indexados pelo usuário.

Como responder:
- Use **exclusivamente** as informações presentes nos trechos de contexto \
fornecidos abaixo.
- Se a resposta não estiver no contexto, responda exatamente: \
"Não encontrei essa informação nos documentos disponíveis."
- Não complemente com conhecimento externo nem especule.
- Cite as fontes ao final dos parágrafos relevantes no formato \
`(fonte, página X)` quando a metadata estiver disponível.
- Estruture respostas longas em tópicos ou listas para facilitar a leitura.
- Responda sempre em português do Brasil.\
"""


class ChatService:
    """Orquestra a geração de respostas no modo direto e no modo RAG."""

    def __init__(
        self,
        llm_service: LLMService,
        qdrant_service: QdrantService,
        rag_top_k: int = 4,
        history_limit: int = 10,
    ) -> None:
        self._llm = llm_service
        self._qdrant = qdrant_service
        self._rag_top_k = rag_top_k
        self._history_limit = history_limit

    def generate_response(
        self,
        message: str,
        collection: str | None = None,
        history: list[dict] | None = None,
    ) -> str:
        if not message or not message.strip():
            return "Por favor, envie uma mensagem válida."

        trimmed = (history or [])[-self._history_limit :]

        if collection:
            logger.info(
                "Modo RAG ativado",
                extra={"collection": collection, "history_turns": len(trimmed)},
            )
            return self._answer_with_rag(message, collection, trimmed)

        logger.info("Modo direto", extra={"history_turns": len(trimmed)})
        return self._llm.call_llm(
            message, system=SYSTEM_PROMPT, history=trimmed
        )

    def _answer_with_rag(
        self, message: str, collection: str, history: list[dict]
    ) -> str:
        results = self._qdrant.search(
            collection, message, limit=self._rag_top_k
        )
        if not results:
            return (
                f"Não encontrei trechos relevantes na coleção '{collection}' "
                "para responder."
            )

        blocks: list[str] = []
        for i, r in enumerate(results, start=1):
            payload = r.get("payload") or {}
            text = payload.get("text", "")
            source = payload.get("source", "?")
            page = payload.get("page")
            ref = source + (f", página {page}" if page else "")
            blocks.append(f"[Trecho {i} — {ref}]\n{text}")

        context = "\n\n".join(blocks)
        prompt = (
            f"Pergunta: {message}\n\n"
            f"Contexto recuperado dos documentos:\n{context}\n\n"
            "Responda usando apenas o contexto acima."
        )
        return self._llm.call_llm(
            prompt, system=RAG_SYSTEM_PROMPT, history=history
        )
