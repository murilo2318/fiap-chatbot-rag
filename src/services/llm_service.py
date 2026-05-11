"""Serviço de LLM — integração com OpenAI GPT-4o-mini e text-embedding-3-small.

Encapsula toda comunicação com a API da OpenAI. Para trocar de provedor,
basta criar outra classe com os mesmos métodos públicos (call_llm / get_embedding)
e atualizar a fábrica em core/dependencies.py.
"""

import logging

from openai import APIError, OpenAI

from src.core.config import Settings

logger = logging.getLogger(__name__)


class LLMService:
    """Wrapper sobre a API OpenAI para geração de texto e embeddings."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY não configurada. Defina no arquivo .env."
            )
        self._settings = settings
        self._client = OpenAI(api_key=settings.openai_api_key)
        logger.info(
            "LLMService inicializado",
            extra={
                "chat_model": settings.llm_chat_model,
                "embedding_model": settings.llm_embedding_model,
            },
        )

    def call_llm(
        self,
        prompt: str,
        system: str | None = None,
        history: list[dict] | None = None,
        temperature: float | None = None,
    ) -> str:
        """Gera uma resposta conversacional com suporte a histórico e system prompt.

        Args:
            prompt: Mensagem do usuário.
            system: Instrução de sistema que define o comportamento do modelo.
            history: Turnos anteriores da conversa [{"role": ..., "content": ...}].
            temperature: Criatividade (0 = determinístico, 1 = criativo).

        Returns:
            Texto gerado pelo modelo.
        """
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        try:
            completion = self._client.chat.completions.create(
                model=self._settings.llm_chat_model,
                messages=messages,
                temperature=(
                    temperature
                    if temperature is not None
                    else self._settings.llm_temperature
                ),
            )
            text = completion.choices[0].message.content or ""
            logger.debug(
                "Resposta LLM gerada",
                extra={
                    "tokens_total": (
                        completion.usage.total_tokens if completion.usage else None
                    )
                },
            )
            return text
        except APIError as exc:
            logger.error("Erro na API OpenAI (chat)", extra={"error": str(exc)})
            raise

    def get_embedding(self, text: str) -> list[float]:
        """Gera embedding de 1536 dimensões (text-embedding-3-small).

        Args:
            text: Texto a ser vetorizado.

        Returns:
            Lista de floats representando o vetor semântico.
        """
        try:
            result = self._client.embeddings.create(
                model=self._settings.llm_embedding_model,
                input=text,
            )
            return result.data[0].embedding
        except APIError as exc:
            logger.error("Erro na API OpenAI (embedding)", extra={"error": str(exc)})
            raise
