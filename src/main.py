"""Entrypoint da API — FastAPI com handlers globais de exceção e logging JSON.

Melhorias aplicadas neste arquivo:
- M2: Logging estruturado configurado na inicialização da aplicação.
- M2: Handlers globais para RuntimeError e Exception não tratadas, evitando
  stack traces expostos ao cliente e garantindo respostas JSON padronizadas.
- M1: CORS configurado via Settings (não mais hardcoded como allow_origins=["*"]).
"""

import logging

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import APIError

load_dotenv()

from src.core.config import get_settings
from src.core.logging import setup_logging
from src.routes.chat import router as chat_router
from src.routes.collections import router as collections_router

settings = get_settings()
setup_logging(settings.log_level)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="FIAP AI Chatbot API",
    version="1.0.0",
    description="Back-end RAG com FastAPI, OpenAI e Qdrant.",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
origins = (
    [o.strip() for o in settings.allowed_origins.split(",")]
    if settings.allowed_origins != "*"
    else ["*"]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Rotas ─────────────────────────────────────────────────────────────────────
app.include_router(chat_router)
app.include_router(collections_router)


# ── Handlers globais de exceção (M2) ─────────────────────────────────────────

@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError) -> JSONResponse:
    """Captura RuntimeError (ex.: credenciais ausentes) e retorna 503 limpo."""
    logger.error(
        "RuntimeError não tratada",
        extra={"path": request.url.path, "error": str(exc)},
    )
    return JSONResponse(
        status_code=503,
        content={"detail": "Serviço indisponível. Verifique as configurações do servidor."},
    )


@app.exception_handler(APIError)
async def openai_error_handler(request: Request, exc: APIError) -> JSONResponse:
    """Captura erros da API OpenAI e retorna 502 com mensagem amigável."""
    logger.error(
        "Erro na API OpenAI",
        extra={"path": request.url.path, "status_code": exc.status_code, "error": str(exc)},
    )
    return JSONResponse(
        status_code=502,
        content={"detail": "Erro ao comunicar com o modelo de linguagem. Tente novamente."},
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Captura qualquer exceção não prevista — evita expor stack trace ao cliente."""
    logger.exception(
        "Exceção não tratada",
        extra={"path": request.url.path},
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Erro interno do servidor."},
    )


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["infra"])
def health() -> dict:
    return {"status": "ok"}
