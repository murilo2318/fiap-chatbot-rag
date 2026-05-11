# FIAP AI Chatbot — Back-end

API em **FastAPI** que expõe um fluxo RAG (*Retrieval-Augmented Generation*) conectando:
- **OpenAI** (GPT-4o-mini + text-embedding-3-small)
- **Qdrant** (banco de dados vetorial)

---

## Pré-requisitos

| Ferramenta | Versão mínima |
|-----------|--------------|
| Python | 3.11 |
| Docker + Docker Compose | qualquer versão recente |
| Conta OpenAI | — |

---

## Configuração

### 1. Variáveis de ambiente

```bash
cd back-end
cp .env.example .env
```

Edite o `.env` e preencha ao menos:

```env
OPENAI_API_KEY=sk-...
QDRANT_ENDPOINT=http://localhost:6333   # local (Docker) ou URL do Qdrant Cloud
```

Veja `.env.example` para todas as opções disponíveis.

---

## Execução

### Opção A — Docker Compose (recomendado)

Sobe o **Qdrant** e o **back-end** juntos:

```bash
cd back-end
docker compose up --build
```

A API estará disponível em `http://localhost:8000`.

### Opção B — Ambiente local

```bash
cd back-end

# Criar e ativar ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# Instalar dependências
pip install -r requirements.txt

# Subir Qdrant localmente (requer Docker)
docker run -d -p 6333:6333 qdrant/qdrant:v1.12.1

# Iniciar a API
uvicorn src.main:app --reload --port 8000
```

### Opção C — Qdrant Cloud

1. Crie um cluster gratuito em [cloud.qdrant.io](https://cloud.qdrant.io)
2. Copie o endpoint e a API key para o `.env`:

```env
QDRANT_ENDPOINT=https://<cluster-id>.us-east4-0.gcp.cloud.qdrant.io:6333
QDRANT_API_KEY=<sua-api-key>
```

---

## Endpoints

### `GET /health`
Verifica se a API está no ar.

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

---

### `GET /collections`
Lista todas as coleções existentes no Qdrant.

```bash
curl http://localhost:8000/collections
# {"collections": ["minha-colecao"]}
```

---

### `POST /collections`
Cria uma nova coleção.

```bash
curl -X POST http://localhost:8000/collections \
  -H "Content-Type: application/json" \
  -d '{"name": "minha-colecao"}'
# {"collections": ["minha-colecao"]}
```

| Campo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `name` | string | — | Nome da coleção (letras, números, `-`, `_`) |
| `vector_size` | int | 1536 | Dimensão dos embeddings |

---

### `POST /collections/{name}/documents`
Faz upload e indexação de um documento (`.txt`, `.md` ou `.pdf`).

```bash
curl -X POST http://localhost:8000/collections/minha-colecao/documents \
  -F "file=@documento.pdf"
# {"collection": "minha-colecao", "chunks": 42}
```

---

### `POST /chat`
Gera uma resposta conversacional. Sem `collection`, usa o LLM diretamente.
Com `collection`, ativa o fluxo RAG.

**Modo direto:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "O que é RAG?"}'
# {"response": "RAG é uma técnica que combina recuperação ..."}
```

**Modo RAG:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Quais são os requisitos do projeto?",
    "collection": "minha-colecao",
    "history": [
      {"role": "user", "content": "Olá"},
      {"role": "assistant", "content": "Olá! Como posso ajudar?"}
    ]
  }'
```

---

## Testes

```bash
cd back-end
pip install -r requirements.txt
pytest tests/ -v
```

Os testes **não requerem** chaves de API reais — todos os serviços externos são mockados.

---

## Estrutura do projeto

```
back-end/
├── src/
│   ├── main.py                   # Entrypoint FastAPI + handlers de exceção
│   ├── core/
│   │   ├── config.py             # Settings centralizadas (pydantic-settings)
│   │   ├── dependencies.py       # Fábricas de DI para FastAPI
│   │   └── logging.py            # Logging estruturado JSON
│   ├── models/
│   │   ├── chat.py               # Schemas Pydantic para /chat
│   │   └── collection.py         # Schemas Pydantic para /collections
│   ├── routes/
│   │   ├── chat.py               # Rota POST /chat
│   │   └── collections.py        # Rotas GET|POST /collections e upload
│   └── services/
│       ├── llm_service.py        # Integração OpenAI (chat + embeddings)
│       ├── qdrant_service.py     # Integração Qdrant + chunking semântico
│       └── chat_service.py       # Orquestrador RAG
├── tests/
│   ├── conftest.py               # Fixtures e mocks compartilhados
│   ├── test_chat_route.py        # Testes de integração da rota /chat
│   └── test_chat_service.py      # Testes unitários do ChatService e chunking
├── .env.example                  # Template de variáveis de ambiente
├── Dockerfile                    # Imagem Docker do back-end
├── docker-compose.yml            # Orquestra back-end + Qdrant
└── requirements.txt
```
