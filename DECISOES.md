# Decisões Técnicas — FIAP AI Chatbot Back-end

**Disciplina:** Generative AI Advanced Net — Turma 2TIAPF 2026  
**Aluno:** Murilo  

---

## 1. Banco de Dados Vetorial — Qdrant

**Escolha:** Qdrant (mantido do projeto base).

**Justificativa:** O Qdrant oferece busca por similaridade de cosseno nativa, suporte a metadados arbitrários por ponto (essencial para armazenar `source`, `page` e `chunk_index` no fluxo RAG), e pode ser executado localmente via Docker sem custo. A versão Cloud disponibiliza cluster gratuito, tornando a entrega reproduzível em qualquer ambiente. A manutenção do Qdrant evita reescrita desnecessária do `qdrant_service.py` e preserva o contrato de endpoints consumidos pelo front-end.

---

## 2. Modelo de Linguagem — OpenAI GPT-4o-mini

**Escolha:** `gpt-4o-mini` para geração de texto e `text-embedding-3-small` para embeddings (1536 dimensões).

**Justificativa:** O GPT-4o-mini oferece qualidade de raciocínio adequada para um assistente educacional a custo significativamente menor que o GPT-4o completo. O modelo `text-embedding-3-small` gera vetores de 1536 dimensões compatíveis com a coleção Qdrant padrão do projeto base, eliminando necessidade de migração de dados. Ambos os modelos são configuráveis via variáveis de ambiente (`LLM_CHAT_MODEL`, `LLM_EMBEDDING_MODEL`), permitindo trocar para outro provedor sem alterar o código de negócio.

---

## 3. Melhorias de Design Implementadas

### M1 — Separação de responsabilidades e injeção de dependências
`src/core/config.py` centraliza todas as configurações via `pydantic-settings`, eliminando strings hardcoded espalhadas pelo código. `src/core/dependencies.py` declara fábricas singleton para `LLMService`, `QdrantService` e `ChatService`, usadas via `Depends()` nas rotas. Isso permite substituição trivial por mocks em testes (`app.dependency_overrides`) e respeita o princípio de inversão de dependência: as rotas dependem de abstrações, não de implementações concretas.

### M2 — Tratamento de erros e logging estruturado
`src/core/logging.py` configura um `JSONFormatter` que emite cada linha de log como objeto JSON válido (com `timestamp`, `level`, `logger` e `message`), facilitando ingestão por ferramentas de observabilidade (Datadog, Loki, CloudWatch). `src/main.py` registra handlers globais para `RuntimeError`, `openai.APIError` e `Exception` genérica, garantindo que erros internos retornem JSON padronizado ao cliente sem expor stack traces.

### M3 — Chunking por fronteira de sentença e metadados enriquecidos
O método `QdrantService._chunk_text()` foi reescrito para dividir o texto em sentenças (usando `re.split` em pontuação e parágrafos) antes de construir os chunks, em vez de cortar por contagem de caracteres. Isso reduz contexto partido no meio de frases, melhorando a coerência semântica dos trechos recuperados. Metadados enriquecidos (`total_chunks`, `char_count`, `total_pages`) são persistidos em cada ponto do Qdrant, permitindo citações mais completas nas respostas do assistente.

### M4 — Empacotamento com Docker e Docker Compose
`Dockerfile` empacota o back-end em imagem Python 3.11-slim com healthcheck integrado. `docker-compose.yml` orquestra o back-end e o Qdrant em rede interna, com volume persistente para os dados vetoriais e `depends_on` com verificação de saúde do Qdrant antes de iniciar a API. O comando de execução é reduzido a `docker compose up --build`.
