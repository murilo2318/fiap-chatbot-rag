"""Testes da rota POST /chat."""

from fastapi.testclient import TestClient


def test_chat_sem_colecao(client: TestClient) -> None:
    """Modo direto: sem coleção, resposta simples do LLM."""
    res = client.post("/chat", json={"message": "Olá!"})
    assert res.status_code == 200
    body = res.json()
    assert "response" in body
    assert isinstance(body["response"], str)
    assert len(body["response"]) > 0


def test_chat_com_colecao(client: TestClient) -> None:
    """Modo RAG: com coleção, deve consultar o banco vetorial."""
    res = client.post(
        "/chat",
        json={"message": "O que diz o documento?", "collection": "docs"},
    )
    assert res.status_code == 200
    assert "response" in res.json()


def test_chat_com_historico(client: TestClient) -> None:
    """Histórico é aceito sem erros."""
    res = client.post(
        "/chat",
        json={
            "message": "E depois disso?",
            "history": [
                {"role": "user", "content": "Explique RAG."},
                {"role": "assistant", "content": "RAG combina busca e geração."},
            ],
        },
    )
    assert res.status_code == 200


def test_chat_mensagem_vazia(client: TestClient) -> None:
    """Mensagem vazia deve ser rejeitada pela validação Pydantic (422)."""
    res = client.post("/chat", json={"message": ""})
    assert res.status_code == 422


def test_health(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
