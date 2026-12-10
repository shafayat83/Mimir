"""
Unit and integration tests for Mimir FastAPI server endpoints.
"""

from fastapi.testclient import TestClient
import pytest

from mimir.api.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["service"] == "Mimir AI"


def test_model_status_endpoint(client):
    res = client.get("/api/model")
    assert res.status_code == 200
    data = res.json()
    assert data["model_name"] == "Mimir"
    assert data["params_million"] > 0
    assert data["d_model"] > 0


def test_plugins_list_endpoint(client):
    res = client.get("/api/plugins")
    assert res.status_code == 200
    plugins = res.json()
    assert isinstance(plugins, list)
    plugin_names = [p["name"] for p in plugins]
    assert "calculator" in plugin_names
    assert "datetime" in plugin_names
    assert "file_manager" in plugin_names
    assert "web_search" in plugin_names


def test_rag_ingest_endpoint(client):
    payload = {
        "text": "Mimir is the guardian of the well of cosmic wisdom and foresight.",
        "source_id": "norse_myth_test",
        "metadata": {"test": True},
    }
    res = client.post("/api/rag/ingest", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["chunks_indexed"] >= 1


def test_non_streaming_chat_endpoint(client):
    payload = {
        "messages": [
            {"role": "user", "content": "What is 25 * 4?"}
        ],
        "stream": False,
        "use_tools": False,
        "use_rag": False,
    }
    res = client.post("/api/chat", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "message" in data
    assert data["message"]["role"] == "assistant"
    assert len(data["message"]["content"]) > 0

