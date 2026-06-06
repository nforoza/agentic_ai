from fastapi.testclient import TestClient
from mcp_server.server import app


def make_client(monkeypatch):
    monkeypatch.setenv("MCP_API_KEY", "test-key")
    return TestClient(app)


def test_read_root(monkeypatch):
    client = make_client(monkeypatch)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Running MCP Server"}


def test_tool_calls_requires_api_key(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post(
        "/tool_calls",
        json={"tool_name": "get_weather", "inputs": {"city": "Madrid"}},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated"


def test_tool_calls_rejects_bad_api_key(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post(
        "/tool_calls",
        headers={"X-API-Key": "wrong-key"},
        json={"tool_name": "get_weather", "inputs": {"city": "Madrid"}},
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "Forbidden"


def test_tool_calls_unknown_tool(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post(
        "/tool_calls",
        headers={"X-API-Key": "test-key"},
        json={"tool_name": "nope_tool", "inputs": {}},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Tool not found"


def test_tool_calls_get_weather_success(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post(
        "/tool_calls",
        headers={"X-API-Key": "test-key"},
        json={"tool_name": "get_weather", "inputs": {"city": "Madrid"}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tool_name"] == "get_weather"
    assert body["result"] == "Weather in Madrid is sunny"
    assert body["error"] is None


def test_tool_calls_calculate_type_error(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post(
        "/tool_calls",
        headers={"X-API-Key": "test-key"},
        json={"tool_name": "calculate", "inputs": {}},
    )
    assert response.status_code == 422
