import pytest
from unittest.mock import patch, AsyncMock
from tests.conftest import client, warm_state

# 1. Status endpoint response
def test_int_1_status_ok(client):
    assert client.get("/status").status_code == 200

# 2. Status data consistency
def test_int_2_status_data(client):
    data = client.get("/status").json()
    assert "last_updated" in data

# 3. Refresh endpoint response
def test_int_3_refresh_ok(client):
    with patch("demo.sync_university_data", new_callable=AsyncMock):
        assert client.post("/refresh").status_code == 200

# 4. Ask endpoint validation
def test_int_4_ask_no_body(client):
    assert client.post("/ask").status_code == 422

# 5. Full RAG Pipe Flow
def test_int_5_ask_pipeline(client, warm_state):
    with patch("demo.scrape_content", new_callable=AsyncMock, return_value="Context"):
        resp = client.post("/ask", json={"question": "Test"})
    assert resp.status_code == 200
    assert "answer" in resp.json()
