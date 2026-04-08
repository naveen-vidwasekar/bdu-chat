import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from tests.conftest import client, warm_state

# 1. Functional: Sitemap finding
@pytest.mark.asyncio
async def test_func_1_sitemap_discovery():
    from demo import sync_university_data, state
    sitemap = '<?xml version="1.0"?><urlset><url><loc>https://bdu.ac.in/departments</loc></url></urlset>'
    mock_resp = MagicMock()
    mock_resp.text = sitemap
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_resp)
    
    with patch("demo.httpx.AsyncClient", return_value=mock_client):
        await sync_university_data()
    assert "https://bdu.ac.in/departments" in state.urls

# 2. Functional: Content cleaning for user
@pytest.mark.asyncio
async def test_func_2_clean_user_content():
    from demo import scrape_content
    html = "<html><body><header>Nav</header><main><h1>BDU Info</h1></main><footer>Footer</footer></body></html>"
    mock_resp = MagicMock()
    mock_resp.text = html
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_resp)
    
    with patch("demo.httpx.AsyncClient", return_value=mock_client):
        res = await scrape_content("https://test.com")
    assert "BDU Info" in res
    assert "Nav" not in res # Verify header was removed

# 3. Functional: Source attribution
def test_func_3_source_attribution(client, warm_state):
    # Functional requirement: Assistant must list sources used
    with patch("demo.scrape_content", new_callable=AsyncMock, return_value="Dept of Physics info"):
        resp = client.post("/ask", json={"question": "physics"})
    data = resp.json()
    assert len(data["sources"]) > 0
    assert "bdu.ac.in" in data["sources"][0]

# 4. Functional: Feedback on missing information
def test_func_4_missing_info_handler(client, warm_state):
    # Functional requirement: Handle queries where no context is found
    with patch("demo.scrape_content", new_callable=AsyncMock, return_value=""):
        resp = client.post("/ask", json={"question": "unknown topic"})
    assert "do not have this record" in resp.json()["answer"].lower()

# 5. Functional: System status updates
def test_func_5_status_updates(client, warm_state):
    # Functional requirement: User can see index freshness
    resp = client.get("/status")
    data = resp.json()
    assert data["urls_indexed"] > 0
    assert data["is_indexing"] is False
