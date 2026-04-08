import pytest
from demo import BDUState, scrape_content, state
from unittest.mock import AsyncMock, patch, MagicMock

# 1. State initialization
def test_unit_1_state_init():
    s = BDUState()
    assert s.index is None

# 2. State URL storage
def test_unit_2_state_urls():
    s = BDUState()
    s.urls = ["http://test.com"]
    assert len(s.urls) == 1

# 3. Cache behavior
def test_unit_3_cache_storage():
    state.cache["test"] = "data"
    assert state.cache["test"] == "data"
    state.cache = {}

# 4. Scraping HTML cleaning
@pytest.mark.asyncio
async def test_unit_4_html_cleaning():
    mock_resp = MagicMock()
    mock_resp.text = "<html><body><main><h1>Clean Text</h1></main></body></html>"
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_resp)
    with patch("demo.httpx.AsyncClient", return_value=mock_client):
        res = await scrape_content("https://test.com")
    assert "Clean Text" in res

# 5. Archive filtering logic
def test_unit_5_exclusion_logic():
    from demo import ARCHIVE_EXCLUSIONS
    test_url = "https://bdu.ac.in/archive/test"
    assert any(ex in test_url for ex in ARCHIVE_EXCLUSIONS)
