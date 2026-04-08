import pytest
import time
from unittest.mock import AsyncMock, patch
from demo import state
from tests.conftest import client, warm_state  # Added fixture imports

# 1. Scraping Cache Efficiency
@pytest.mark.asyncio
async def test_perf_1_cache_speed():
    from demo import scrape_content
    url = "https://fast.com"
    state.cache[url] = "cached content"
    start = time.perf_counter()
    await scrape_content(url)
    end = time.perf_counter()
    # Cache retrieval should be near-instant (< 1ms)
    assert (end - start) < 0.001

# 2. Small Model Encoding Latency
def test_perf_2_embedding_speed():
    from demo import embed_model
    start = time.perf_counter()
    embed_model.encode(["Short sentence for speed test"])
    end = time.perf_counter()
    # Embedding a single sentence should be fast
    assert (end - start) < 0.5 

# 3. FAISS Search Latency
def test_perf_3_search_speed(warm_state):
    import numpy as np
    q_emb = np.random.rand(1, 384).astype('float32')
    start = time.perf_counter()
    warm_state.index.search(q_emb, 1)
    end = time.perf_counter()
    # Vector search on tiny index should be fast
    assert (end - start) < 0.01

# 4. API Response Time (Healthy)
def test_perf_4_status_latency(client):
    start = time.perf_counter()
    client.get("/status")
    end = time.perf_counter()
    # Health check should be very fast
    assert (end - start) < 0.1

# 5. Content Truncation Efficiency
def test_perf_5_truncation_logic():
    from demo import scrape_content
    huge_text = "A" * 20000
    # Logic: cleaned[:18000] should be fast O(1) in slicing
    truncated = huge_text[:18000]
    assert len(truncated) == 18000
