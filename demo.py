import os
import re
import httpx
import asyncio
import numpy as np
import faiss
import urllib3
from typing import List, Dict
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from bs4 import BeautifulSoup, Comment
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

# ------------------------------------------------
# Initialization & Setup
# ------------------------------------------------
load_dotenv()
urllib3.disable_warnings()

app = FastAPI(
    title="BDU Academic Assistant API",
    description="AI-powered RAG server for Bharathidasan University information.",
    version="2.0.0"
)

# API Clients
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables.")

client = Groq(api_key=GROQ_API_KEY)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Configuration
MODEL = "llama-3.3-70b-versatile" 
SITEMAP_URL = "https://www.bdu.ac.in/sitemap.xml"
ARCHIVE_EXCLUSIONS = ["archive", "old", "previous", "test-", "backup", "/2020/", "/2021/", "/2022/"]

# ------------------------------------------------
# Global State Management
# ------------------------------------------------
class BDUState:
    def __init__(self):
        self.index: faiss.IndexFlatL2 = None
        self.urls: List[str] = []
        self.cache: Dict[str, str] = {}
        self.last_updated: str = "Never"
        self.is_indexing: bool = False

state = BDUState()

# ------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    timestamp: str

class StatusResponse(BaseModel):
    urls_indexed: int
    last_updated: str
    is_indexing: bool

# ------------------------------------------------
# Core Logic: Scraping & Indexing
# ------------------------------------------------

async def sync_university_data():
    """Background task to crawl sitemap and rebuild FAISS index."""
    if state.is_indexing:
        return
    
    state.is_indexing = True
    print(f"[{datetime.now()}] Starting Sitemap Sync...")
    
    try:
        async with httpx.AsyncClient(verify=False, timeout=20.0) as http_client:
            resp = await http_client.get(SITEMAP_URL)
            raw_urls = list(set(re.findall(r'<loc>(.*?)</loc>', resp.text)))
            
            # Filter URLs
            valid_urls = [
                u for u in raw_urls 
                if not any(ex in u.lower() for ex in ARCHIVE_EXCLUSIONS)
            ]
            
            if not valid_urls:
                print("No valid URLs found to index.")
                return

            # Build FAISS Index
            embeddings = embed_model.encode(valid_urls)
            idx = faiss.IndexFlatL2(embeddings.shape[1])
            idx.add(np.array(embeddings).astype('float32'))
            
            # Update Global State
            state.index = idx
            state.urls = valid_urls
            state.last_updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"✅ Index updated with {len(valid_urls)} URLs.")
            
    except Exception as e:
        print(f"❌ Indexing Error: {e}")
    finally:
        state.is_indexing = False

async def scrape_content(url: str) -> str:
    """Fetches and cleans page content for LLM consumption."""
    if url in state.cache:
        return state.cache[url]

    async with httpx.AsyncClient(verify=False, timeout=12.0) as http_client:
        try:
            headers = {"User-Agent": "BDU-Academic-Bot/2.0"}
            resp = await http_client.get(url, headers=headers)
            soup = BeautifulSoup(resp.text, "html.parser")

            # Strip junk
            for tag in soup(["script", "style", "nav", "footer", "header", "form", "button"]):
                tag.decompose()
            for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
                comment.extract()

            container = soup.find("main") or soup.find("article") or soup.find("body")
            if not container:
                return ""

            # Extract structured text
            lines = []
            for element in container.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
                text = element.get_text(separator=" ", strip=True)
                if text: lines.append(text)

            cleaned = "\n".join(lines)[:18000] # Token safety limit
            state.cache[url] = cleaned
            return cleaned
        except Exception:
            return ""

# ------------------------------------------------
# API Endpoints
# ------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """Build the index immediately when the server starts."""
    await sync_university_data()

@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Check the health and freshness of the search engine."""
    return {
        "urls_indexed": len(state.urls),
        "last_updated": state.last_updated,
        "is_indexing": state.is_indexing
    }

@app.post("/refresh")
async def trigger_refresh(background_tasks: BackgroundTasks):
    """Manually trigger a re-index of the university site."""
    background_tasks.add_task(sync_university_data)
    return {"message": "Re-indexing started in background."}

@app.post("/ask", response_model=QueryResponse)
async def ask_bdu(request: QueryRequest):
    """Main RAG endpoint for answering academic questions."""
    if not state.index:
        raise HTTPException(status_code=503, detail="Search engine is still warming up.")

    # 1. Retrieval (Semantic search for relevant URLs)
    q_emb = embed_model.encode([request.question.lower()])
    distances, indices = state.index.search(np.array(q_emb).astype('float32'), 4)
    
    target_urls = [state.urls[i] for i in indices[0] if i != -1]

    # 2. Async Scraping (Parallel fetching of content)
    tasks = [scrape_content(url) for url in target_urls]
    page_contents = await asyncio.gather(*tasks)

    context_str = ""
    active_sources = []
    for url, content in zip(target_urls, page_contents):
        if content:
            context_str += f"--- SOURCE: {url} ---\n{content}\n\n"
            active_sources.append(url)

    if not context_str:
        return {
            "answer": "I do not have this record in the current live directory.",
            "sources": [],
            "timestamp": datetime.now().isoformat()
        }

    # 3. LLM Synthesis
    prompt = f"""
    PERSONA: You are the official BDU (Bharathidasan University) Academic Assistant.
    TASK: Answer the user's question precisely using the provided context.
    
    RULES:
    1. Only use the provided context.
    2. Format faculty details, syllabus, or administrative roles in Markdown tables.
    3. If details are missing, state: "Information not found in current live directory."
    4. Current Date: March 2026.

    CONTEXT:
    {context_str}

    QUESTION: {request.question}
    ANSWER:
    """

    try:
        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=MODEL,
            temperature=0.0
        )
        
        return {
            "answer": completion.choices[0].message.content,
            "sources": active_sources,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM synthesis failed: {str(e)}")


# ------------------------------------------------
# Execution
# ------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    # Change port or host as needed
    uvicorn.run(app, host="0.0.0.0", port=8000)