import requests
from bs4 import BeautifulSoup
import numpy as np
import faiss
import urllib3
import os
import re
import fitz
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from fastapi import FastAPI
from pydantic import BaseModel

urllib3.disable_warnings()

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL = "meta-llama/llama-3.1-8b-instruct"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SITEMAP_URL = "https://www.bdu.ac.in/sitemap.xml"

print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

page_cache = {}

# ----------------------------
# FastAPI Setup
# ----------------------------

app = FastAPI()

class Query(BaseModel):
    question: str

urls = None
url_index = None


# ------------------------------------------------
# Clean Text
# ------------------------------------------------

def clean_text(text):

    remove_patterns = [
        "Skip to content",
        "Screen Reader Access",
        "A+ A A-",
        "Search",
        "Contact",
        "Downloads",
        "Online Payment",
        "Alumni"
    ]

    for p in remove_patterns:
        text = text.replace(p, "")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ------------------------------------------------
# Load Sitemap
# ------------------------------------------------

def load_sitemap():

    print("Loading sitemap...")

    r = requests.get(SITEMAP_URL, verify=False)

    soup = BeautifulSoup(r.text, "xml")

    urls = [loc.text.strip() for loc in soup.find_all("loc")]

    urls = list(set(urls))

    print("Total URLs:", len(urls))

    return urls


# ------------------------------------------------
# Detect Query Intent
# ------------------------------------------------

def detect_intent(question):

    q = question.lower()

    if "vision" in q or "mission" in q:
        return "about"

    if "hod" in q or "faculty" in q:
        return "faculty"

    if "course" in q or "programme" in q:
        return "programmes"

    if "hostel" in q:
        return "hostel"

    if "fee" in q:
        return "fees"

    return "general"


# ------------------------------------------------
# URL Priority
# ------------------------------------------------

def priority_score(url, intent):

    score = 0

    important = [
        "about-the-university",
        "vision",
        "mission",
        "faculty",
        "programmes",
        "departments",
        "hostel"
    ]

    for word in important:
        if word in url.lower():
            score += 5

    if intent in url.lower():
        score += 6

    bad = ["archive", "misc", "erstwhile", "events"]

    for word in bad:
        if word in url.lower():
            score -= 5

    return score


# ------------------------------------------------
# Build URL Vector Index
# ------------------------------------------------

def build_url_index(urls):

    print("Embedding sitemap URLs...")

    embeddings = embed_model.encode(urls)

    embeddings = np.array(embeddings)

    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)

    index.add(embeddings)

    return index


# ------------------------------------------------
# Rank URLs
# ------------------------------------------------

def rank_urls(question, urls, index):

    intent = detect_intent(question)

    q_emb = embed_model.encode([question])

    distances, indices = index.search(np.array(q_emb), 20)

    candidates = [urls[i] for i in indices[0]]

    ranked = []

    for url in candidates:

        score = priority_score(url, intent)

        if any(word in url.lower() for word in question.split()):
            score += 2

        ranked.append((url, score))

    ranked.sort(key=lambda x: x[1], reverse=True)

    return [r[0] for r in ranked[:8]]


# ------------------------------------------------
# Scrape Page (HTML only)
# ------------------------------------------------

def scrape_page(url):

    if url in page_cache:
        return page_cache[url]

    print("Scraping:", url)

    try:

        r = requests.get(url, timeout=20, verify=False)

        soup = BeautifulSoup(r.text, "html.parser")

        for tag in soup(["script","style","nav","header","footer"]):
            tag.decompose()

        elements = soup.find_all(["p","li","td","th","h1","h2","h3"])

        text = "\n".join(e.get_text(strip=True) for e in elements)

        text = clean_text(text)

        page_cache[url] = text

        return text

    except:

        return ""


# ------------------------------------------------
# Read Local Fees PDF
# ------------------------------------------------

def read_fees_pdf():

    try:

        doc = fitz.open("fees.pdf")

        text = ""

        for page in doc:
            text += page.get_text()

        return text

    except:

        return ""


# ------------------------------------------------
# Chunk Text
# ------------------------------------------------

def chunk_text(text, size=800, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + size

        chunk = text[start:end]

        chunks.append(chunk)

        start += size - overlap

    return chunks


# ------------------------------------------------
# Hybrid Retrieval
# ------------------------------------------------

def hybrid_retrieve(question, chunks):

    tokenized = [c.lower().split() for c in chunks]

    bm25 = BM25Okapi(tokenized)

    bm25_scores = bm25.get_scores(question.lower().split())

    embeddings = embed_model.encode(chunks)

    embeddings = np.array(embeddings)

    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)

    index.add(embeddings)

    q_emb = embed_model.encode([question])

    distances, indices = index.search(np.array(q_emb), 10)

    embed_top = indices[0]

    candidates = list(set(list(embed_top) + list(np.argsort(bm25_scores)[::-1][:10])))

    ranked = []

    for idx in candidates:

        chunk = chunks[idx]

        score = bm25_scores[idx]

        boost = 0

        for w in ["head","hod","professor","faculty","department"]:
            if w in chunk.lower():
                boost += 3

        ranked.append((idx, score + boost))

    ranked = sorted(ranked, key=lambda x: x[1], reverse=True)

    best = [chunks[i[0]] for i in ranked[:6]]

    return "\n\n".join(best)[:9000]


# ------------------------------------------------
# Ask LLM
# ------------------------------------------------

def ask_llm(context, question):

    prompt = f"""
You answer questions about Bharathidasan University.

Use ONLY the context below.

If information exists, extract it exactly.

Context:
{context}

Question:
{question}

Answer:
"""

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2
    }

    r = requests.post(
        OPENROUTER_URL,
        headers=headers,
        json=payload,
        timeout=60
    )

    result = r.json()

    return result["choices"][0]["message"]["content"]


# ------------------------------------------------
# FastAPI Startup
# ------------------------------------------------

@app.on_event("startup")
def startup():

    global urls
    global url_index

    urls = load_sitemap()

    url_index = build_url_index(urls)


# ------------------------------------------------
# FastAPI Endpoint
# ------------------------------------------------

@app.post("/chat")
def chat(q: Query):

    question = q.question

    if "fee" in question.lower():

        pdf_text = read_fees_pdf()

        chunks = chunk_text(pdf_text)

        context = hybrid_retrieve(question, chunks)

    else:

        relevant_urls = rank_urls(question, urls, url_index)

        texts = []

        for url in relevant_urls:
            texts.append(scrape_page(url))

        combined_text = "\n".join(texts)

        chunks = chunk_text(combined_text)

        context = hybrid_retrieve(question, chunks)

    answer = ask_llm(context, question)

    return {
        "question": question,
        "answer": answer
    }


# ------------------------------------------------
# CLI Mode
# ------------------------------------------------

def main():

    global urls
    global url_index

    urls = load_sitemap()

    url_index = build_url_index(urls)

    while True:

        question = input("\nAsk question (exit to quit): ")

        if question.lower() == "exit":
            break

        if "fee" in question.lower():

            print("\nUsing local fees.pdf")

            pdf_text = read_fees_pdf()

            chunks = chunk_text(pdf_text)

            context = hybrid_retrieve(question, chunks)

        else:

            relevant_urls = rank_urls(question, urls, url_index)

            print("\nRelevant pages:\n")

            for u in relevant_urls:
                print(u)

            texts = []

            for url in relevant_urls:
                texts.append(scrape_page(url))

            combined_text = "\n".join(texts)

            chunks = chunk_text(combined_text)

            print("\nChunks:", len(chunks))

            context = hybrid_retrieve(question, chunks)

        print("\nContext preview:\n")
        print(context[:800])

        answer = ask_llm(context, question)

        print("\nAnswer:\n")
        print(answer)


if __name__ == "__main__":
    main()