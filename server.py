import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_cohere import CohereEmbeddings

# Load variables from .env into os.environ immediately
load_dotenv()

app = FastAPI(title="Dense Semantic Search Engine (Cohere v3 + FAISS)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATASET_PATH = "scientific_dataset.txt"
INDEX_CACHE_PATH = "dense_cohere.index"
PASSAGES_CACHE_PATH = "passages.pkl"

embeddings_model: CohereEmbeddings = None
faiss_index: faiss.IndexFlatIP = None
passages: list[str] = []


class SearchRequest(BaseModel):
    message: str
    top_k: int = 5


def load_or_build_index():
    global embeddings_model, faiss_index, passages

    if not os.getenv("COHERE_API_KEY"):
        raise RuntimeError("COHERE_API_KEY not found. Make sure it is set in your .env file.")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset file '{DATASET_PATH}' not found.")

    embeddings_model = CohereEmbeddings(model="embed-english-v3.0")

    dataset_mtime = os.path.getmtime(DATASET_PATH)
    cache_exists = os.path.exists(INDEX_CACHE_PATH) and os.path.exists(PASSAGES_CACHE_PATH)

    if cache_exists and os.path.getmtime(INDEX_CACHE_PATH) >= dataset_mtime:
        faiss_index = faiss.read_index(INDEX_CACHE_PATH)
        with open(PASSAGES_CACHE_PATH, "rb") as f:
            passages = pickle.load(f)
        print(f"Loaded {len(passages)} Cohere vectors instantly from cache.")
        return

    print("Embedding dataset via Cohere API...")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        passages = [line.strip() for line in f if line.strip()]

    doc_vectors = np.array(
        embeddings_model.embed_documents(passages),
        dtype="float32"
    )
    faiss.normalize_L2(doc_vectors)

    dimension = doc_vectors.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(doc_vectors)

    faiss.write_index(faiss_index, INDEX_CACHE_PATH)
    with open(PASSAGES_CACHE_PATH, "wb") as f:
        pickle.dump(passages, f)

    print(f"Indexed and cached {len(passages)} passages (Dimension: {dimension}).")


@app.on_event("startup")
def startup_event():
    load_or_build_index()


@app.get("/")
def health_check():
    return {
        "status": "online",
        "engine": "Dense Semantic Search (Cohere embed-english-v3.0 + FAISS)",
        "indexed_passages": len(passages),
    }


@app.post("/search")
@app.post("/chat")
def search(request: SearchRequest):
    query = request.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    query_vector = np.array(
        [embeddings_model.embed_query(query)],
        dtype="float32"
    )
    faiss.normalize_L2(query_vector)

    k = min(request.top_k, len(passages))
    scores, indices = faiss_index.search(query_vector, k)

    results = [
        {"passage": passages[idx], "score": round(float(score), 4)}
        for score, idx in zip(scores[0], indices[0])
        if idx != -1
    ]

    return {"query": query, "results": results}  