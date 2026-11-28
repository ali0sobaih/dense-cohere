Here i created some simple projects with basic search engines, RAG, datasets normalization and some other lovely topics!

# Dense Semantic Search Engine

A lightweight, high-performance semantic search and Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Cohere Embeddings (`embed-english-v3.0`)**, and **FAISS**, paired with a modern, responsive **Tailwind CSS** frontend interface.

---

## Tech Stack & Architecture

* **Backend Framework:** FastAPI (Python)
* **Embedding Model:** Cohere `embed-english-v3.0` (`langchain-cohere`, 1024-dimensional dense vectors)
* **Vector Search Engine:** FAISS (`IndexFlatIP` with L2 normalization for exact Cosine Similarity)
* **Caching Layer:** Persistent FAISS binary index (`dense_cohere.index`) and Python `pickle` passage store (`passages.pkl`) with automated timestamp validation (`os.path.getmtime`) to skip redundant API calls on startup.
* **Environment Management:** `python-dotenv` for secure `.env` API key loading
* **Frontend:** HTML5, Tailwind CSS, JavaScript (`fetch` API) with Dark/Light mode support.

---

## Indexing & Search Pipeline

To deliver fast, conceptual semantic matching without heavy local neural model downloads, documents and queries run through a streamlined dense vector pipeline:
1. **Input-Type Aware Embedding:** Passages are embedded with `input_type="search_document"` and queries with `input_type="search_query"` via Cohere's v3 API.
2. **Float32 Conversion:** Embedding arrays are cast to `float32` for FAISS compatibility.
3. **L2 Vector Normalization:** Both document and query vectors are normalized to unit length (`faiss.normalize_L2`), making inner product search equivalent to exact Cosine Similarity.
4. **FAISS Similarity Search:** `faiss.IndexFlatIP` retrieves the top-$k$ nearest vector indices and similarity scores.
5. **Passage Mapping:** Returned FAISS row IDs are mapped back to their original text strings from `passages.pkl` and served as JSON.

---

## Getting Started Locally

### Prerequisites
* Python 3.10+
* Git
* A Cohere API key ([dashboard.cohere.com](https://dashboard.cohere.com/api-keys))

### 1. Clone the Repository
```bash
git clone [https://github.com/ali0sobaih/Dense_Search.git](https://github.com/ali0sobaih/Dense_Search.git)
cd Dense_Search