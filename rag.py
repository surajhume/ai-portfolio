import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import faiss
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
RESUME_DIR = ROOT_DIR / "resume"
DATA_DIR = ROOT_DIR / "data"
INDEX_PATH = DATA_DIR / "resume.faiss"
CHUNKS_PATH = DATA_DIR / "chunks.json"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
EMBEDDING_BATCH_SIZE = 32


class GeminiApiError(Exception):
    pass


def _gemini_request(endpoint, payload):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise GeminiApiError("GEMINI_API_KEY is not configured.")

    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{EMBEDDING_MODEL}:{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise GeminiApiError(f"Gemini returned HTTP {error.code}.") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise GeminiApiError("Could not connect to Gemini.") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise GeminiApiError("Gemini returned an invalid response.") from error


def embed_texts(texts, task_type):
    vectors = []
    for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[offset : offset + EMBEDDING_BATCH_SIZE]
        payload = {
            "requests": [
                {
                    "model": f"models/{EMBEDDING_MODEL}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": EMBEDDING_DIMENSION,
                }
                for text in batch
            ]
        }
        data = _gemini_request("batchEmbedContents", payload)
        if not isinstance(data, dict):
            raise GeminiApiError("Gemini returned an invalid embedding response.")
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise GeminiApiError("Gemini returned an incomplete embedding batch.")
        for embedding in embeddings:
            if not isinstance(embedding, dict):
                raise GeminiApiError("Gemini returned an invalid embedding.")
            values = embedding.get("values")
            if not isinstance(values, list) or len(values) != EMBEDDING_DIMENSION:
                raise GeminiApiError("Gemini returned an invalid embedding.")
            vectors.append(values)
    return np.asarray(vectors, dtype=np.float32)


def chunk_text(text, max_words=220, overlap_words=40):
    if max_words <= 0 or overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def build_faiss_index(chunks):
    if not chunks:
        raise ValueError("No resume text was found to index.")

    vectors = embed_texts(
        [chunk["text"] for chunk in chunks],
        task_type="RETRIEVAL_DOCUMENT",
    )
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(vectors)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    temporary_chunks_path = CHUNKS_PATH.with_suffix(".json.tmp")
    temporary_chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_chunks_path.replace(CHUNKS_PATH)


def load_faiss_index():
    if not INDEX_PATH.is_file() or not CHUNKS_PATH.is_file():
        raise FileNotFoundError("Resume index is missing.")

    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if (
        index.ntotal == 0
        or index.d != EMBEDDING_DIMENSION
        or not isinstance(chunks, list)
        or index.ntotal != len(chunks)
        or any(not isinstance(item, dict) or not isinstance(item.get("text"), str) for item in chunks)
    ):
        raise ValueError("Resume index and chunk metadata do not match.")
    return index, chunks
