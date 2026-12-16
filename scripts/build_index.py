import sys
from pathlib import Path

from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from rag import RESUME_DIR, build_faiss_index, chunk_text


def extract_resume_chunks():
    pdf_paths = sorted(RESUME_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF resumes found in {RESUME_DIR}.")

    chunks = []
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        pieces = chunk_text(text)
        if not pieces:
            raise ValueError(f"No extractable text found in {pdf_path.name}.")
        chunks.extend(
            {
                "source": pdf_path.name,
                "chunk": index,
                "text": piece,
            }
            for index, piece in enumerate(pieces)
        )
    return chunks


def main():
    chunks = extract_resume_chunks()
    build_faiss_index(chunks)
    print(f"Built FAISS index with {len(chunks)} chunks from PDF resume(s).")


if __name__ == "__main__":
    main()
