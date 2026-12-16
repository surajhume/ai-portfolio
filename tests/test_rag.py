import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag
from rag import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_chunks_respect_size_and_preserve_overlap(self):
        words = [f"word{index}" for index in range(10)]
        chunks = chunk_text(" ".join(words), max_words=4, overlap_words=1)

        self.assertEqual(
            chunks,
            [
                "word0 word1 word2 word3",
                "word3 word4 word5 word6",
                "word6 word7 word8 word9",
            ],
        )

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text(" \n\t "), [])

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("some text", max_words=4, overlap_words=4)

    def test_build_writes_a_loadable_faiss_index_and_metadata(self):
        chunks = [{"source": "resume.pdf", "chunk": 0, "text": "Python developer"}]
        embedding = [1.0] + [0.0] * (rag.EMBEDDING_DIMENSION - 1)

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            index_path = data_dir / "resume.faiss"
            chunks_path = data_dir / "chunks.json"
            with patch.object(rag, "DATA_DIR", data_dir), patch.object(
                rag, "INDEX_PATH", index_path
            ), patch.object(rag, "CHUNKS_PATH", chunks_path), patch.object(
                rag,
                "_gemini_request",
                return_value={"embeddings": [{"values": embedding}]},
            ):
                rag.build_faiss_index(chunks)
                index, loaded_chunks = rag.load_faiss_index()

        self.assertEqual(index.ntotal, 1)
        self.assertEqual(loaded_chunks, chunks)


if __name__ == "__main__":
    unittest.main()
