"""
RAG (Retrieval-Augmented Generation) layer.

Uses ChromaDB as a local, free, embedded vector database and
sentence-transformers for local, free embeddings (no API cost, no
external embedding service required).

This implements the "retrieve relevant information from company
knowledge bases (using RAG)" requirement from the spec.
"""
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from app.config import settings
from app.utils.logger import logger

COLLECTION_NAME = "company_knowledge_base"


class KnowledgeBase:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _chunk_markdown(text: str) -> list[dict]:
        """Split markdown into chunks by ## section headers, preserving titles."""
        sections = re.split(r"\n(?=## )", text)
        chunks = []
        for section in sections:
            section = section.strip()
            if not section or section.startswith("# "):
                continue
            title_match = re.match(r"##\s*(.+)", section)
            title = title_match.group(1).strip() if title_match else "General"
            chunks.append({"title": title, "content": section})
        return chunks

    def ingest_markdown_file(self, path: str, reset: bool = False) -> int:
        """Load a markdown knowledge base file into the vector store."""
        if reset:
            self.client.delete_collection(COLLECTION_NAME)
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )

        text = Path(path).read_text(encoding="utf-8")
        chunks = self._chunk_markdown(text)

        if not chunks:
            logger.warning(f"No chunks parsed from {path}")
            return 0

        ids = [f"{Path(path).stem}-{i}" for i in range(len(chunks))]
        documents = [c["content"] for c in chunks]
        metadatas = [{"title": c["title"], "source": path} for c in chunks]

        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info(f"Ingested {len(chunks)} knowledge base chunks from {path}")
        return len(chunks)

    def add_faq(self, question: str, answer: str) -> str:
        """Add a single ad-hoc FAQ entry (used by the dashboard)."""
        doc_id = f"faq-{abs(hash(question)) % 100000}"
        content = f"Q: {question}\nA: {answer}"
        self.collection.upsert(
            ids=[doc_id],
            documents=[content],
            metadatas=[{"title": question, "source": "manual_faq"}],
        )
        return doc_id

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve the most relevant knowledge chunks for a customer query."""
        results = self.collection.query(query_texts=[query], n_results=top_k)
        hits = []
        if results and results.get("documents"):
            for doc, meta, dist in zip(
                results["documents"][0], results["metadatas"][0], results["distances"][0]
            ):
                hits.append({"content": doc, "title": meta.get("title", ""), "score": 1 - dist})
        return hits

    def count(self) -> int:
        return self.collection.count()


# Singleton instance used across the app
_kb_instance: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    global _kb_instance
    if _kb_instance is None:
        _kb_instance = KnowledgeBase()
    return _kb_instance
