"""
One-time setup script: initializes the mock business DB (with sample
orders) and ingests the knowledge base markdown file into ChromaDB.

Run once before starting the app:  python scripts_setup.py
"""
from app.business.mock_crm import init_db
from app.rag.vector_store import get_knowledge_base
from app.utils.logger import logger

if __name__ == "__main__":
    logger.info("Initializing business database (orders, appointments, escalations)...")
    init_db(seed=True)

    logger.info("Ingesting knowledge base into ChromaDB vector store...")
    kb = get_knowledge_base()
    count = kb.ingest_markdown_file("data/knowledge_base.md", reset=True)

    logger.info(f"Setup complete. {count} knowledge base chunks indexed, "
                f"vector store now has {kb.count()} total documents.")
