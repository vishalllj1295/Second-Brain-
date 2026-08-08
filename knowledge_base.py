"""
knowledge_base.py — Module 2: Knowledge Base Agent (RAG)
Ingests PDFs / TXT files into ChromaDB and answers questions using retrieved context.
"""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = Path(__file__).parent / "chroma_db"
CHROMA_DIR.mkdir(exist_ok=True)

_embeddings = None
_vectorstore = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _embeddings


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name="second_brain_kb",
            embedding_function=get_embeddings(),
            persist_directory=str(CHROMA_DIR),
        )
    return _vectorstore


def ingest_file(file_path: str, original_name: str) -> int:
    """Load a PDF or TXT file, split it, and add it to the knowledge base. Returns #chunks added."""
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    else:
        loader = TextLoader(str(path), encoding="utf-8")

    docs = loader.load()
    for d in docs:
        d.metadata["source"] = original_name

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    if chunks:
        get_vectorstore().add_documents(chunks)
    return len(chunks)


def search_knowledge_base(query: str, k: int = 4):
    """Return top-k relevant chunks with source metadata."""
    vs = get_vectorstore()
    try:
        results = vs.similarity_search(query, k=k)
    except Exception:
        return []
    return [{"content": r.page_content, "source": r.metadata.get("source", "unknown")} for r in results]


def list_kb_sources():
    """Return the distinct set of document names currently in the KB."""
    vs = get_vectorstore()
    try:
        data = vs.get()
        sources = {m.get("source", "unknown") for m in data.get("metadatas", [])}
        return sorted(sources)
    except Exception:
        return []


def kb_document_count():
    try:
        return get_vectorstore()._collection.count()
    except Exception:
        return 0
