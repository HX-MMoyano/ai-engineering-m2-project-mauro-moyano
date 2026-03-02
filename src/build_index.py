"""
Pipeline de indexación: carga documento, chunking, embeddings y almacenamiento en ChromaDB.
Ejecutar desde la raíz del proyecto: python -m src.build_index
"""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from .config import (
    DOCUMENT_PATH,
    INDEX_STORAGE_DIR,
    COLLECTION_NAME,
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_document(path: Path | str) -> str:
    """Carga el documento de texto plano con encoding UTF-8."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Documento no encontrado: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return f.read()


def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[str]:
    """
    Divide el texto en chunks con RecursiveCharacterTextSplitter.
    Respeta párrafos, oraciones y palabras para mantener contexto semántico.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


def generate_embeddings(texts: list[str], model: str) -> list[list[float]]:
    """Genera embeddings para una lista de textos usando OpenAI."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY no está definida. Configure la variable de entorno o un archivo .env"
        )
    embeddings = OpenAIEmbeddings(model=model)
    return embeddings.embed_documents(texts)


def build_and_save_index(
    chunks: list[str],
    embeddings: list[list[float]],
    persist_dir: Path | str,
    collection_name: str,
) -> dict:
    """
    Guarda chunks y embeddings en ChromaDB con similitud coseno (k-NN).
    """
    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"chunk_{i:03d}" for i in range(len(chunks))]
    metadatas = [{"chunk_index": i} for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "collection": collection_name,
        "indexed_chunks": len(chunks),
        "persist_dir": str(persist_dir),
    }


def main() -> None:
    """Ejecuta el pipeline completo de indexación."""
    print("Cargando documento...")
    text = load_document(DOCUMENT_PATH)
    print(f"  Caracteres leídos: {len(text)}")

    print("Segmentando en chunks...")
    chunks = chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    if len(chunks) < 20:
        raise ValueError(
            f"Se generaron {len(chunks)} chunks. Se requieren al menos 20. "
            "Ajuste CHUNK_SIZE o use un documento más largo."
        )
    print(f"  Chunks generados: {len(chunks)}")
    print(f"  Rango de longitud (caracteres): {min(len(c) for c in chunks)} - {max(len(c) for c in chunks)}")

    print("Generando embeddings...")
    embeddings = generate_embeddings(chunks, model=EMBEDDING_MODEL)
    print(f"  Embeddings generados: {len(embeddings)}")

    print("Guardando índice en ChromaDB...")
    result = build_and_save_index(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=INDEX_STORAGE_DIR,
        collection_name=COLLECTION_NAME,
    )
    print("Índice construido correctamente.")
    print(f"  Colección: {result['collection']}")
    print(f"  Chunks indexados: {result['indexed_chunks']}")
    print(f"  Directorio: {result['persist_dir']}")


if __name__ == "__main__":
    main()
