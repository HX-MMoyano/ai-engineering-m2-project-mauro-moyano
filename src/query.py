"""
Pipeline de consulta RAG: embedding de la pregunta, búsqueda k-NN, generación con LLM.
Devuelve JSON con user_question, system_answer y chunks_related.
Ejecutar desde la raíz: python -m src.query "Tu pregunta aquí"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .config import (
    INDEX_STORAGE_DIR,
    COLLECTION_NAME,
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    TOP_K_CHUNKS,
)


def get_vector_store():
    """Obtiene el cliente Chroma y la colección del índice persistido."""
    if not INDEX_STORAGE_DIR.exists():
        raise FileNotFoundError(
            "No existe el índice. Ejecute primero: python -m src.build_index"
        )
    client = chromadb.PersistentClient(path=str(INDEX_STORAGE_DIR))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError(
            "No se encontró la colección del índice. Ejecute primero: python -m src.build_index"
        ) from e


def embed_query(query: str, model: str) -> list[float]:
    """Convierte la pregunta del usuario en un vector con la misma dimensionalidad que los chunks."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY no está definida. Configure la variable de entorno o un archivo .env"
        )
    embeddings = OpenAIEmbeddings(model=model)
    return embeddings.embed_query(query)


def search_similar_chunks(
    query: str,
    collection,
    k: int,
    embedding_model: str,
) -> list[str]:
    """
    Búsqueda vectorial k-NN por similitud coseno (Chroma hnsw:space=cosine).
    Devuelve los textos de los k chunks más relevantes.
    """
    query_embedding = embed_query(query, model=embedding_model)
    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count()),
        include=["documents"],
    )
    documents = raw.get("documents", [[]])[0]
    return list(documents) if documents else []


def format_context(chunks_related: list[str]) -> str:
    """Ensambla los chunks recuperados en un único texto para el prompt."""
    return "\n\n".join(f"[D{i+1}] {chunk}" for i, chunk in enumerate(chunks_related, 1))


def generate_answer(user_question: str, context: str, model: str) -> str:
    """Genera la respuesta con el LLM usando solo el contexto recuperado."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY no está definida.")
    system_content = (
        "Eres un asistente de soporte. Responde SOLO con la información del contexto proporcionado. "
        "Si la respuesta no está en el contexto, indícalo. Responde en español de forma clara y concisa. "
        "Cuando uses información concreta del contexto, puedes referenciar [D1], [D2], etc."
    )
    prompt = f"Contexto:\n{context}\n\nPregunta del usuario: {user_question}"
    llm = ChatOpenAI(model=model, temperature=0.0)
    response = llm.invoke(
        [
            SystemMessage(content=system_content),
            HumanMessage(content=prompt),
        ]
    )
    return response.content if isinstance(response.content, str) else str(response.content)


def query_faq(
    user_question: str,
    k: int | None = None,
    embedding_model: str | None = None,
    llm_model: str | None = None,
) -> dict:
    """
    Pipeline completo: embedding de la pregunta → búsqueda k-NN → contexto → LLM.
    Retorna un diccionario con las claves: user_question, system_answer, chunks_related.
    """
    k = k or TOP_K_CHUNKS
    embedding_model = embedding_model or EMBEDDING_MODEL
    llm_model = llm_model or LLM_MODEL

    collection = get_vector_store()
    chunks_related = search_similar_chunks(
        query=user_question,
        collection=collection,
        k=k,
        embedding_model=embedding_model,
    )
    if not chunks_related:
        return {
            "user_question": user_question,
            "system_answer": "No se encontraron fragmentos relevantes en la base de conocimiento. Por favor, reformule la pregunta o contacte a soporte.",
            "chunks_related": [],
        }
    context = format_context(chunks_related)
    system_answer = generate_answer(
        user_question=user_question,
        context=context,
        model=llm_model,
    )
    return {
        "user_question": user_question,
        "system_answer": system_answer.strip(),
        "chunks_related": chunks_related,
    }


def main() -> None:
    """Entrada por línea de comandos: imprime el JSON de la consulta."""
    if len(sys.argv) < 2:
        print("Uso: python -m src.query \"Tu pregunta aquí\"", file=sys.stderr)
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    result = query_faq(question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
