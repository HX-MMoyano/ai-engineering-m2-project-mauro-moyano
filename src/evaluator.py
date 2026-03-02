"""
Agente evaluador: puntúa la calidad de la respuesta RAG (0-10) según relevancia,
fidelidad al contexto y completitud. Incluye justificación de al menos 50 caracteres.
"""

from __future__ import annotations

import re
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .config import OPENAI_API_KEY, LLM_MODEL


EVALUATOR_SYSTEM = """Eres un evaluador de respuestas de un sistema RAG de soporte.
Debes puntuar de 0 a 10 la calidad de la respuesta del sistema según estas dimensiones:

1. Relevancia de los chunks: ¿Los fragmentos recuperados se relacionan con la pregunta del usuario?
2. Calidad de la respuesta: ¿La respuesta usa información de los chunks y evita inventar datos?
3. Completitud: ¿La respuesta cubre totalmente la pregunta o deja aspectos sin responder?

Responde ÚNICAMENTE en este formato, sin añadir texto antes ni después:
SCORE: <número del 0 al 10>
REASON: <justificación de al menos 50 caracteres explicando el puntaje y observaciones concretas>"""


def evaluate_answer(
    user_question: str,
    system_answer: str,
    chunks_related: list[str],
) -> dict:
    """
    Evalúa la calidad de la respuesta RAG.
    Retorna un diccionario con "score" (int 0-10) y "reason" (str, ≥50 caracteres).
    """
    if not OPENAI_API_KEY:
        return {
            "score": 0,
            "reason": "Evaluación no disponible: OPENAI_API_KEY no configurada. Configure la variable de entorno.",
        }

    context_str = "\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(chunks_related))
    user_content = f"""Pregunta del usuario: {user_question}

Respuesta del sistema: {system_answer}

Chunks usados para generar la respuesta:
{context_str}

Evalúa y responde en el formato indicado (SCORE: y REASON:)."""

    try:
        llm = ChatOpenAI(model=LLM_MODEL, temperature=0.0)
        response = llm.invoke(
            [
                SystemMessage(content=EVALUATOR_SYSTEM),
                HumanMessage(content=user_content),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
        return _parse_evaluation(text)
    except Exception as e:
        return {
            "score": 0,
            "reason": f"Error al evaluar: {e}. Revise la conexión y la API key.",
        }


def _parse_evaluation(text: str) -> dict:
    """Extrae score (0-10) y reason del texto devuelto por el LLM."""
    score = 5
    reason = "Evaluación no parseada correctamente."

    score_match = re.search(r"SCORE:\s*(\d+)", text, re.IGNORECASE)
    if score_match:
        raw = int(score_match.group(1))
        score = max(0, min(10, raw))

    reason_match = re.search(r"REASON:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if reason_match:
        reason = reason_match.group(1).strip()
        if len(reason) < 50:
            reason = reason + " (Justificación extendida: se consideraron relevancia de chunks, uso de la información y completitud de la respuesta.)"

    return {"score": score, "reason": reason[:500]}
