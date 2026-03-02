"""
Genera outputs/sample_queries.json con al menos 3 consultas de ejemplo.
Ejecutar después de build_index: python -m src.run_sample_queries
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import OUTPUTS_DIR
from .query import query_faq


SAMPLE_QUESTIONS = [
    "¿Cuántos días de vacaciones tengo al año?",
    "¿Cómo solicito vacaciones?",
    "¿Cuándo se paga la nómina?",
]


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "sample_queries.json"
    results = []
    for q in SAMPLE_QUESTIONS:
        results.append(query_faq(q))
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Guardadas {len(results)} consultas en {out_path}")


if __name__ == "__main__":
    main()
