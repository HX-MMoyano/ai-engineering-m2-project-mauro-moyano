"""Configuración central: rutas, modelos y variables de entorno."""

from pathlib import Path
import os
from dotenv import load_dotenv

# Cargar .env desde la raíz del proyecto
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")

# Rutas
DATA_DIR = _project_root / "data"
INDEX_STORAGE_DIR = _project_root / "index_storage"
OUTPUTS_DIR = _project_root / "outputs"

DOCUMENT_PATH = DATA_DIR / "faq_document.txt"
COLLECTION_NAME = "faq_chunks"

# Modelos (variables de entorno con valores por defecto)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Chunking
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# Retrieval
TOP_K_CHUNKS = 4
