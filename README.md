# Chatbot de soporte FAQs con RAG

Chatbot de preguntas frecuentes (FAQ) basado en **RAG** (Retrieval-Augmented Generation) que responde consultas de soporte al cliente usando documentación interna. El sistema procesa un documento de texto plano, lo divide en fragmentos (chunks), genera embeddings y los almacena en una base vectorial; ante cada pregunta recupera los fragmentos más relevantes y genera una respuesta con un LLM. Reduce búsquedas manuales y permite respuestas instantáneas basadas en políticas y procedimientos documentados.

## Requisitos

- **Python 3.10+**
- Cuenta OpenAI con API key (para embeddings y LLM)

## Instalación

1. Clonar o descargar el repositorio y situarse en la raíz del proyecto.

2. Crear un entorno virtual (recomendado):
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   # o en Windows: .venv\Scripts\activate
   # En Windows Git Bash: source .venv/Scripts/activate
   ```

3. **Activar el venv** y luego instalar dependencias (importante: si no activas, `pip` instalará en otro Python y el comando fallará):
   ```bash
   source .venv/Scripts/activate   # Windows Git Bash (o .venv\Scripts\activate en CMD)
   pip install -r requirements.txt
   ```

   Para comprobar que usas el Python del venv: `which python` (debe apuntar a `.venv/...`).

4. Configurar la API key de OpenAI:
   - Copiar la plantilla: `cp .env.example .env` (o en Windows: `copy .env.example .env`).
   - Editar `.env` y asignar tu clave: `OPENAI_API_KEY=sk-...`
   - Opcional: `EMBEDDING_MODEL=text-embedding-3-small`, `LLM_MODEL=gpt-4o-mini`.

   En Windows (PowerShell) también puede definir la variable en la sesión:
   ```powershell
   $env:OPENAI_API_KEY = "sk-your-key-here"
   ```
   En bash:
   ```bash
   export OPENAI_API_KEY=your-key-here
   ```

## Uso

### 1. Construir el índice (primera vez o al actualizar el documento)

Desde la raíz del proyecto:

```bash
python -m src.build_index
```

Esto lee `data/faq_document.txt`, lo segmenta en chunks, genera embeddings con OpenAI y guarda el índice en `index_storage/` (ChromaDB).

### 2. Hacer una consulta

```bash
python -m src.query "¿Cuántos días de vacaciones tengo al año?"
```

La salida es un JSON con las claves:

- **user_question**: la pregunta enviada.
- **system_answer**: la respuesta generada por el sistema.
- **chunks_related**: lista de fragmentos del documento usados para generar la respuesta.

Ejemplo de salida:

```json
{
  "user_question": "¿Cuántos días de vacaciones tengo al año?",
  "system_answer": "Los empleados a tiempo completo tienen 22 días hábiles...",
  "chunks_related": ["...", "..."]
}
```

### 3. Generar ejemplos de consultas (opcional)

Para regenerar `outputs/sample_queries.json` con respuestas reales del pipeline:

```bash
python -m src.run_sample_queries
```

### 4. Evaluar una respuesta (bonus)

Desde código puede usar el agente evaluador:

```python
from src.query import query_faq
from src.evaluator import evaluate_answer

result = query_faq("¿Cómo solicito vacaciones?")
evaluation = evaluate_answer(
    result["user_question"],
    result["system_answer"],
    result["chunks_related"],
)
# evaluation = {"score": 8, "reason": "Puntaje 8: los chunks son relevantes..."}
```

## Estructura del proyecto

| Ruta | Descripción |
|------|-------------|
| `data/faq_document.txt` | Documento fuente de FAQ (texto plano, ≥1000 palabras). |
| `src/build_index.py` | Pipeline de indexación: carga, chunking, embeddings, guardado en ChromaDB. |
| `src/query.py` | Pipeline de consulta: embedding de la pregunta, búsqueda k-NN, generación con LLM, salida JSON. |
| `src/evaluator.py` | Agente evaluador que puntúa (0–10) la calidad de la respuesta y da una justificación. |
| `src/config.py` | Configuración (rutas, modelos, variables de entorno). |
| `src/run_sample_queries.py` | Script para generar `outputs/sample_queries.json`. |
| `outputs/sample_queries.json` | Al menos 3 ejemplos de consulta–respuesta en formato JSON. |
| `index_storage/` | Persistencia de ChromaDB (índice vectorial). |
| `.env.example` | Plantilla de variables de entorno. |
| `requirements.txt` | Dependencias del proyecto. |

## Decisiones técnicas

### Chunking

Se usa **RecursiveCharacterTextSplitter** de LangChain con `chunk_size=400` caracteres y `chunk_overlap=60`. Esta estrategia respeta primero párrafos (`\n\n`), luego líneas y oraciones, manteniendo contexto semántico. El tamaño y el solapamiento se eligieron para que cada chunk quede en un rango aproximado de 50–500 tokens (≈200–2000 caracteres) y para obtener al menos 20 chunks con el documento de FAQ. Los parámetros están definidos en `src/config.py` y pueden ajustarse si se cambia el tamaño del documento.

### Búsqueda vectorial

Se utiliza **k-NN (k-nearest neighbors)** con **similitud coseno** sobre los embeddings. La base vectorial es **ChromaDB** con `hnsw:space: "cosine"`, que indexa los vectores y responde a cada consulta con los k chunks más similares (por defecto k=4, entre 2 y 5). ChromaDB se eligió por persistencia sencilla, soporte nativo de coseno y facilidad de integración; el índice se guarda en `index_storage/` y no requiere servicios externos adicionales.

### Por qué RAG

El sistema sigue un flujo en dos pasos: **recuperación** (búsqueda de chunks relevantes en el documento) y **generación** (respuesta del LLM usando solo ese contexto). Así se evita reentrenar el modelo, se puede actualizar el conocimiento cambiando `data/faq_document.txt` y volviendo a ejecutar `build_index`, y se mantiene transparencia y atribución a las fuentes mediante `chunks_related` en la salida JSON.

---

## Solución de problemas

### `ModuleNotFoundError: No module named 'chromadb'`

Significa que el **Python con el que ejecutas** no tiene las dependencias instaladas. Suele pasar cuando:

1. **No activaste el venv antes de instalar o antes de ejecutar.**  
   En la terminal, activa el venv y luego instala y ejecuta:
   ```bash
   source .venv/Scripts/activate   # Git Bash en Windows
   pip install -r requirements.txt
   python -m src.build_index
   ```

2. **Instalaste con `pip` sin tener el venv activo**, así que los paquetes fueron a otro Python (p. ej. el del sistema).  
   Solución: activa el venv y ejecuta de nuevo `pip install -r requirements.txt`; después `python -m src.build_index`.

3. **El venv se creó con otro Python** (p. ej. el de Inkscape). Si prefieres usar el Python oficial, recrea el venv con `py -3.12 -m venv .venv` (o la versión que tengas) y repite instalación dentro del venv.

**Kernel (Jupyter/VS Code/Cursor):** Para que notebooks o el IDE usen las dependencias del proyecto, selecciona como intérprete el Python del venv: `M2 Project Mauro Moyano\.venv\Scripts\python.exe` (o el path que muestre "Python 3.12 (.venv)"). Así el kernel verá `chromadb` y el resto de paquetes instalados en ese venv.
