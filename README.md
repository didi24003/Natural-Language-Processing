# Fine-tuning de T5 para Table Question Answering (WikiTableQuestions)

Ajuste fino de **`t5-small`** para responder preguntas sobre tablas usando el dataset [`lighteval/wikitablequestions`](https://huggingface.co/datasets/lighteval/wikitablequestions).

- **Autora:** Diana Bachynska Bachynskyy
- **Asignatura:** Deep Learning para el PLN (2025–2026)

## Metodología
- **Enfoque:** Texto a texto (`table: [markdown] question: [pregunta]` → `respuesta`).
- **Datos:** Fusión de `train` y `test` originales repartida en **80% / 10% / 10%** (`14.796` train / `1.850` val / `1.850` test, `seed=42`).
- **Preprocesamiento:** Tablas en Markdown truncadas a 40 líneas, entrada máx. `512` tokens y salida `64`.
- **Entrenamiento:** `Seq2SeqTrainer` en GPU T4 (3 épocas, `lr=3e-4`, `batch_size=8`, `weight_decay=0.01`).

## Resultados
- **Época 1:** Train Loss `1.2997` | Val Loss `1.8220`
- **Época 2:** Train Loss `1.2303` | Val Loss `1.8117`
- **Época 3:** Train Loss `1.2469` | Val Loss `1.7954`
- **Métrica:** Exact Match (EM) sobre el conjunto de test (con normalización básica de texto).

## Uso rápido
```bash
pip install --upgrade transformers accelerate datasets
