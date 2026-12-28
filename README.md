# Fine-tuning T5 for Table Question Answering (WikiTableQuestions)

Fine-tuning of **`t5-small`** to answer questions about tables using the [`lighteval/wikitablequestions`](https://huggingface.co/datasets/lighteval/wikitablequestions) dataset.

## Methodology
- **Approach:** Text-to-text (`table: [markdown] question: [question]` → `answer`).
- **Data:** Merged original `train` and `test` splits divided into **80% / 10% / 10%** (`14,796` train / `1,850` val / `1,850` test, `seed=42`).
- **Preprocessing:** Markdown tables truncated to 40 lines, max input `512` tokens and output `64`.
- **Training:** `Seq2SeqTrainer` on a T4 GPU (`lr=3e-4`, `batch_size=8`, `weight_decay=0.01`).

## Results
- **Metric:** Exact Match (EM) on the test set (with basic text normalization).

## Quick Start
```bash
pip install --upgrade transformers accelerate datasets
