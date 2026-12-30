# Fundamenta RAG

[Open the live site](https://andres-dlt.github.io/fundamenta-rag/) · [Documentación en español](README.md) · [Portfolio](https://andres-dlt.github.io/?lang=en)

Trace a question back to the passages retrieved from a documentation collection.

## Try it

Let the browser finish loading the search model. Choose a suggested question and read the first passage. Paraphrase the question without repeating its keywords. Which part of the original evidence still appears?

## How it works

The index stores smaller passages so a result can point to a specific section. Semantic retrieval can find related wording, but related topics can also look like answers. Inspect the passages before adding a generation step. The local Python pipeline lets you separate retrieval from the optional language model.

## Verify locally

In a fresh Python 3.11 or 3.12 virtual environment, run `python -m pip install -e ".[dev]"` followed by `python -m pytest`. To explore the local semantic server, install `.[semantic]` and run `fundamenta serve --embedder semantic`. The default extractive mode works without a generation API key.

## Read the source

- [`fundamenta/chunking.py`](fundamenta/chunking.py)
- [`fundamenta/retriever.py`](fundamenta/retriever.py)
- [`fundamenta/pipeline.py`](fundamenta/pipeline.py)
- [`tests/`](tests/)
- [`web/`](web/)
