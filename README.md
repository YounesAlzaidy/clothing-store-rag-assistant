# Clothing store retrieval assistant

A local command-line prototype for searching a product catalog and answering store FAQs from supplied CSV files. It supports BM25, optional BGE semantic search and reciprocal rank fusion, explicit product filters, sourced output, and optional extractive FAQ answers. The sample store, products and policies are fictional.

## Quick start

Python 3.10 or newer is required. BM25 and the tests use only the standard library. From this directory:

```sh
python assistant.py products products.csv "blue shirt" --color Blue --size L --max-price 40
python assistant.py faq faq.csv "return window" --top-k 1
python assistant.py products products.csv "summer shirt" --prompt
python -m unittest -v
```

`--prompt` prints a grounded prompt for a separate language model; it does not call one or send data anywhere. Source IDs and full matching records are printed for review. Select the `products` or `faq` route explicitly. Run `python assistant.py --help` for options.

## Data

Product CSVs require `id,name,description,color,sizes,price,currency`. FAQ CSVs require `id,question,answer`. Required fields must be nonempty and IDs unique. Sizes are pipe-separated, for example `S|M|L`. Price must be finite and nonnegative. Color and size filters match case-insensitively; max price compares numeric values, so use a consistent currency. Use your own authorized data rather than the fictional examples.

## Optional local models

Semantic and hybrid modes and extractive QA require PyTorch and Transformers. `requirements-optional.txt` records the versions used in the local smoke test. Supply model files separately and review their licenses; no models or weights are bundled or downloaded by this application. Semantic search expects a BGE-compatible model directory; the smoke test used BAAI bge-base-en. QA expects a local Transformers question-answering model directory.

```sh
python assistant.py products products.csv "light summer shirt" --method hybrid --model /path/to/bge --top-k 1
python assistant.py faq faq.csv "How many days can I return items?" --qa-model /path/to/qa --top-k 1
```

The QA model extracts from the top FAQ answer and reports a model score, not calibrated confidence. Always check the cited source.

## Limitations and verification

This is a small local prototype, not a production storefront. It has no live inventory or order system, user interface, conversation history, vector database or integrated generative model. Filtering is explicit rather than inferred from natural language. Models and embeddings are loaded and computed on each run; this is not optimized for large catalogs. Semantic and hybrid modes may return irrelevant results even when there is no good match. Extractive QA can select a wrong span. Do not rely on results without checking the source and current policy.

On the local Windows Python 3.12 environment, eight unit tests passed. BM25 product and FAQ smoke tests returned p1 and f1; BGE hybrid returned p1 for a summer shirt query; local extractive QA returned 30 for the return-window example. These are functional checks on fictional data, not an accuracy benchmark.
