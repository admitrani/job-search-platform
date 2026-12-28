# Israel Job OS — Job Search Platform

A personalized job-search platform that consolidates fragmented job listings into one searchable market and recommends relevant opportunities against a candidate's CVs and stated preferences.

The platform combines Python, Flask and SQLite with source normalization, cross-source job identity, and separate personal workspaces. A subsequent recommendation engine combines keyword relevance and local multilingual embeddings to improve discovery beyond exact job-title filters.

![For You interface rendered with synthetic listings and an experienced candidate profile](examples/for-you.png)

*Original For You interface, rendered locally with synthetic recommendation results.*

## Measured results

| Evaluation | Baseline | Improved |
|---|---:|---:|
| Relevant results in the first 500, software/data profile | 397 | **433** |
| Seniority mismatches in the first 30, level-specific profile | 11 | **2** |
| CV-only routing update across 3,108 affected jobs | 46.6 s | **4.7 s** |

The recommendation benchmark compared candidate rankers across 50,437 eligible shared postings and 6 profiles, using pre-defined title-pattern relevance labels. Relevance labels were kept separate from ranking inputs. The routing benchmark measures the CV assignment update triggered by CV deactivation during a background sync.

## Architecture

```mermaid
flowchart TD
    A[ATS boards and job feeds] --> B[Source adapters]
    B --> C[Normalize and deduplicate]
    C --> D[(Shared job market)]
    D --> E[TF-IDF and local ONNX embeddings]
    E --> F[Content-hash feature cache]
    G[Candidate CVs and stated preferences] --> H[Hybrid retrieval and ranking]
    F --> H
    H --> I[Seniority adjustment and result diversity]
    I --> J[Recommendations / CV assignment]
    J --> K[Flask application and personal workspace]
```

- **Shared market:** one canonical vacancy can retain observations from multiple sources. URL and title normalization preserve identifiers and seniority qualifiers.
- **Personalization:** TF-IDF scores term overlap while local multilingual MiniLM embeddings compare semantic relevance across titles and descriptions. Relevance is scored independently for each CV; CV assignment requires sufficient matching evidence.
- **Incremental processing:** embeddings are keyed by the canonical job ID and a hash of the underlying text, so unchanged postings reuse previously computed vectors.
- **Efficiency:** the routing fast path updates the affected CV assignment without repeating unchanged role scoring and republishes only rows whose assignment changes.
- **Deployment:** the initial release ran on an Oracle Cloud VM with Flask, SQLite and email-based authentication. The hybrid recommendation engine was developed and evaluated separately.

## Run the example

Run the job normalization, embedding cache and hybrid ranking workflow against a self-contained synthetic job market and fictional experienced candidate profile. The demo runs locally.

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jobos_demo.demo
python -m unittest discover -s tests -v
```

The offline demo uses deterministic fixture vectors to exercise lexical and semantic scoring, seniority adjustments, diversity, CV matching and cache reuse. See [example output](examples/demo-output.txt).

To use the original [multilingual MiniLM model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) through FastEmbed/ONNX with the synthetic fixture:

```bash
python -m pip install -r requirements-model.txt
python -m jobos_demo.demo --model
```

The optional command downloads model weights on first use, then runs the embeddings locally. See [example with MiniLM](examples/model-output.txt).

## Code map

| Module | Purpose |
|---|---|
| [lexical.py](jobos_demo/lexical.py) | Inverted TF-IDF index and CV role-line extraction |
| [features.py](jobos_demo/features.py) | Title/body embeddings and incremental content-hash cache |
| [ranking.py](jobos_demo/ranking.py) | Hybrid retrieval, stated-level penalty, bounded candidate ranking and CV selection |
| [market.py](jobos_demo/market.py) | Portable market construction and confirmed-URL observation merging |
| [urls.py](jobos_demo/urls.py), [title.py](jobos_demo/title.py) | Conservative listing normalization |
| [tests/](tests/) | Offline unit and integration checks |
