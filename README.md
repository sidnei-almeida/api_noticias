<!-- Canonical repository: https://github.com/sidnei-almeida/api_noticias -->
<!-- Hero icons: Simple Icons with brand colors (cdn.simpleicons.org) for readability on GitHub dark mode. -->
<p align="center">
  <a href="https://fastapi.tiangolo.com/" title="FastAPI"><img src="https://cdn.simpleicons.org/fastapi/009688" alt="FastAPI" width="64" height="64" /></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://www.python.org/" title="Python"><img src="https://cdn.simpleicons.org/python/3776AB" alt="Python" width="64" height="64" /></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://scikit-learn.org/" title="scikit-learn"><img src="https://cdn.simpleicons.org/scikitlearn/F7931E" alt="scikit-learn" width="64" height="64" /></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://pypi.org/project/feedparser/" title="RSS feeds"><img src="https://cdn.simpleicons.org/rss/FFA500" alt="RSS" width="64" height="64" /></a>
</p>

<h1 align="center">api_noticias</h1>

<p align="center">
  <strong>FastAPI service to classify news text with a TF-IDF + scikit-learn pipeline, with optional fetch-by-URL and RSS search (Portuguese or English sources).</strong>
</p>

<p align="center">
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <img src="https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.6" />
  <img src="https://img.shields.io/badge/NLTK-3.8-154F5B?style=flat-square&logo=nltk&logoColor=white" alt="NLTK" />
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#features">Features</a> ·
  <a href="#requirements">Requirements</a> ·
  <a href="#installation-and-quick-start">Quick start</a> ·
  <a href="#api-reference">API</a> ·
  <a href="#training-pipeline">Training</a> ·
  <a href="#project-layout">Layout</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="#author">Author</a>
</p>

---

## Overview

**api_noticias** exposes a compact **FastAPI** surface (`app/api.py`) backed by a **TfidfVectorizer** + **joblib** classifier trained offline (`treina_classificador.py`). Text is normalized through **`limpar_texto`** in `app/preprocessing.py` (NLTK stopwords, language-specific noise lists, regex cleanup) so inference matches training hygiene.

| Capability | Outcome |
|------------|---------|
| **Single or batch inference** | `POST /classificar/` and `/classificar_batch/` return a predicted `rotulo` for cleaned text. |
| **Optional HTML ingestion** | Pass `url` in `NoticiaRequest` to fetch page text before classification. |
| **RSS-assisted search** | `POST /buscar_classificar/` scans curated PT or EN feeds for a keyword, then classifies matches. |

Interactive docs: **`/docs`** (Swagger) and **`/redoc`** when the server is running.

---

## Gallery

High-level flow from raw inputs to predictions. **Mermaid** is rendered by [GitHub natively](https://github.blog/changelog/2022-03-17-include-diagrams-markdown-files-mermaid/).

```mermaid
flowchart TB
  subgraph api["FastAPI (app/api.py)"]
    direction TB
    A["POST /classificar — texto ou URL"]
    B["POST /classificar_batch"]
    C["POST /buscar_classificar — termo + RSS"]
  end

  P["app/preprocessing.py — limpar_texto (pt/en)"]

  M[("models/*.pkl + vectorizer")]
  T["TfidfVectorizer transform"]
  CLF["Classifier predict"]

  A --> P --> T --> CLF
  B --> P --> T --> CLF
  C --> P --> T --> CLF
  M --> T
  M --> CLF
```

<p align="center">
  <em><strong>Figure 1.</strong> Requests are cleaned consistently, vectorized, and scored with the persisted sklearn model.</em>
</p>

---

## Features

| Area | Description |
|------|-------------|
| **Classification** | TF-IDF features, scikit-learn model loaded from `models/` at startup. |
| **Languages** | `idioma`: `pt` (default) or `en` — switches stopwords and boilerplate filters in `limpar_texto`. |
| **RSS catalogs** | Dozens of Brazilian outlets (`FEEDS_RSS_PT`) and international wires (`FEEDS_RSS_EN`) parsed with **feedparser**. |
| **CORS** | Open for development (`*`); restrict origins in production. |

---

## Requirements

| Component | Notes |
|-----------|--------|
| **Python** | **3.10+** recommended. |
| **Artifacts** | `models/logreg.pkl` and `models/vectorizer_logreg.pkl` expected by default (see [Training pipeline](#training-pipeline)). |
| **Stack** | See `requirements.txt` — FastAPI, uvicorn, scikit-learn, joblib, pandas, NLTK, feedparser, requests; optional **XGBoost**, **LightGBM**, **Optuna** for training. |

---

## Installation and quick start

```bash
git clone https://github.com/sidnei-almeida/api_noticias.git
cd api_noticias
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run the API from the **repository root** (so `models/` resolves correctly):

```bash
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000/docs`**.

> **Note:** `python app/api.py` uses `PORT` (default **10000** in code). Prefer the `uvicorn` command above for local port **8000**.

---

## API reference

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Health message. |
| `POST` | `/classificar/` | Body: `{ "texto": "...", "url": optional, "idioma": "pt" \| "en" }` — returns `texto_limpo` snippet and `rotulo`. |
| `POST` | `/classificar_batch/` | Body: `{ "textos": ["...", "..."], "idioma": optional }`. |
| `POST` | `/buscar_classificar/` | Body: `{ "termo": "...", "idioma": optional, "max_noticias": optional }` — searches RSS feeds then classifies hits. |

The classifier and vectorizer are loaded once at import time; failure to read `models/*.pkl` raises a **runtime error** on startup.

---

## Examples

```bash
curl -s http://localhost:8000/

curl -s -X POST http://localhost:8000/classificar/ \
  -H "Content-Type: application/json" \
  -d '{"texto": "Mercado financeiro reage a novas projeções econômicas para o próximo trimestre."}'

curl -s -X POST http://localhost:8000/buscar_classificar/ \
  -H "Content-Type: application/json" \
  -d '{"termo": "economia", "idioma": "pt", "max_noticias": 20}'
```

---

## Training pipeline

1. **`aplica_preprocessing.py`** — reads `dados.csv`, strips quote artifacts, applies `limpar_texto`, writes cleaned `dados.csv`.
2. **`treina_classificador.py`** — loads a labeled CSV, vectorizes with `TfidfVectorizer(max_features=5000)`, benchmarks **Naive Bayes**, **Logistic Regression**, **LinearSVC**, **XGBoost**, (optional) **LightGBM**, picks the best baseline accuracy, then runs **Optuna** (600 trials) on that family and saves `models/<model>.pkl` plus matching `models/vectorizer_<model>.pkl`.

> **Align paths before training:** the training script currently opens `noticias_limpo_sem_aspas_novo.csv` at the top of the pipeline, while `aplica_preprocessing.py` works on `dados.csv`. Point the script to your actual labeled file or symlink/copy so columns `texto` and `rotulo` are available.

If the winning model is not logistic regression, update `model_path` / `vectorizer_path` in `app/api.py` to match the saved filenames.

---

## Project layout

```
.
├── app/
│   ├── api.py              # FastAPI app, routes, RSS lists
│   └── preprocessing.py   # limpar_texto, limpar_dataframe, NLTK setup
├── models/                 # logreg.pkl, vectorizer_logreg.pkl (created by training)
├── aplica_preprocessing.py
├── treina_classificador.py
├── dados.csv               # example/labeled data (workflow-dependent)
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Symptom | What to check |
|---------|----------------|
| **RuntimeError loading models** | Ensure `models/logreg.pkl` and `models/vectorizer_logreg.pkl` exist at repo root cwd, or change paths in `app/api.py`. |
| **Empty classification after cleaning** | `limpar_texto` requires enough tokens; very short inputs return HTTP 400. |
| **No RSS results** | Feeds change or rate-limit; `buscar_classificar` skips failed feeds silently. |
| **Training CSV not found** | Edit `treina_classificador.py` to use the same cleaned file name as your pipeline output. |
| **NLTK stopwords** | First run downloads data via `nltk.download` inside `preprocessing.py`. |

---

## Author

| | |
| --- | --- |
| **Maintainer** | [Sidnei Almeida](https://github.com/sidnei-almeida) |
| **Repository** | [github.com/sidnei-almeida/api_noticias](https://github.com/sidnei-almeida/api_noticias) |

---

## Contributing

Issues and pull requests are welcome—especially training-data path cleanup, tests, and deployment manifests (Render/Docker).

---

<p align="center">
  <sub>News sources and labels are illustrative of integration patterns; verify licensing for production redistribution of scraped content.</sub>
</p>
