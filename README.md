# ShopSense AI

A shopping search and discovery app over the public [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset: millions of products from 23 physical-goods categories. Shoppers search **by photo** or **by Vietnamese / English text**, get **recommendations** for what to look at next, read **LLM-written review summaries**, and can **ask a chatbot** that searches the catalog for them. The app is built for buyers who do not know the exact product name, so vague queries such as "outdoor speaker for parties" are the main evaluation target. It runs on one small always-on VM (2 vCPU, 8 GB RAM, no GPU), a laptop with a 4 GB GPU and Google Colab. Non-commercial, for learning only. [Design and roadmap](docs/design.md) (Vietnamese, the single source of truth).

> **Status (2026-12-16):** the design is done and the repository has been reorganised around it. The serving infrastructure (VM hardening, reverse tunnel, Nginx, Prometheus, vLLM benchmarking) and an Electronics-only data pilot are complete. The full catalog, the models and the app are the next steps on the [roadmap](docs/design.md#12-lộ-trình).

| Data | Size |
|---|---|
| Product metadata, 23 categories | about **18 GB** compressed, read once as a stream to pick the catalog ([data](docs/design.md#5-dữ-liệu)) |
| Customer reviews, 23 categories | about **53 GB** compressed; kept only for the ~50k most-reviewed products to summarise |
| Purchase histories (5-core benchmark), Electronics alone | **12.2M** interactions, **1.64M** users, **367k** products |
| Catalog served from the VM | **3–4M** products (estimate), sized so two vector sets fit side by side for zero-downtime model swaps |
| Electronics pilot | **1.6M** products surveyed, a 200k catalog, frozen eval sets; product-photo filter AUC **0.955** vs 0.861 zero-shot ([data prep](docs/data-prep.md)) |

**Where to start:** [Design](docs/design.md) → [How search works](docs/search.md) → [Data prep](docs/data-prep.md) → [Data notebook](training/eda.ipynb).

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [ML](#ml)
- [LLM](#llm)
- [Serving and operations](#serving-and-operations)
- [Repository layout](#repository-layout)
- [Documentation map](#documentation-map)
- [Getting started](#getting-started)

## Features

| Feature | Example | Built with |
|---|---|---|
| 📷 Search by photo | Snap your water bottle → the closest products, with price and rating | CLIP image encoder + Qdrant |
| 🔎 Search by text | "tai nghe chống ồn giá rẻ" → rewritten to "cheap noise cancelling headphones" → search | LLM query rewriter + CLIP + reranker |
| ➕ Recommendations | Viewing a camera → lenses, memory cards, camera bags | Recommender |
| 📝 Review summaries | 52,000 reviews → "Pros: great noise cancelling, 30 h battery. Cons: weak mic outdoors." | LLM, batch job overnight |
| 💬 Shopping chat | "Running earbuds under $50" → follow-up questions → search tool → compares 3 products | LLM with tool calling |

## Architecture

```mermaid
flowchart LR
    U["Browser"] -->|HTTPS| N

    subgraph VM["🖥️ VM, always on (2 vCPU, 8 GB RAM)"]
        N["Nginx"] --> FE["Static web app (Next.js)"]
        N --> API["API: FastAPI + onnxruntime<br/>(CLIP, reranker, recommender)"]
        API --> RW["llama.cpp server<br/>(query rewriter)"]
        API --> Q["Qdrant<br/>(vectors + product data)"]
        API --> DB["SQLite<br/>(logs, clicks, 👍/👎, review summaries)"]
        ML["MLflow<br/>(model registry, runs)"]
        P["Prometheus"] --> API
        T["Tunnel endpoint"]
    end

    subgraph L["💻 Laptop (RTX 3050, 4 GB)"]
        V["vLLM<br/>(review summaries, chat)"]
    end

    subgraph C["☁️ Colab"]
        TR["Training: CLIP fine-tune,<br/>reranker, recommender"]
        EM["CLIP embeddings<br/>for the whole catalog"]
    end

    API -->|"chat"| T
    T -.->|"reverse SSH tunnel<br/>(opened by the laptop)"| V
    TR -->|"register models"| ML
    EM -->|"vectors (via Drive)"| Q
```

- **Search and recommendations never depend on the laptop.** When it is off, only the chat pauses; review summaries are precomputed.
- **A text search:** the query is rewritten by a small LLM on the VM (falls back to the original query after 1 s) → CLIP text vector → Qdrant returns 500 candidates, filtered by price and category during the search → the reranker keeps 20.
- **Who does what:** the VM serves users and streams the raw dataset to build the catalog; Colab trains every model and embeds the catalog; the laptop runs the LLM for summaries (at night) and chat (by day).

## ML

Every model follows one rule: **rank approaches from simple to complex, score them on the same frozen eval set, and keep a step only if it beats the one before.** Scores carry bootstrap confidence intervals.

- **Search (CLIP + Qdrant):** BM25 → pretrained CLIP ViT-B/32 (ViT-B/16 compared) → CLIP fine-tuned on (image, title) pairs. Each product has one vector built from its image and title vectors; two weights, one for photo and one for text queries, are tuned on validation. Eval sets: generic category queries (Precision@10, the main text set), a product's secondary photo (Recall@10, the main photo set), shortened titles, and ~100 phone photos. [How search works](docs/search.md).
- **Reranker:** reorders Qdrant's 500 candidates using similarity, rating, review count, price and category. Benchmarked: no rerank → logistic regression → GBDT (LightGBM, XGBoost, CatBoost) → MLP → LLM scorer. Picked by NDCG@10 among models that rerank 500 items in under 50 ms on the VM CPU.
- **Recommender:** most popular → co-purchase counts → CLIP content similarity → SASRec. Scored by Recall@10 and NDCG@10 on 10k users' real next purchases.
- **Feedback loop:** clicks and 👍/👎 become new labels for the reranker and recommender → retrain on Colab → `experiment` → promoted to `production` only if it passes the deploy gate.

## LLM

- **Query rewriter (VM CPU, llama.cpp):** turns Vietnamese into an English query plus filters (for example a price cap). A small 0.5B–1.5B 4-bit model under a 1 s p95 budget; on timeout the original query is used, so search never waits on the LLM.
- **Review summaries (laptop GPU, vLLM, batch):** the 50 most helpful reviews of each of ~50k products → a short pros and cons. Tuned for throughput, not latency.
- **Shopping chat (laptop GPU, vLLM, streaming):** asks follow-up questions, calls the search tool and reads the review summaries, so answers come from real data. The 4 GB GPU holds one model, so summaries and chat share it.
- **Model choice:** benchmarked on ~100 Vietnamese queries with reference rewrites and ~50 chat scenarios checked for correct tool calls. The infrastructure was built and measured with Qwen2.5-0.5B, which is too weak in Vietnamese and tool calling and will be replaced.

## Serving and operations

- **One small VM, no orchestration platform:** FastAPI + onnxruntime serve every ML model (CLIP, any reranker and the recommender export to ONNX). Ray Serve, Kubeflow and Triton were considered and rejected for a single 2-vCPU host: an empty Ray Serve app alone measured about 1.1 GB RAM and 29 processes.
- **Qdrant:** compressed vectors in RAM, full vectors on SSD, HNSW search, filtering during the search, and aliases to switch vector sets without downtime.
- **MLflow registry:** `clip-encoder`, `reranker`, `recommender` and `query-rewriter`, each with `production` and `experiment` aliases. A model is promoted only if it beats `production` on the frozen eval set in 95% of 1,000 bootstrap resamples, meets its latency and RAM budget on the VM, and a person approves. Rollback points the alias back.
- **Monitoring:** Prometheus scrapes the API, llama.cpp, Qdrant and vLLM through the tunnel; online metrics (click rate, 👍 rate) come from SQLite in a nightly job.
- **Hardening:** key-only SSH, `ufw`, `fail2ban`, automatic security updates; the laptop opens the tunnel, so nothing listens on it; the tunnel key cannot open a shell; vLLM needs an API key. [VM security](docs/vm-security.md) · [Reverse tunnel](docs/reverse-tunnel.md).

## Repository layout

| Path | Contents |
|---|---|
| `docs/design.md` | Design and roadmap, the single source of truth (Vietnamese) |
| `docs/` | How each part works and how it was built |
| `data/` | Scripts to survey, filter and label the dataset and build the eval sets; `data/files/` holds the dataset and is not in git |
| `training/` | Colab notebooks: data exploration; later CLIP fine-tuning, reranker, recommender |
| `llm/` | `bench/` (LLM serving benchmark) and `results/` (raw measurements) |
| `deploy/` | VM config: Nginx, maintenance mode, docker-compose, Prometheus alerts |

## Documentation map

Detailed docs are in Vietnamese.

| Area | Pages |
|---|---|
| Overview | [Design and roadmap](docs/design.md) · [UI mockup](docs/mockup.html) |
| Data and search | [Data prep](docs/data-prep.md) · [How search works](docs/search.md) · [Data notebook](training/eda.ipynb) |
| LLM serving | [Laptop setup](docs/laptop-setup.md) · [vLLM](docs/vllm-setup.md) · [One request](docs/bench-single-request.md) · [Concurrency](docs/bench-concurrency.md) · [Validating the benchmark](docs/bench-validation-slo.md) · [Through the VM](docs/bench-through-vm.md) |
| VM and operations | [Security](docs/vm-security.md) · [Reverse tunnel](docs/reverse-tunnel.md) · [Nginx and maintenance mode](docs/nginx-bench-mode.md) · [Prometheus](docs/prometheus.md) · [Open WebUI](docs/open-webui.md) |

## Getting started

Needs Python 3.12, [`uv`](https://docs.astral.sh/uv/) and an NVIDIA GPU with CUDA. On the laptop:

```bash
uv sync --frozen
uv run vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000

# in another terminal
uv run python llm/bench/bench.py --prompt-tokens 1024 --concurrency 1,8,32   # writes to llm/results/
uv run python llm/bench/plot.py
```

The VM is set up in this order: [security](docs/vm-security.md) → [tunnel](docs/reverse-tunnel.md) → [Nginx](docs/nginx-bench-mode.md) → [Prometheus](docs/prometheus.md).

**Data notice:** Amazon Reviews 2023 is used for non-commercial learning only. The dataset, its derived files and its vectors are not redistributed; product images are shown through their original links, and each product links back to Amazon.
