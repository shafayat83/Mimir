# 🧠 Mimir

<p align="center">
  <b>A full-stack AI system built from scratch.</b><br/>
  Custom transformer · autonomous agent · RAG memory · multimodal perception · FastAPI + Next.js
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white">
  <img alt="Next.js" src="https://img.shields.io/badge/Next.js-14-black?logo=next.js&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

> *"Mimir, the wisest of the Norse gods, keeper of knowledge and counsel."*

**Mimir** is an end-to-end AI platform implemented from first principles: a decoder-only transformer written in raw PyTorch, an autonomous ReAct agent with a sandboxed code executor, persistent memory and retrieval-augmented generation, image/video perception, a FastAPI streaming backend, and a Next.js chat frontend.

It is designed as both a **working assistant** and a **transparent reference implementation** — every layer, from rotary embeddings to tool dispatch, is readable source code rather than an opaque wrapper.

| Layer | Implementation |
| :--- | :--- |
| Neural core | PyTorch decoder-only transformer — RoPE, RMSNorm, SwiGLU, GQA, KV cache |
| Serving engine | Hugging Face causal LM (SmolLM2-135M-Instruct by default / Mimir checkpoints) |
| Agent | ReAct loop, typed tool registry, sandboxed Python execution, planner |
| Memory | Short-term context, SQLite long-term store, NumPy vector index, RAG |
| API | FastAPI + Server-Sent Events token streaming |
| Frontend | Next.js 14 · React 18 · Tailwind CSS |
| Training | AMP, cosine schedule, SFT, Kaggle TPU v5e-8 runner |

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Request Lifecycle](#request-lifecycle)
- [Neural Core](#neural-core)
- [Autonomous Agent](#autonomous-agent)
- [Tools and Plugins](#tools-and-plugins)
- [Memory and RAG](#memory-and-rag)
- [Multimodal Perception](#multimodal-perception)
- [Interfaces](#interfaces)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Configuration](#configuration)
- [Training](#training)
- [Testing](#testing)
- [Tech Stack](#tech-stack)
- [Security Notes](#security-notes)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Features

### Neural core
- **Decoder-only transformer** with pre-norm residual blocks (`mimir/model/transformer.py`).
- **Rotary Position Embeddings (RoPE)** using precomputed complex frequencies (`mimir/model/attention.py`).
- **RMSNorm** normalization and **SwiGLU** gated feed-forward layers (`mimir/model/layers.py`).
- **Grouped-Query Attention (GQA)** with KV caching for efficient autoregressive decoding.
- **Weight tying** between token embeddings and the language-model head.
- **Sampling controls**: temperature, top-k, top-p (nucleus), and repetition penalty (`mimir/model/generate.py`).
- **SentencePiece BPE tokenizer** with chat-role special tokens, ChatML-style prompt building, and a character-level fallback for tests (`mimir/model/tokenizer.py`).

### Production engine
- Loads a Hugging Face causal LM with `transformers`, applies the tokenizer chat template, and supports **real-time token streaming** via `TextIteratorStreamer`.
- **Deterministic AST math router**: arithmetic queries are parsed and evaluated safely in under a millisecond, eliminating arithmetic hallucinations.
- **Conversational intent router**: handles greetings, identity, creator questions, jokes, thanks, and farewells without a model call.
- **Constraint engine**: detects "top N", "briefly", and poem requests, then adjusts the token budget, temperature, and post-generation truncation.
- **Output cleanup**: removes roleplay stage directions, duplicate paragraphs/lines, and degenerate punctuation noise.

### Agent and tools
- **ReAct loop** with a bounded step budget (`max_steps=10`).
- **Typed tool registry** that infers JSON schemas from Python type hints and docstrings.
- **Sandboxed Python executor** running code in a subprocess with timeout protection.
- **Goal planner** for decomposing multi-step objectives.
- **Dynamic plugin loader** that discovers `MimirPlugin` subclasses from a directory.
- Built-in tools: calculator, date/time, file manager, DuckDuckGo instant search, Wikipedia.

### Memory and retrieval
- Sliding-window short-term conversation memory.
- SQLite-backed long-term memory with upsert and keyword search.
- NumPy vector store with cosine similarity and disk persistence.
- Paragraph-aware document chunking with a hashing-based n-gram embedding fallback (no external vector database required).

### Interfaces
- **Rich terminal CLI** with slash commands and live streaming.
- **FastAPI backend** with REST endpoints and SSE streaming.
- **Next.js 14 web app** with session sidebar, streaming chat, attachments, deep-reasoning mode, in-browser sandbox, model telemetry, and RAG ingestion.

### Training
- Memory-mapped binary token datasets for high-throughput pretraining.
- SFT dataset with prompt masking (loss only on assistant responses).
- AdamW with decoupled weight decay, linear warmup, and cosine decay.
- Checkpointing, validation loss, and perplexity tracking.
- Kaggle Google Cloud **TPU v5e-8** training pipeline with PyTorch/XLA, LoRA, and gradient checkpointing.

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients["Clients"]
        CLI["Rich CLI<br/>main.py"]
        WEB["Next.js 14 Web UI<br/>port 3000"]
    end

    subgraph Gateway["Gateway"]
        API["FastAPI + SSE<br/>port 8000"]
        ROUTER["Math & Intent Router"]
        POST["Output Cleaner<br/>Constraint Enforcer"]
    end

    subgraph Intelligence["Intelligence"]
        PT["Pretrained Engine<br/>SmolLM2 / Mimir checkpoints"]
        CT["Custom Transformer<br/>RoPE · RMSNorm · SwiGLU · GQA"]
        AGENT["ReAct Agent"]
        TOOLS["Tool Registry"]
        SANDBOX["Sandboxed Python"]
        PLUGINS["Plugins"]
    end

    subgraph Memory["Memory"]
        RAG["RAG Engine"]
        VECTOR["Vector Store"]
        SQLITE[("SQLite<br/>Long-term Memory")]
    end

    subgraph Perception["Perception"]
        MM["Multimodal Engine"]
        CV["OpenCV<br/>image / video analysis"]
    end

    CLI --> API
    WEB --> API
    API --> ROUTER
    ROUTER --> PT
    ROUTER --> AGENT
    API --> PT
    API --> CT
    API --> RAG
    API --> MM
    AGENT --> TOOLS
    TOOLS --> PLUGINS
    TOOLS --> SANDBOX
    RAG --> VECTOR
    RAG --> SQLITE
    MM --> CV
    PT --> POST
    CT --> POST
```

---

## Request Lifecycle

1. A prompt arrives from the CLI, web UI, or REST client.
2. The **math router** checks for a safe arithmetic expression and returns an exact answer if matched.
3. The **intent router** handles greetings, identity, jokes, and other conversational fast paths.
4. If RAG is enabled, relevant chunks are retrieved and injected as reference context.
5. Media attachments (if any) are analyzed and appended to the context.
6. The request is served by the pretrained engine (streaming or full response), the custom transformer, or the ReAct agent when tools are enabled.
7. Generated text passes through `clean_model_output()` and `enforce_constraints()`.
8. Tokens stream to the client via SSE, or the final message is returned as JSON.

---

## Neural Core

### Custom transformer (`mimir/model/`)

```
Token IDs
   │
   ▼
Token Embedding
   │
   ▼
┌─────────────────────────────────────────────┐
│  N × Transformer Block                      │
│                                             │
│  x ─► RMSNorm ─► GQA + RoPE ─► + residual   │
│    ─► RMSNorm ─► SwiGLU FFN ─► + residual   │
└─────────────────────────────────────────────┘
   │
   ▼
RMSNorm ─► LM Head ─► Logits
```

Key implementation details:

- RoPE frequencies are stored as complex exponentials and applied by complex multiplication.
- GQA supports MHA (`n_kv_heads == n_heads`), MQA (`n_kv_heads == 1`), and grouped attention in between.
- KV caches are maintained per layer for single-token decoding.
- Attention uses PyTorch's fused `scaled_dot_product_attention` when no explicit mask or cache is required, with a manual fallback otherwise.
- Gradient checkpointing can be toggled from the model.

### Model presets

Parameter counts are computed by `MimirConfig.estimate_params()`.

| Preset | Est. params | d_model | Layers | Heads | KV heads | d_ff | Context | Vocab |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shakespeare()` | 2.56M | 192 | 4 | 6 | 2 | 512 | 256 | 4,096 |
| `wikipedia()` | 2.16M | 192 | 4 | 6 | 2 | 512 | 128 | 2,048 |
| `aligned()` | 5.57M | 256 | 6 | 8 | 2 | 768 | 256 | 4,096 |
| `tiny()` | 11.54M | 256 | 6 | 8 | 2 | 512 | 4,096 | 32,000 |
| `small()` | 100.1M | 768 | 12 | 12 | 4 | 2,048 | 2,048 | 32,000 |
| `medium()` | 397.7M | 1,024 | 24 | 16 | 4 | 4,096 | 2,048 | 32,000 |
| `large()` | 1.15B | 2,048 | 24 | 32 | 8 | 5,632 | 4,096 | 32,000 |
| `tpu_v5e()` | 1.56B | 2,048 | 24 | 32 | 8 | 8,192 | 8,192 | 49,152 |
| `xlarge()` | 3.21B | 3,072 | 28 | 24 | 8 | 8,192 | 8,192 | 128,256 |
| `ultra()` | 7.50B | 4,096 | 32 | 32 | 8 | 14,336 | 16,384 | 128,256 |
| `tpu_max()` | 14.62B | 5,120 | 40 | 40 | 8 | 18,432 | 32,768 | 151,936 |

### Serving engine

The primary chat engine is `MimirPretrainedModel` (`mimir/model/pretrained.py`). It resolves a model in this order:

1. `MIMIR_MODEL_PATH`
2. `MIMIR_MODEL_ID`
3. `checkpoints/mimir_tpu_v5e_checkpoint/`
4. `checkpoints/mimir_135m/`
5. `HuggingFaceTB/SmolLM2-135M-Instruct`

If the pretrained engine is unavailable, the server falls back to the custom checkpoints in `checkpoints/` (aligned → Wikipedia → Shakespeare) and finally to a randomly initialized `tiny` model.

---

## Autonomous Agent

The agent (`mimir/agent/`) implements the ReAct paradigm:

```
User query
   │
   ▼
Thought ──► needs a tool?
   │             │
   │ no          │ yes
   ▼             ▼
Final answer   <action>{"tool": "...", "arguments": {...}}</action>
                 │
                 ▼
              Execute tool
                 │
                 ▼
              <observation>...</observation>
                 │
                 └──► back to Thought
```

- Tools are declared with a decorator and JSON schema is inferred from type hints.
- The `python_interpreter` tool is registered automatically and runs code through `CodeExecutor`.
- Execution happens in a temporary file with a configurable timeout (15 s by default) and captured stdout/stderr.
- The planner can produce or parse structured multi-step plans, although the main loop uses direct ReAct steps.

> The sandbox is a **process isolation mechanism**, not a hardened security boundary. Do not expose it to untrusted users.

---

## Tools and Plugins

| Plugin | Tools | Description |
| :--- | :--- | :--- |
| `calculator` | `calculate` | Safe evaluation of arithmetic and scientific expressions |
| `datetime` | `get_current_time` | Local and UTC timestamps |
| `file_manager` | `read_file`, `list_directory`, `search_files` | Local file inspection |
| `web_search` | `search_web` | DuckDuckGo Instant Answer API |
| `wikipedia` | `search_wikipedia`, `get_wikipedia_summary` | Wikimedia REST/Action APIs, optionally ingested into RAG |

Plugins implement `MimirPlugin` and can be discovered from a directory with `PluginLoader.discover_and_load_from_directory()`.

---

## Memory and RAG

- **Short-term memory** keeps a bounded window of conversation turns.
- **Long-term memory** stores key/value records in SQLite with timestamps, categories, metadata, upsert semantics, and keyword search.
- **Vector store** keeps normalized embeddings in memory, supports cosine similarity search, and persists to `.json` + `.npy`.
- **RAG engine** chunks documents by paragraph, embeds them with a deterministic 384-dimensional MD5 n-gram hashing function, and builds a prompt context block from the top-k results.

No external embedding service or vector database is required for the default pipeline, which keeps local setup lightweight and reproducible.

---

## Multimodal Perception

The production perception pipeline (`mimir/multimodal/processor.py`) uses OpenCV and Pillow:

- **Images**: dimensions, aspect ratio, brightness/lighting classification, Laplacian sharpness, Haar-cascade face detection, and dominant color description.
- **Videos**: FPS, frame count, duration, resolution, sampled keyframe timeline, motion estimation between frames, face counts, and a visual summary.

The repository also includes **trainable neural modality towers** — a ViT patch encoder (`mimir/model/vision.py`), a convolutional audio spectrogram encoder (`mimir/model/audio.py`), and a two-layer MLP projector (`mimir/model/multimodal.py`) — for experiments that fuse vision/audio tokens into the language model embedding space.

---

## Interfaces

### Terminal CLI

![Mimir CLI](assets/mimir_cli.png)

The root `main.py` launches an interactive session with streaming output and slash commands:

| Command | Action |
| :--- | :--- |
| `/web` | Start the FastAPI backend and Next.js UI, then open the browser |
| `/wiki <topic>` | Search and print a Wikipedia summary |
| `/plugins` | List loaded plugins and their tools |
| `/ingest <path>` | Ingest a file or directory into RAG memory |
| `/clear` | Clear the terminal |
| `/help` | Show the command palette |
| `/exit` | End the session |

A second, Click-based CLI is available at `mimir/cli/main.py` with `info`, `ingest`, and `chat` subcommands.

### Web UI

![Mimir Web Interface](assets/mimir_web_interface.png)

- Streaming chat over SSE
- Multiple saved sessions in a sidebar
- Standard and Deep Reasoning modes
- Image/video attachments
- Custom system prompt and user name
- One-click "Run in Sandbox" for Python code blocks
- RAG document ingestion
- Live model/device telemetry

### API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/model` | Loaded model metadata |
| `GET` | `/api/plugins` | Installed plugins and tools |
| `POST` | `/api/chat` | Chat completion (streaming or JSON) |
| `POST` | `/api/rag/ingest` | Chunk and index a document |
| `POST` | `/api/multimodal/process` | Analyze an image or video |
| `POST` | `/api/sandbox/execute` | Run Python in a subprocess |
| `POST` | `/api/search` | Web search |
| `GET` | `/api/search?q=` | Web search via query string |

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

---

## Project Structure

```text
Mimir/
├── mimir/
│   ├── model/            # Transformer, attention, layers, tokenizer,
│   │                     # generation, pretrained engine, vision, audio
│   ├── agent/            # ReAct loop, tool registry, planner, executor, prompts
│   ├── memory/           # Short-term, SQLite long-term, vector store, RAG
│   ├── plugins/          # Plugin base, dynamic loader, built-in tools
│   ├── multimodal/       # OpenCV image and video understanding
│   ├── training/         # Datasets, pretraining, SFT, schedulers, checkpoints
│   ├── api/              # FastAPI app and Pydantic schemas
│   └── cli/              # Click + Rich terminal application
├── web/                  # Next.js 14 + React + Tailwind chat interface
├── scripts/              # Server, chat, training, and Kaggle entrypoints
├── tests/                # 44 pytest unit and integration tests
├── data/                 # Data preparation utility (corpora are gitignored)
├── kaggle/               # TPU v5e-8 training kernel
├── notebooks/            # Interactive TPU training notebook
├── assets/               # Screenshots
├── main.py               # Primary interactive CLI entrypoint
└── pyproject.toml        # Package metadata and dependencies
```

Generated artifacts such as `checkpoints/`, `data/raw/`, `data/processed/`, `*.bin`, and `*.pt` are intentionally excluded from version control.

---

## Quickstart

### Prerequisites

- Python **3.10+** (3.11 recommended)
- Node.js **18+** and npm for the web UI
- PyTorch with CUDA/MPS if you want GPU acceleration (CPU works for small models)
- Optional: a Hugging Face model cache for the pretrained engine

### 1. Clone

```bash
git clone https://github.com/<your-username>/mimir.git
cd mimir
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -e ".[dev]"
```

Then install the runtime extras used by the pretrained and perception pipelines:

```bash
pip install transformers huggingface-hub opencv-python pillow
```

If the editable install fails with your setuptools version, install directly:

```bash
pip install torch numpy sentencepiece pyyaml tqdm rich click fastapi "uvicorn[standard]" \
  pydantic sse-starlette python-multipart transformers huggingface-hub \
  opencv-python pillow pytest pytest-asyncio httpx ruff
```

### 4. Install the frontend

```bash
cd web
npm install
cd ..
```

### 5. Launch

Start the API and chat from one command:

```bash
python main.py
```

Then use `/web` inside the session to start the frontend, or run the services separately:

```bash
# Terminal 1 — FastAPI backend
python scripts/server.py

# Terminal 2 — Next.js frontend
cd web
npm run dev
```

Open:

- Web UI: `http://localhost:3000`
- API docs: `http://localhost:8000/docs`

---

## Usage

### Interactive CLI

```bash
python main.py
```

```text
You > explain grouped-query attention in two sentences
You > /wiki Retrieval-augmented generation
You > /ingest docs/handbook.md
You > /plugins
You > /web
```

### Click CLI

```bash
python -m mimir.cli.main info --model-size small
python -m mimir.cli.main chat --model-size tiny
python -m mimir.cli.main ingest data/raw/notes.txt
```

After installation, the `mimir` console script is also available:

```bash
mimir info --model-size tiny
```

### API examples

Non-streaming chat:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain RoPE in one paragraph."}
    ],
    "stream": false,
    "use_tools": false,
    "use_rag": false
  }'
```

Streaming chat:

```bash
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "List three properties of RMSNorm."}
    ],
    "stream": true
  }'
```

Ingest a document:

```bash
curl -X POST http://localhost:8000/api/rag/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Mimir is a full-stack AI system built from scratch.",
    "source_id": "project-notes"
  }'
```

Run sandboxed Python:

```bash
curl -X POST http://localhost:8000/api/sandbox/execute \
  -H "Content-Type: application/json" \
  -d '{"code": "print(6 * 7)", "timeout": 5}'
```

Search the web:

```bash
curl "http://localhost:8000/api/search?q=retrieval+augmented+generation"
```

---

## Configuration

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MIMIR_MODEL_PATH` | — | Local path to a Hugging Face-compatible model directory |
| `MIMIR_MODEL_ID` | — | Hugging Face model ID to download |
| `LOG_LEVEL` | `WARNING` | Backend log verbosity |
| `TOKENIZERS_PARALLELISM` | `false` | Set internally by the CLI |

Ports: backend `8000`, frontend `3000`. The web client expects the API at `http://127.0.0.1:8000`.

To use your own fine-tuned checkpoint, place a Hugging Face-format model directory at `checkpoints/mimir_tpu_v5e_checkpoint/` or set `MIMIR_MODEL_PATH`.

---

## Training

### 1. Prepare data

```bash
python data/prepare_data.py --source sample --out-dir data/processed
```

Or point `--source` at your own `.txt` corpus and optionally pass a trained SentencePiece model with `--tokenizer`.

### 2. Pretrain a custom model

```bash
python -m mimir.training.pretrain \
  --config tiny \
  --data data/processed/train.bin \
  --max-iters 2000
```

The trainer uses AdamW with decoupled weight decay, linear warmup, cosine decay, mixed precision on CUDA, gradient clipping, and periodic checkpointing.

### 3. Domain-specific training scripts

```bash
python scripts/train_shakespeare.py
python scripts/train_wikipedia.py
python scripts/train_alignment.py
```

These scripts load the corresponding pre-tokenized `.bin` files and configs, train on CPU or GPU, sample text during training, and save checkpoints.

### 4. Supervised fine-tuning

`mimir/training/finetune.py` exposes an `SFTTrainer` class with prompt masking. Import it from your own training script:

```python
from mimir.training.finetune import SFTTrainer
```

### 5. Kaggle TPU v5e-8

The `kaggle/` directory contains a standalone TPU kernel and the `scripts/train_kaggle_tpu.py` automation runner.

```bash
# Push the training kernel to Kaggle
python scripts/train_kaggle_tpu.py --push

# Check live status
python scripts/train_kaggle_tpu.py --status

# Download trained artifacts into checkpoints/
python scripts/train_kaggle_tpu.py --download
```

Kaggle credentials are required (see [Security Notes](#security-notes)).

---

## Testing

The project ships with **44 tests** across seven suites:

```bash
pytest -v
```

| Suite | Tests | Coverage |
| :--- | ---: | :--- |
| `test_model.py` | 11 | Shapes, RoPE, GQA, KV-cache consistency |
| `test_tokenizer.py` | 4 | BPE training, fallback encoding, chat templating |
| `test_agent.py` | 8 | Tool registry, executor, planner, ReAct loop |
| `test_memory.py` | 6 | Short-term, SQLite, vector search, RAG |
| `test_multimodal.py` | 6 | ViT patches, audio encoder, projector |
| `test_plugins.py` | 4 | Loader and built-in tools |
| `test_api.py` | 5 | Health, model info, chat, sandbox endpoints |

---

## Tech Stack

| Area | Tools |
| :--- | :--- |
| Language | Python 3.10+, TypeScript |
| ML | PyTorch, NumPy, Hugging Face Transformers, SentencePiece |
| Backend | FastAPI, Uvicorn, Pydantic v2, SSE-Starlette |
| CLI | Click, Rich |
| Frontend | Next.js 14, React 18, Tailwind CSS, Lucide icons |
| Perception | OpenCV, Pillow |
| Storage | SQLite, NumPy `.npy` persistence |
| Training | AdamW, AMP, cosine scheduling, PyTorch/XLA, PEFT LoRA |
| Testing | pytest, pytest-asyncio, httpx |

---

## Security Notes

- **Sandboxed execution is best-effort.** `CodeExecutor` and `/api/sandbox/execute` run Python in a subprocess, which is not a security boundary against hostile code. Never expose the sandbox or the API to untrusted networks without additional isolation (containers, seccomp, a dedicated worker, or WASM).
- **CORS is permissive** (`allow_origins=["*"]`) for local development. Restrict it before deploying.
- **Filesystem tools** can read local files. Run the service under a restricted account or container.
- **Never commit credentials.** Keep `kaggle.json`, Hugging Face tokens, and `.env` files out of version control.
- Model outputs may be incorrect or biased. The math router reduces arithmetic errors but does not guarantee factual accuracy.

---

## Roadmap

- [ ] Wire the neural ViT and audio encoders into the production multimodal path
- [ ] Add authentication and per-user memory isolation to the API
- [ ] Add Docker and Compose deployment files
- [ ] Support pluggable embedding backends and external vector databases
- [ ] Add a reproducible evaluation harness for factuality and instruction following
- [ ] Publish trained checkpoints and model cards

---

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/my-change`.
3. Keep changes consistent with existing style and add tests where appropriate.
4. Run `pytest -v` and `ruff check .`.
5. Open a pull request with a clear description and reproduction steps.

For large changes, please open an issue first to discuss the design.

---

## License

Released under the **MIT License**.

---

## Acknowledgements

- Norse mythology for the name and spirit of Mimir.
- The LLaMA, Mistral, and Gemma architecture papers for modern transformer design patterns.
- Hugging Face for `transformers` and the SmolLM2 model family.
- PyTorch, FastAPI, Next.js, Rich, and the open-source community.

<p align="center">
  <sub>Built with curiosity, from tensor math to streaming UI.</sub>
</p>
