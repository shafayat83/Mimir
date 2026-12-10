<div align="center">
  <img src="assets/banner.svg" alt="Mimir — Autonomous Neural Intelligence" width="100%" />
</div>

<div align="center">
  <img src="assets/typing.svg" alt="Autonomous Neural Intelligence" width="940" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.1+" />
  <img src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-14-000000?style=for-the-badge&logo=nextdotjs&logoColor=white" alt="Next.js 14" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Tests-44%20passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white" alt="44 tests passing" />
  <img src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="MIT License" />
  <img src="https://img.shields.io/badge/PRs-Welcome-8B5CF6?style=for-the-badge&logo=github&logoColor=white" alt="PRs welcome" />
</p>

<p align="center">
  <b>Mimir</b> is a full-stack AI system built from first principles — a custom decoder-only Transformer,<br />
  an autonomous ReAct agent, retrieval-augmented memory, multimodal perception, a Rich CLI,<br />
  a FastAPI backend, and a polished Next.js 14 web interface.
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-22D3EE?style=for-the-badge" alt="Quick Start" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Architecture-818CF8?style=for-the-badge" alt="Architecture" /></a>
  <a href="#model-zoo"><img src="https://img.shields.io/badge/Model_Zoo-C084FC?style=for-the-badge" alt="Model Zoo" /></a>
  <a href="#api-reference"><img src="https://img.shields.io/badge/API_Reference-0EA5E9?style=for-the-badge" alt="API Reference" /></a>
  <a href="#training"><img src="https://img.shields.io/badge/Training-10B981?style=for-the-badge" alt="Training" /></a>
</p>

---

<a id="toc"></a>

## 📖 Table of Contents

| Explore | Build |
| :--- | :--- |
| [✨ Overview](#overview) | [⚡ Quick Start](#quick-start) |
| [🚀 Features](#features) | [🖥️ Usage](#usage) |
| [🖼️ Screenshots](#screenshots) | [🔌 API Reference](#api-reference) |
| [🏗️ Architecture](#architecture) | [🏋️ Training](#training) |
| [🧠 Model Zoo](#model-zoo) | [🧩 Plugins](#plugins) |
| [📁 Repository Layout](#repository-layout) | [🧪 Testing](#testing) |
| [⚙️ Configuration](#configuration) | [🗺️ Roadmap](#roadmap) |
| [🤝 Contributing](#contributing) | [📜 License](#license) |

---

<a id="overview"></a>

## ✨ Overview

<img src="assets/logo.svg" width="76" align="left" hspace="16" vspace="4" alt="Mimir logo" />

> **Mímir** — in Norse mythology, the wisest of the gods, keeper of knowledge and counsel.
> Mimir the project inherits that mandate: one hackable codebase where **every layer of an AI
> system** — tokenizer, attention, training loop, agent, memory, API, and interface — is visible,
> testable, and yours to extend.

<br clear="left" />

Mimir is not just a thin wrapper around an API. It is a working laboratory for modern language-model
engineering: a clean PyTorch implementation of a LLaMA-style Transformer, a production-style
inference engine, an agent that can reason and call tools, a retrieval layer that grounds answers,
and two frontends that make the whole system feel like a product.

### What makes Mimir different?

| Principle | What it means in practice |
| :--- | :--- |
| **Built from scratch** | RMSNorm, RoPE, SwiGLU, grouped-query attention, KV caching, generation, tokenization, and training loops are implemented directly in `mimir/model` and `mimir/training`. No hidden framework magic. |
| **Agentic by design** | A ReAct-style loop plans, selects tools, executes Python in a sandbox, and returns a final answer. Tools are registered through a typed schema system. |
| **Grounded intelligence** | RAG ingestion, chunking, vector search, short-term conversation memory, and SQLite-backed long-term memory work together to keep answers contextual. |
| **Full stack** | The same core powers a Rich terminal, a FastAPI + SSE server, and a Next.js 14 web app with sessions, attachments, voice input, and code execution. |
| **Reproducible** | Factory presets from **2M to 14.6B parameters**, scripted data preparation, checkpointing, validation perplexity, and a 44-test suite. |
| **Extensible** | Plugins are first-class: drop a `MimirPlugin` subclass into a directory and its tools become available to the agent. |

---

<a id="features"></a>

## 🚀 Features

### 🧠 Neural core

- **Custom decoder-only Transformer** written in PyTorch — no `transformers` model required for the from-scratch path.
- **Modern architecture stack:** pre-norm RMSNorm, rotary position embeddings (RoPE), SwiGLU feed-forward layers, grouped-query attention (GQA), and optional weight tying.
- **Efficient inference:** KV cache, a `scaled_dot_product_attention` fast path when the attention shape allows it, top-k / top-p sampling, temperature scaling, repetition penalty, and stop-token handling.
- **Memory-aware training:** automatic mixed precision, gradient accumulation, gradient clipping, cosine learning-rate decay with warm-up, gradient checkpointing, and best-checkpoint tracking.
- **Multiple scales:** 11 factory presets, including a 1.56B TPU-oriented configuration and presets up to 14.6B parameters.

### 🤖 Autonomous agent

- **ReAct loop** — the model reasons, emits a structured `<action>` block, observes the tool result, and continues until it can answer.
- **Typed tool registry** — Python functions become JSON-schema tools automatically from type hints and docstrings.
- **Sandboxed execution** — generated Python runs in an isolated subprocess with a configurable timeout and captured stdout/stderr.
- **Planner primitives** — multi-step plans with pending / in-progress / completed / failed states and markdown rendering.

### 📚 Memory & knowledge

- **RAG pipeline** — sentence-aware chunking, deterministic hash embeddings, cosine-similarity retrieval, and prompt-context assembly.
- **Persistent vector store** — NumPy-backed, with JSON + NPY disk persistence and no mandatory compiled database dependency.
- **Short-term memory** — bounded conversation history that keeps the active context focused.
- **Long-term memory** — SQLite key-value records with categories, metadata, keyword search, and updates.
- **Live knowledge tools** — Wikipedia search and summaries, DuckDuckGo web search, date/time, calculator, and file management.

### 👁️ Multimodal perception

- **Image understanding** — dimensions, aspect ratio, composition, dominant color palette, lighting analysis, and Haar-cascade face detection.
- **Video understanding** — duration, resolution, frame-rate estimation, temporal scene breakdowns, motion dynamics, and keyframe sampling.
- **Trainable encoders** — a Vision Transformer and audio encoder with MLP projectors into the language-model embedding space, following the LLaVA / PaliGemma pattern.

### 🖥️ Interfaces

- **Rich CLI** — stylized banner, live model telemetry, markdown rendering, command palette, and token streaming.
- **FastAPI server** — REST endpoints, server-sent events for token streaming, CORS for the local frontend, and automatic OpenAPI docs at `/docs`.
- **Next.js 14 web app** — dark, responsive chat UI with session history, message editing and regeneration, deep-reasoning mode, attachments, voice dictation, custom system prompts, personal memory, and one-click Python sandbox execution.

### 🏋️ Training & scale

- **Pretraining** on memory-mapped binary token shards for high-throughput data loading.
- **SFT alignment** on ChatML-formatted instruction data with prompt masking, so loss is computed only on assistant responses.
- **Domain recipes** for Shakespeare, Wikipedia/dialogue, and multi-domain instruction alignment.
- **TPU v5e-8 workflow** — notebook, Kaggle kernel, and push / monitor / download automation.
- **Observability** — loss, smoothed loss, learning rate, tokens/sec, validation loss, perplexity, and live generation samples.

### 🧩 Extensible plugins

- Clean `MimirPlugin` lifecycle (`on_load` / `on_unload`).
- Automatic discovery from a directory.
- Built-in plugins: calculator, date/time, file manager, web search, Wikipedia.
- Every plugin contributes tools to the same agent registry used by the CLI and API.

---

<a id="screenshots"></a>

## 🖼️ Screenshots

<p align="center">
  <img src="assets/mimir_web_ui.png" alt="Mimir Next.js web interface" width="820" />
</p>

<p align="center">
  <sub><b>Next.js 14 web interface</b> — streaming answers, session history, deep-reasoning mode, attachments, voice input, and sandboxed code execution.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/mimir_cli_banner.png" alt="Mimir CLI startup" />
      <br />
      <sub><b>Rich CLI startup</b> — model telemetry, plugin loading, and command palette.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/mimir_web_interface.png" alt="Mimir CLI conversation" />
      <br />
      <sub><b>Streaming conversation</b> — markdown answers, tool output, and knowledge retrieval.</sub>
    </td>
  </tr>
</table>

<details>
  <summary><b>More screenshots</b></summary>
  <br />
  <p align="center">
    <img src="assets/mimir_chat_sample.jpg" alt="Mimir chat sample" width="900" />
  </p>
  <p align="center">
    <sub><b>Prompt routing in action</b> — arithmetic and intent fast-paths before neural generation.</sub>
  </p>
</details>

---

<a id="architecture"></a>

## 🏗️ Architecture

Mimir is organized as a layered system: interfaces on top, a FastAPI service layer in the middle,
and a self-contained intelligence core underneath.

```mermaid
flowchart TB
    subgraph Clients["Interfaces"]
        direction LR
        W["Next.js 14 Web UI"]
        C["Rich CLI"]
        X["HTTP / SSE Clients"]
    end

    subgraph API["FastAPI Service Layer"]
        direction LR
        CHAT["/api/chat"]
        MODEL["/api/model"]
        RAGAPI["/api/rag/ingest"]
        PLUG["/api/plugins"]
        SAND["/api/sandbox/execute"]
        MMAPI["/api/multimodal/process"]
        SEARCH["/api/search"]
    end

    subgraph Core["Mimir Intelligence Core"]
        direction LR
        SC["Service Container"]
        PE["Pretrained Engine<br/>135M-class"]
        MT["Custom Mimir Transformer<br/>2M → 14.6B presets"]
        AG["ReAct Agent<br/>planner + executor"]
        MEM["Memory<br/>RAG + vector store + SQLite"]
        PL["Plugin Registry<br/>calculator · files · web · wiki"]
        MM["Multimodal Engine<br/>images · video"]
    end

    W --> CHAT
    C --> AG
    X --> CHAT
    CHAT --> SC
    MODEL --> SC
    RAGAPI --> MEM
    PLUG --> PL
    SAND --> AG
    MMAPI --> MM
    SEARCH --> PL
    SC --> PE
    SC --> MT
    SC --> AG
    SC --> MEM
    SC --> PL
    SC --> MM
    AG --> PL
    AG --> MEM
    CHAT --> AG
    CHAT --> MEM
    CHAT --> MM
```

### Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant UI as Web UI / CLI
    participant API as FastAPI
    participant MM as Multimodal Engine
    participant RAG as RAG Engine
    participant AG as ReAct Agent
    participant LLM as Mimir Model

    U->>UI: Prompt + optional media
    UI->>API: POST /api/chat
    API->>MM: Analyze attachments
    MM-->>API: Visual perception report
    API->>RAG: Retrieve relevant chunks
    RAG-->>API: Top-k context
    API->>AG: Run reasoning loop
    AG->>LLM: Generate / request tool call
    LLM-->>AG: Tokens or tool action
    AG-->>API: Final response
    loop Streaming
        API-->>UI: SSE token events
    end
    UI-->>U: Rendered markdown
```

### Neural stack

```text
Token IDs
   │
   ▼
Token Embedding
   │
   ▼
┌──────────────────────────────────────────────────────────────┐
│  N × Transformer Block                                       │
│                                                              │
│   x ─► RMSNorm ─► GQA + RoPE ─► Residual ─┐                  │
│                                           ├─► RMSNorm ─► SwiGLU ─► Residual ─► out
│                                           ┘                  │
└──────────────────────────────────────────────────────────────┘
   │
   ▼
Final RMSNorm ─► LM Head (optionally tied) ─► Logits
```

| Component | Implementation | Why it matters |
| :--- | :--- | :--- |
| Normalization | **RMSNorm** | Cheaper than LayerNorm and stable at scale. |
| Position encoding | **RoPE** with configurable theta | Relative-position awareness and long-context extension. |
| Attention | **Grouped-Query Attention** | Fewer KV heads → smaller cache and faster inference. |
| Feed-forward | **SwiGLU** | Better quality per parameter than a ReLU MLP. |
| Generation | **KV cache + top-k/top-p + repetition penalty** | Fast, coherent autoregressive decoding. |
| Training | **AMP / bf16 + accumulation + cosine LR + clipping** | Efficient, stable optimisation on limited hardware. |
| Serving | **PyTorch fused attention fast path when the shape allows** | FlashAttention-style speed without a hard dependency. |

---

<a id="model-zoo"></a>

## 🧠 Model Zoo

Every preset is a validated `MimirConfig` with architecture and training hyperparameters. Parameter
counts below are generated by `MimirConfig.estimate_params()` and are architecture estimates, not
downloaded checkpoint sizes.

| Preset | Parameters | Layers | Width | Heads (KV) | Context | Intended use |
| :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| `shakespeare` | **2.36M** | 4 | 192 | 6 (2) | 256 | Literary style, tiny experiments |
| `wikipedia` | **1.97M** | 4 | 192 | 6 (2) | 128 | Knowledge & dialogue prototype |
| `aligned` | **5.57M** | 6 | 256 | 8 (2) | 256 | ChatML SFT alignment |
| `tiny` | **11.54M** | 6 | 256 | 8 (2) | 4,096 | Unit tests, fast prototyping |
| `small` | **100.09M** | 12 | 768 | 12 (4) | 2,048 | GPT-2-small-class baseline |
| `medium` | **397.72M** | 24 | 1,024 | 16 (4) | 2,048 | Mid-scale experiments |
| `large` | **1.15B** | 24 | 2,048 | 32 (8) | 4,096 | Single-node frontier experiments |
| `tpu_v5e` | **1.56B** | 24 | 2,048 | 32 (8) | 8,192 | TPU v5e-8 recipe |
| `tpu_max` | **14.62B** | 40 | 5,120 | 40 (8) | 32,768 | Multi-pod maximum scale |

<details>
  <summary><b>Full preset catalogue</b></summary>
  <br />

| Preset | Parameters | Vocabulary | Context | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `shakespeare` | 2.36M | 4,096 | 256 | Tuned for the Complete Works |
| `wikipedia` | 1.97M | 2,048 | 128 | Tuned for Wikipedia + dialogue |
| `aligned` | 5.57M | 4,096 | 256 | ChatML SFT alignment |
| `tiny` | 11.54M | 32,000 | 4,096 | Tests and prototyping |
| `small` | 100.09M | 32,000 | 2,048 | GPT-2 small class |
| `medium` | 397.72M | 32,000 | 2,048 | GPT-2 medium class |
| `large` | 1.15B | 32,000 | 4,096 | ~1B scale |
| `tpu_v5e` | 1.56B | 49,152 | 8,192 | TPU-oriented GQA config |
| `xlarge` | 3.21B | 128,256 | 8,192 | Extended context and vocabulary |
| `ultra` | 7.50B | 128,256 | 16,384 | Frontier-scale custom model |
| `tpu_max` | 14.62B | 151,936 | 32,768 | Multi-pod TPU scale |

</details>

### Pretrained engine

For fluent, production-style conversation, Mimir can load a Hugging Face-compatible instruction
checkpoint through `MimirPretrainedModel`. The engine auto-discovers local weights, applies the
ChatML chat template, and streams tokens to the CLI or web UI.

| Property | Value |
| :--- | :--- |
| Engine | `mimir.model.pretrained.MimirPretrainedModel` |
| Default local checkpoint | `checkpoints/mimir_135m/` |
| Fallback model | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Reported size | ≈ **134.5M** parameters |
| Vocabulary | **49,152** tokens |
| Chat template | ChatML (`<|im_start|>` / `<|im_end|>`) |
| Context | Checkpoint-defined (2,048 in the bundled config) |
| Streaming | Token-by-token SSE and CLI streaming |
| Fallback checkpoints | `mimir_aligned`, `mimir_wikipedia`, `mimir_shakespeare` |

---

<a id="repository-layout"></a>

## 📁 Repository Layout

```text
Mimir/
├── main.py                     # Unified CLI: banner, agent, /web launcher, fast paths
├── pyproject.toml              # Package metadata, dependencies, pytest/ruff config
├── LICENSE                     # MIT
│
├── mimir/
│   ├── agent/                  # ReAct loop, planner, tool registry, sandbox executor
│   ├── api/                    # FastAPI server and Pydantic schemas
│   ├── cli/                    # Rich CLI entry points
│   ├── memory/                 # RAG, vector store, short-term and long-term memory
│   ├── model/                  # Transformer, attention, tokenizer, generation, multimodal
│   ├── multimodal/             # Image and video perception engine
│   ├── plugins/                # Plugin base, loader, and built-in tools
│   └── training/               # Pretraining, fine-tuning, datasets, utilities
│
├── web/                        # Next.js 14 + Tailwind CSS chat application
├── scripts/                    # Data prep, training, server, Kaggle/TPU automation
├── notebooks/                  # TPU v5e-8 training notebook
├── tests/                      # 44-test suite across model, agent, API, memory, plugins
├── assets/                     # Banner, logo, CLI and web screenshots
├── kaggle/                     # Kaggle kernel definition and TPU run artifacts
├── checkpoints/                # Local weights (gitignored)
└── data/                       # Raw and processed corpora (gitignored)
```

> **Large files stay local.** `checkpoints/`, `data/raw/`, `data/processed/`, and model binaries are
> intentionally ignored by git. Bring your own weights or let Mimir fall back to the public
> instruction checkpoint.

---

<a id="quick-start"></a>

## ⚡ Quick Start

### Prerequisites

| Requirement | Recommended |
| :--- | :--- |
| Python | **3.10+** (3.11 or 3.12 recommended) |
| Node.js | **18.17+** for the web UI |
| PyTorch | **2.1+** (CUDA optional) |
| Disk | ~1–2 GB for dependencies; model weights extra |
| OS | Windows, macOS, or Linux |

### 1. Clone

```bash
git clone https://github.com/shafayat8/Mimir.git
cd Mimir
```

> Using a fork? Replace `shafayat8` with your own GitHub handle.

### 2. Create an environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If script execution is blocked, use `.venv\Scripts\activate.bat` or allow the current process with
`Set-ExecutionPolicy -Scope Process Bypass`.

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install the Python package

```bash
python -m pip install --upgrade pip
pip install -e .
```

For development tools and the test suite:

```bash
pip install -e ".[dev]"
```

Optional CUDA / FlashAttention extra:

```bash
pip install -e ".[cuda]"
```

### 4. Install the web UI

```bash
cd web
npm install
npm run build
cd ..
```

### 5. Launch

```bash
python main.py
```

`main.py` starts the interactive CLI, boots the FastAPI backend on **port 8000**, and exposes the
`/web` command. Type `/web` to launch the Next.js UI and open it in your browser.

| Goal | Command |
| :--- | :--- |
| Full experience: CLI + API + `/web` launcher | `python main.py` |
| API server only (`0.0.0.0:8000`) | `python scripts/server.py` |
| Classic Rich chat | `python scripts/chat.py` |
| Packaged entry points | `mimir info`, `mimir chat`, `mimir ingest <path>` |
| Next.js development server | `cd web && npm run dev` |
| Interactive API docs | <http://localhost:8000/docs> |

### Model resolution

Mimir looks for its neural core in this order:

1. `MIMIR_MODEL_PATH` environment variable
2. `MIMIR_MODEL_ID` environment variable
3. `checkpoints/mimir_tpu_v5e_checkpoint/`
4. `checkpoints/mimir_135m/`
5. `HuggingFaceTB/SmolLM2-135M-Instruct` (downloaded on demand)

> On first run, Mimir may download the fallback instruction model. Set `MIMIR_MODEL_PATH` to a local
> checkpoint to stay fully offline.

---

<a id="usage"></a>

## 🖥️ Usage

### CLI

Once `python main.py` is running, use the built-in command palette:

| Command | Description |
| :--- | :--- |
| `/web` | Start the FastAPI backend + Next.js UI and open the browser |
| `/wiki <topic>` | Search English Wikipedia and print a markdown summary |
| `/plugins` | Show active plugins and their registered tools |
| `/ingest <file-or-directory>` | Ingest documents into the RAG vector memory |
| `/clear` | Clear the terminal and redraw the banner |
| `/help` | Show the command palette |
| `/exit` | Shut down the session |

Normal messages are routed through fast arithmetic and conversational-intent checks first, then
through RAG context and the selected model engine. Answers stream token by token.

### Web interface

The Next.js app (`web/`) provides:

- A polished dark chat experience with streaming markdown.
- Persistent session history, session rename, and session deletion.
- **Chat Standard** and **Deep Reasoning** modes.
- Message editing and regeneration.
- Image, video, and document attachments with multimodal reports.
- Voice dictation through the Web Speech API (Chrome, Edge, Safari).
- Custom system instructions, user name, and personal memory.
- One-click copy and sandbox execution for Python code blocks.
- Memory export as JSON.

### Python API

**Use the pretrained engine**

```python
from mimir.model.pretrained import MimirPretrainedModel

engine = MimirPretrainedModel()  # auto-discovers local weights
answer = engine.generate(
    "Explain rotary position embeddings like I'm five.",
    max_new_tokens=160,
)
print(answer)
```

**Build a custom Transformer**

```python
from mimir.model.config import MimirConfig
from mimir.model.generate import GenerationConfig, MimirGenerator
from mimir.model.tokenizer import MimirTokenizer
from mimir.model.transformer import MimirModel

config = MimirConfig.small()
model = MimirModel(config).eval()
tokenizer = MimirTokenizer()
generator = MimirGenerator(model, tokenizer)

output = generator.generate(
    "Once upon a time",
    config=GenerationConfig(max_new_tokens=64, temperature=0.8, top_k=40),
)
print(output.text)
```

> The from-scratch preset above is randomly initialised until you train or load a checkpoint.
> Use `MimirPretrainedModel` for an out-of-the-box conversational model.

---

<a id="api-reference"></a>

## 🔌 API Reference

Start the server with `python scripts/server.py` (or let `main.py` boot it automatically).
Interactive OpenAPI documentation is available at **`/docs`**.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Liveness probe |
| `GET` | `/api/model` | Model family, parameter count, dimensions, device |
| `GET` | `/api/plugins` | Installed plugins and their tools |
| `POST` | `/api/rag/ingest` | Chunk and index text into the vector store |
| `POST` | `/api/multimodal/process` | Analyze an image or video attachment |
| `POST` | `/api/chat` | Chat completion; SSE streaming when `stream: true` |
| `POST` | `/api/sandbox/execute` | Execute Python in an isolated subprocess |
| `GET` | `/api/search?q=...` | Web search convenience endpoint |
| `POST` | `/api/search` | Web search with a JSON body |

### Streaming chat

```bash
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain RoPE in one paragraph."}
    ],
    "stream": true,
    "use_rag": true,
    "use_tools": true
  }'
```

The response is a server-sent event stream of JSON objects:

```json
{"type": "start", "query": "...", "mode": "standard"}
{"type": "token", "content": "Rotary "}
{"type": "token", "content": "position "}
{"type": "end", "finish_reason": "stop"}
```

### Non-streaming chat

Set `"stream": false` to receive a single `ChatResponse` with the assistant message,
finish reason, and token count.

### Sandbox execution

```bash
curl -X POST http://localhost:8000/api/sandbox/execute \
  -H "Content-Type: application/json" \
  -d '{"code": "print(sum(range(10)))", "timeout": 5}'
```

> The sandbox is a subprocess with a timeout and captured output. It is a convenience boundary for
> local experimentation, not a hardened security container. Do not expose it to untrusted users.

---

<a id="training"></a>

## 🏋️ Training

Mimir ships the full path from raw text to a conversational checkpoint.

### Alignment pipeline

| Stage | Script | Output |
| :--- | :--- | :--- |
| Curate instruction data | `python scripts/download_alignment_datasets.py` | Normalized ChatML records |
| Tokenize to memory-mapped shards | `python scripts/tokenize_alignment.py` | `data/processed/align_{train,val}.bin` |
| Train SFT alignment | `python scripts/train_alignment.py` | `checkpoints/mimir_aligned*.pt` |
| Monitor | Training loop logs | Loss, perplexity, tokens/sec, live samples |

```bash
python scripts/download_alignment_datasets.py
python scripts/tokenize_alignment.py
python scripts/train_alignment.py
```

### Domain recipes

| Corpus | Script | Focus |
| :--- | :--- | :--- |
| Complete Works of Shakespeare | `scripts/train_shakespeare.py` | Literary style and small-scale pretraining |
| English Wikipedia + dialogue | `scripts/train_wikipedia.py` | Knowledge and organized markdown answers |
| GPT-4-LLM / Alpaca GPT-4 | `scripts/download_alignment_datasets.py` | Detailed instruction following |
| Databricks Dolly-15K | `scripts/download_alignment_datasets.py` | Open/closed QA, summarization, brainstorming |
| CodeAlpaca-20K | `scripts/download_alignment_datasets.py` | Python and programming tasks |
| SmolLM2-135M-Instruct | `MimirPretrainedModel` | Production-grade starting point |

> The Shakespeare, Wikipedia, and alignment training scripts expect their corresponding tokenized
> shards and SentencePiece models in `data/processed/`. Run the data preparation and tokenization
> steps first.

### Training features

- Memory-mapped `PretrainDataset` for low-overhead random access.
- ChatML SFT dataset with prompt masking for assistant-only loss.
- AdamW with decoupled weight decay and parameter-group separation.
- Cosine learning-rate schedule with linear warm-up.
- Automatic mixed precision (bf16/fp16) and gradient accumulation.
- Gradient clipping, validation loss, perplexity tracking, and best-checkpoint saving.
- Live generation samples during training to watch linguistic convergence.

### Google Cloud TPU v5e-8

The repository includes an end-to-end TPU workflow:

```bash
# Push the Kaggle kernel and start TPU training
python scripts/train_kaggle_tpu.py --push --monitor

# Check live status
python scripts/train_kaggle_tpu.py --status

# Download trained artifacts into checkpoints/
python scripts/train_kaggle_tpu.py --download
```

Relevant files:

- `notebooks/Mimir_TPU_v5e_8_Training.ipynb`
- `kaggle/mimir-tpu-v5e-8-training/`
- `scripts/train_kaggle_tpu.py`

TPU training is an advanced, experimental path. Batch size, sequence length, rematerialization, and
gradient accumulation must be tuned to the target HBM budget.

### Data preparation

For a generic text corpus:

```bash
python data/prepare_data.py --source path/to/corpus.txt --out-dir data/processed
```

This produces memory-mapped `train.bin` and `val.bin` shards, optionally using a SentencePiece
tokenizer model.

---

<a id="plugins"></a>

## 🧩 Plugins

Plugins give the agent new capabilities. Subclass `MimirPlugin`, return `ToolDefinition` objects, and
register the plugin with the loader.

```python
from mimir.agent.tools import ToolDefinition
from mimir.plugins.base import MimirPlugin


class WeatherPlugin(MimirPlugin):
    @property
    def name(self) -> str:
        return "weather"

    @property
    def description(self) -> str:
        return "Look up current weather for a city."

    def get_tools(self) -> list[ToolDefinition]:
        def get_weather(city: str) -> str:
            """Return the current weather for a city."""
            return f"Sunny, 24°C in {city}."

        return [
            ToolDefinition(
                name="get_weather",
                description="Get current weather for a city.",
                parameters_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
                fn=get_weather,
            )
        ]
```

```python
from mimir.agent.tools import ToolRegistry
from mimir.plugins.loader import PluginLoader

registry = ToolRegistry()
loader = PluginLoader(registry)
loader.load_plugin(WeatherPlugin())
```

The agent can now discover and call `get_weather` through its normal ReAct loop. Built-in plugins
live in `mimir/plugins/builtin/` and serve as reference implementations.

---

<a id="testing"></a>

## 🧪 Testing

```bash
pytest -q
```

```text
44 passed, 5 warnings in 108.88s
```

| Suite | Coverage |
| :--- | :--- |
| `test_model.py` | Config validation, RMSNorm, SwiGLU, RoPE, GQA, KV cache, generation |
| `test_tokenizer.py` | SentencePiece loading, encoding, decoding, chat formatting |
| `test_agent.py` | Tool registry, action parsing, ReAct loop, sandbox execution |
| `test_memory.py` | Chunking, embeddings, vector search, short/long-term memory |
| `test_plugins.py` | Plugin lifecycle, registration, unloading, discovery |
| `test_api.py` | Health, model status, chat, plugins, ingestion, sandbox |
| `test_multimodal.py` | Vision encoder, audio encoder, projectors, unified forward pass |

Linting and formatting configuration live in `pyproject.toml` (Ruff, 100-character line length).

```bash
ruff check .
```

---

<a id="configuration"></a>

## ⚙️ Configuration

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `MIMIR_MODEL_PATH` | Local HF-compatible checkpoint directory | Auto-discovered |
| `MIMIR_MODEL_ID` | Hugging Face model ID | Unset (falls back to `HuggingFaceTB/SmolLM2-135M-Instruct`) |
| `LOG_LEVEL` | Logging verbosity | `ERROR` in the interactive CLI |
| `HF_TOKEN` | Optional Hugging Face token for higher rate limits | Unset |
| `TOKENIZERS_PARALLELISM` | Set to `false` by `main.py` to quiet tokenizer warnings | `false` |

### Security

- **Never commit `kaggle.json`.** It contains Kaggle API credentials and is now ignored by git.
- Keep `.env`, `.env.local`, and local checkpoints out of version control.
- The `/api/sandbox/execute` endpoint is intended for local, trusted use only.
- The FastAPI server enables permissive CORS for local development. Restrict origins before
  exposing it publicly.

---

<a id="roadmap"></a>

## 🗺️ Roadmap

- [x] Custom decoder-only Transformer with RoPE, RMSNorm, SwiGLU, and GQA
- [x] Pretraining, SFT alignment, checkpointing, and validation metrics
- [x] ReAct agent with typed tools and sandboxed Python execution
- [x] RAG memory, vector store, and plugin system
- [x] FastAPI SSE backend, Rich CLI, and Next.js 14 web UI
- [x] Image and video perception engine
- [x] TPU v5e-8 training notebook and Kaggle automation
- [ ] Native multimodal projector training at scale
- [ ] LoRA / QLoRA fine-tuning recipes
- [ ] Docker Compose and one-command deployment
- [ ] Benchmark suite for reasoning, knowledge, and code
- [ ] Multi-GPU and multi-host training recipes

Have an idea that belongs here? Open an issue or a discussion.

---

<a id="contributing"></a>

## 🤝 Contributing

Contributions are welcome — from typo fixes to new plugins, training recipes, and UI polish.

1. **Fork** the repository and create a feature branch.
2. **Keep changes focused** and consistent with the existing module structure.
3. **Add tests** for new model, agent, memory, plugin, or API behaviour.
4. **Run the suite** before opening a pull request:

   ```bash
   pytest -q
   ruff check .
   ```

5. **Describe the change** clearly: what problem it solves, how it was tested, and any trade-offs.

For larger architectural changes, please open an issue first so the design can be discussed before
implementation.

---

<a id="license"></a>

## 📜 License

Released under the **MIT License**. See [LICENSE](LICENSE) for the full text.

You are free to use, modify, and distribute this project, including commercially, provided the
copyright notice and permission notice are retained.

---

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

Mimir stands on the shoulders of excellent open research and open-source engineering:

- **LLaMA / Mistral / Gemma** for popularising the modern decoder-only Transformer stack.
- **RoFormer** (Su et al., 2021) for rotary position embeddings.
- **GQA** (Ainslie et al., 2023) for grouped-query attention.
- **SwiGLU** and the PaLM/LLaMA line of work for gated feed-forward layers.
- **SmolLM2** for a strong, compact instruction checkpoint.
- **PyTorch**, **SentencePiece**, **FastAPI**, **Pydantic**, **Next.js**, **Tailwind CSS**, **Rich**, and **Lucide** for the foundations.

And to everyone who believes AI systems should be understandable, inspectable, and built — not just
consumed. This project is for you.

---

<div align="center">
  <img src="assets/footer.svg" width="100%" alt="" />
  <sub>Built with curiosity, discipline, and a refusal to treat AI as a black box.</sub>
  <br /><br />
  <b>Mimir</b> · <i>Wisdom, engineered from first principles.</i>
  <br />
  <sub>© 2026 Shafayat · MIT License</sub>
</div>
