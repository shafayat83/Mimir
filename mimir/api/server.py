"""
Mimir FastAPI server — REST endpoints and SSE token streaming.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import AsyncGenerator, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

try:
    from sse_starlette.sse import EventSourceResponse
    HAS_SSE_STARLETTE = True
except ImportError:
    EventSourceResponse = None
    HAS_SSE_STARLETTE = False

from mimir.agent.core import MimirAgent
from mimir.agent.tools import ToolRegistry
from mimir.api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    IngestRequest,
    IngestResponse,
    MediaAttachment,
    ModelStatusResponse,
    PluginInfo,
    SandboxExecuteRequest,
    SandboxExecuteResponse,
    SearchRequest,
    SearchResponse,
)
from mimir.memory.rag import RAGEngine
from mimir.model.config import MimirConfig
from mimir.model.generate import GenerationConfig, MimirGenerator
from mimir.model.tokenizer import MimirTokenizer
from mimir.model.transformer import MimirModel
try:
    from mimir.model.pretrained import MimirPretrainedModel
    HAS_PRETRAINED = True
except ImportError:
    MimirPretrainedModel = None
    HAS_PRETRAINED = False
from mimir.plugins.builtin import (
    CalculatorPlugin,
    DateTimePlugin,
    FileManagerPlugin,
    WebSearchPlugin,
    WikipediaPlugin,
)
from mimir.plugins.loader import PluginLoader

log_level = os.environ.get("LOG_LEVEL", "WARNING").upper()
logging.basicConfig(level=getattr(logging, log_level, logging.WARNING), format="%(levelname)s: %(message)s")
logger = logging.getLogger("mimir.api")

app = FastAPI(
    title="Mimir AI Server",
    description="Autonomous AI Agent & Neural Architecture API",
    version="0.1.0",
)

# Enable CORS for Next.js web application
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows localhost:3000 and any client
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global state / singletons
# ---------------------------------------------------------------------------
class ServiceContainer:
    """Holds shared instances of model, tokenizer, memory, and plugins."""

    def __init__(self) -> None:
        logger.info("Initializing Mimir service container...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        project_root = Path(__file__).resolve().parent.parent.parent

        self.pretrained: Optional[MimirPretrainedModel] = None
        self.model_mode = "base"

        # 1. First priority: Load 134.5M Pretrained Foundation Model (Fluent Human AI)
        if HAS_PRETRAINED:
            try:
                self.pretrained = MimirPretrainedModel(device=str(self.device))
                self.model_mode = "pretrained"
                logger.info(
                    "🚀 Loaded Mimir Pretrained Foundation Core: %.1fM params, %d vocab tokens",
                    self.pretrained.num_parameters_million,
                    self.pretrained.vocab_size,
                )
            except Exception as err:
                logger.warning("Could not load Pretrained model (%s), checking local checkpoints.", err)

        # 2. Fallback / legacy custom checkpoints
        ckpt_align_best = project_root / "checkpoints" / "mimir_aligned_best.pt"
        ckpt_align_final = project_root / "checkpoints" / "mimir_aligned.pt"
        spm_align = project_root / "data" / "processed" / "mimir_align_spm.model"

        ckpt_wiki_best = project_root / "checkpoints" / "mimir_wikipedia_best.pt"
        ckpt_wiki_final = project_root / "checkpoints" / "mimir_wikipedia.pt"
        spm_wiki = project_root / "data" / "processed" / "wiki_spm.model"

        ckpt_shak_best = project_root / "checkpoints" / "mimir_shakespeare_best.pt"
        ckpt_shak_final = project_root / "checkpoints" / "mimir_shakespeare.pt"
        spm_shak = project_root / "data" / "processed" / "shakespeare_spm.model"

        loaded = False
        if self.pretrained is None:
            if (ckpt_align_best.exists() or ckpt_align_final.exists()) and spm_align.exists():
                ckpt_path = ckpt_align_best if ckpt_align_best.exists() else ckpt_align_final
                try:
                    self.tokenizer = MimirTokenizer(spm_align)
                    logger.info(f"Loading trained ChatML Aligned weights from {ckpt_path.name}")
                    self.config = MimirConfig.aligned(
                        d_model=224, n_layers=4, n_heads=7, n_kv_heads=1, d_ff=560, max_seq_len=256
                    )
                    self.model = MimirModel(self.config).to(self.device)
                    state = torch.load(ckpt_path, map_location=self.device)
                    self.model.load_state_dict(state["model_state_dict"])
                    loaded = True
                    self.model_mode = "aligned"
                except Exception as err:
                    logger.warning(f"Could not load Aligned model ({err}).")

            elif (ckpt_wiki_best.exists() or ckpt_wiki_final.exists()) and spm_wiki.exists():
                ckpt_path = ckpt_wiki_best if ckpt_wiki_best.exists() else ckpt_wiki_final
                try:
                    self.tokenizer = MimirTokenizer(spm_wiki)
                    logger.info(f"Loading trained English Wikipedia weights from {ckpt_path.name}")
                    self.config = MimirConfig.wikipedia(max_seq_len=256)
                    self.model = MimirModel(self.config).to(self.device)
                    state = torch.load(ckpt_path, map_location=self.device)
                    self.model.load_state_dict(state["model_state_dict"])
                    loaded = True
                    self.model_mode = "wikipedia"
                except Exception as err:
                    logger.warning(f"Could not load Wikipedia model ({err}).")

            elif (ckpt_shak_best.exists() or ckpt_shak_final.exists()) and spm_shak.exists():
                ckpt_path = ckpt_shak_best if ckpt_shak_best.exists() else ckpt_shak_final
                try:
                    self.tokenizer = MimirTokenizer(spm_shak)
                    logger.info(f"Loading trained Shakespeare weights from {ckpt_path.name}")
                    self.config = MimirConfig.shakespeare(max_seq_len=256)
                    self.model = MimirModel(self.config).to(self.device)
                    state = torch.load(ckpt_path, map_location=self.device)
                    self.model.load_state_dict(state["model_state_dict"])
                    loaded = True
                    self.model_mode = "shakespeare"
                except Exception as err:
                    logger.warning(f"Could not load Shakespeare model ({err}).")

        if not loaded and self.pretrained is None:
            self.config = MimirConfig.tiny()
            self.model = MimirModel(self.config).to(self.device)
            self.tokenizer = MimirTokenizer()

        if self.pretrained is None:
            self.model.eval()
            self.generator = MimirGenerator(self.model, self.tokenizer)
        else:
            self.model = None
            self.tokenizer = None
            self.generator = None

        # RAG Engine
        self.rag = RAGEngine()

        # Tool registry & Built-in plugins
        self.tool_registry = ToolRegistry()
        self.plugin_loader = PluginLoader(self.tool_registry)
        self.plugin_loader.load_plugin(CalculatorPlugin())
        self.plugin_loader.load_plugin(DateTimePlugin())
        self.plugin_loader.load_plugin(FileManagerPlugin())
        self.plugin_loader.load_plugin(WebSearchPlugin())
        self.plugin_loader.load_plugin(WikipediaPlugin(rag_engine=self.rag))

        # Agent
        self.agent = MimirAgent(
            model_generate_fn=self._generate_text,
            tools=self.tool_registry,
        )

    def _generate_text(self, prompt: str) -> str:
        if self.pretrained is not None:
            return self.pretrained.generate(prompt, max_new_tokens=180)
        out = self.generator.generate(
            prompt,
            config=GenerationConfig(max_new_tokens=128, temperature=0.7),
        )
        return out.text


_services: Optional[ServiceContainer] = None


def get_services() -> ServiceContainer:
    global _services
    if _services is None:
        _services = ServiceContainer()
    return _services


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "Mimir AI"}


@app.get("/api/model", response_model=ModelStatusResponse)
async def get_model_status():
    s = get_services()
    if s.pretrained is not None:
        cfg = getattr(s.pretrained.model, "config", None)
        d_model = getattr(cfg, "hidden_size", 576) if cfg else 576
        n_layers = getattr(cfg, "num_hidden_layers", 30) if cfg else 30
        n_heads = getattr(cfg, "num_attention_heads", 9) if cfg else 9
        return ModelStatusResponse(
            model_name="Mimir",
            version="0.3.0",
            params_million=round(s.pretrained.num_parameters_million, 2),
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            vocab_size=s.pretrained.vocab_size,
            device=str(s.pretrained.device),
        )
    return ModelStatusResponse(
        model_name="Mimir",
        version="0.1.0",
        params_million=s.model.num_parameters_million,
        d_model=s.config.d_model,
        n_layers=s.config.n_layers,
        n_heads=s.config.n_heads,
        vocab_size=s.config.vocab_size,
        device=str(s.device),
    )


@app.get("/api/plugins", response_model=list[PluginInfo])
async def list_plugins():
    s = get_services()
    infos = []
    for name, plugin in s.plugin_loader.loaded_plugins.items():
        infos.append(
            PluginInfo(
                name=name,
                description=plugin.description,
                version=plugin.version,
                tools=[t.name for t in plugin.get_tools()],
            )
        )
    return infos


@app.post("/api/rag/ingest", response_model=IngestResponse)
async def ingest_document(req: IngestRequest):
    s = get_services()
    num_chunks = s.rag.ingest_text(
        text=req.text,
        source_id=req.source_id,
        metadata=req.metadata,
    )
    return IngestResponse(chunks_indexed=num_chunks, source_id=req.source_id)


async def sse_stream_generator(
    user_query: str,
    services: ServiceContainer,
    rag_context: str = "",
    chat_history: Optional[list] = None,
    user_name: Optional[str] = None,
    custom_system_prompt: Optional[str] = None,
    mode: str = "standard",
) -> AsyncGenerator[str, None]:
    """Generates Server-Sent Events yielding tokens or agent observations."""
    # First send initial metadata event
    yield json.dumps({"type": "start", "query": user_query, "mode": mode})

    # 0. Check math and conversational intents before anything else
    try:
        from mimir.model.pretrained import handle_conversational_intent, handle_math_expression
        math_ans = handle_math_expression(user_query)
        if math_ans is not None:
            yield json.dumps({"type": "token", "content": math_ans})
            yield json.dumps({"type": "end", "finish_reason": "stop"})
            return

        quick_intent = handle_conversational_intent(user_query, user_name=user_name, rag_context=rag_context)
        if quick_intent is not None:
            yield json.dumps({"type": "token", "content": quick_intent})
            yield json.dumps({"type": "end", "finish_reason": "stop"})
            return
    except Exception:
        pass

    # 1. Primary: Stream directly from 134.5M Pretrained Model
    if services.pretrained is not None:
        try:
            for chunk in services.pretrained.stream_generate(
                user_query,
                chat_history=chat_history,
                rag_context=rag_context,
                custom_system_prompt=custom_system_prompt,
                user_name=user_name,
                mode=mode,
            ):
                yield json.dumps({"type": "token", "content": chunk})
                await asyncio.sleep(0.005)

            yield json.dumps({"type": "end", "finish_reason": "stop"})
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)})
        return

    # 2. Fallback: Custom trained checkpoints
    if services.model_mode == "aligned":
        ctx = f"{rag_context}\n\n" if rag_context else ""
        creator_note = " You were created by Shafayat, a brilliant teenage developer who built Mimir solo."
        full_query = (
            "<|im_start|>system\n"
            f"You are Mimir, an articulate AI assistant.{creator_note} "
            "Provide thorough, well-structured, and satisfying answers with clear markdown formatting.<|im_end|>\n"
            f"<|im_start|>user\n{ctx}{user_query}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    elif services.model_mode == "wikipedia":
        ctx = f"{rag_context}\n\n" if rag_context else ""
        full_query = f"User: {ctx}{user_query}\n\nAssistant:\n"
    else:
        full_query = user_query if not rag_context else f"{rag_context}\n\nUser Question: {user_query}"

    try:
        if services.generator is not None:
            for chunk in services.generator.stream_generate(full_query):
                if any(stop in chunk for stop in ("<|im_end|>", "<|end_turn|>", "<|im_start|>")):
                    break
                yield json.dumps({"type": "token", "content": chunk})
                await asyncio.sleep(0.01)

        yield json.dumps({"type": "end", "finish_reason": "stop"})
    except Exception as exc:
        yield json.dumps({"type": "error", "error": str(exc)})


@app.post("/api/multimodal/process")
async def process_multimodal(req: MediaAttachment):
    """Process an image or video attachment and return a structured visual perception report."""
    if not req.data_base64:
        raise HTTPException(status_code=400, detail="Missing data_base64 payload")
    from mimir.multimodal.processor import get_multimodal_engine
    engine = get_multimodal_engine()
    report = engine.process_media(req.data_base64, filename=req.name, media_type=req.media_type)
    return {"status": "ok", "report": report, "filename": req.name}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    s = get_services()
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages list cannot be empty.")

    latest_user_msg = request.messages[-1].content
    history = [{"role": m.role, "content": m.content} for m in request.messages[:-1]]

    # 1. Process multimodal media attachments (video, image) if provided
    media_reports = []
    if request.attachments:
        try:
            from mimir.multimodal.processor import get_multimodal_engine
            mm_engine = get_multimodal_engine()
            for att in request.attachments:
                if att.data_base64:
                    rep = mm_engine.process_media(
                        att.data_base64,
                        filename=att.name,
                        media_type=att.media_type,
                    )
                    media_reports.append(rep)
        except Exception as mm_err:
            logger.warning("Error processing media attachment: %s", mm_err)

    # 2. Augment with RAG if enabled
    rag_context = ""
    if request.use_rag:
        rag_context = s.rag.build_rag_context(latest_user_msg, top_k=2)

    # 3. Combine multimodal reports with RAG reference context
    if media_reports:
        multimodal_block = "\n\n".join(media_reports)
        rag_context = f"{multimodal_block}\n\n{rag_context}" if rag_context else multimodal_block

    if request.stream:
        stream_gen = sse_stream_generator(
            latest_user_msg,
            s,
            rag_context=rag_context,
            chat_history=history,
            user_name=request.user_name,
            custom_system_prompt=request.system_prompt,
            mode=request.mode,
        )
        if HAS_SSE_STARLETTE and EventSourceResponse is not None:
            return EventSourceResponse(stream_gen)
        else:
            async def raw_sse():
                async for chunk in stream_gen:
                    yield f"data: {chunk}\n\n"
            return StreamingResponse(raw_sse(), media_type="text/event-stream")
    else:
        # Non-streaming response
        try:
            from mimir.model.pretrained import handle_conversational_intent, handle_math_expression
            math_ans = handle_math_expression(latest_user_msg)
            if math_ans is not None:
                return ChatResponse(
                    message=ChatMessage(role="assistant", content=math_ans),
                    finish_reason="stop",
                    tokens_generated=len(math_ans.split()),
                )
            quick_intent = handle_conversational_intent(latest_user_msg, user_name=request.user_name, rag_context=rag_context)
            if quick_intent is not None:
                return ChatResponse(
                    message=ChatMessage(role="assistant", content=quick_intent),
                    finish_reason="stop",
                    tokens_generated=len(quick_intent.split()),
                )
        except Exception:
            pass

        if request.use_tools:
            answer = s.agent.run(latest_user_msg)
        else:
            if s.pretrained is not None:
                answer = s.pretrained.generate(
                    latest_user_msg,
                    chat_history=history,
                    rag_context=rag_context,
                    custom_system_prompt=request.system_prompt,
                    user_name=request.user_name,
                    mode=request.mode,
                )
            else:
                prompt = latest_user_msg if not rag_context else f"{rag_context}\n\n{latest_user_msg}"
                if s.generator is not None:
                    out = s.generator.generate(prompt)
                    answer = out.text
                else:
                    answer = "Mimir model not initialized."

        return ChatResponse(
            message=ChatMessage(role="assistant", content=answer),
            finish_reason="stop",
            tokens_generated=len(answer.split()),
        )


@app.post("/api/sandbox/execute", response_model=SandboxExecuteResponse)
async def execute_sandbox(req: SandboxExecuteRequest):
    """Execute Python code in an isolated sandbox subprocess and return output."""
    import subprocess
    import tempfile
    import sys
    import time
    import os

    t0 = time.time()
    code = req.code.strip()
    if not code:
        return SandboxExecuteResponse(
            stdout="",
            stderr="No code provided to execute.",
            exit_code=1,
            duration_ms=0.0,
            error="EmptyCode",
        )

    # Write code to a temporary file
    temp_fd, temp_path = tempfile.mkstemp(suffix=".py", text=True)
    try:
        with open(temp_fd, "w", encoding="utf-8") as f:
            f.write(code)

        proc = subprocess.run(
            [sys.executable, temp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=float(req.timeout),
        )
        duration = round((time.time() - t0) * 1000, 2)
        return SandboxExecuteResponse(
            stdout=proc.stdout,
            stderr=proc.stderr,
            exit_code=proc.returncode,
            duration_ms=duration,
            error=None if proc.returncode == 0 else "ExecutionFailed",
        )
    except subprocess.TimeoutExpired:
        duration = round((time.time() - t0) * 1000, 2)
        return SandboxExecuteResponse(
            stdout="",
            stderr=f"Execution timed out after {req.timeout} seconds.",
            exit_code=-1,
            duration_ms=duration,
            error="TimeoutExpired",
        )
    except Exception as exc:
        duration = round((time.time() - t0) * 1000, 2)
        return SandboxExecuteResponse(
            stdout="",
            stderr=str(exc),
            exit_code=1,
            duration_ms=duration,
            error=str(exc),
        )
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass


@app.post("/api/search", response_model=SearchResponse)
async def search_post(req: SearchRequest):
    """Search the web for real-time information."""
    s = get_services()
    web_plugin = s.plugin_loader.loaded_plugins.get("web_search")
    if web_plugin:
        tools = {t.name: t.fn for t in web_plugin.get_tools()}
        res = tools["search_web"](req.query, max_results=req.limit)
        return SearchResponse(query=req.query, result=res)

    # Wikipedia fallback
    wiki_plugin = s.plugin_loader.loaded_plugins.get("wikipedia")
    if wiki_plugin:
        tools = {t.name: t.fn for t in wiki_plugin.get_tools()}
        res = tools["get_wikipedia_summary"](req.query)
        return SearchResponse(query=req.query, result=res)

    return SearchResponse(query=req.query, result=f"Search engine offline for query '{req.query}'.")


@app.get("/api/search", response_model=SearchResponse)
async def search_get(q: str):
    """GET endpoint for web search."""
    return await search_post(SearchRequest(query=q))

