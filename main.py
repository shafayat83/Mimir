"""
🧠 Mimir — Main Entry Point.

Starts the interactive Mimir CLI session with autonomous agent reasoning,
plugin integration, knowledge retrieval, and instant `/web` command launch.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import warnings
import webbrowser
from pathlib import Path

# Suppress noisy internal library logs and warnings in interactive CLI
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LOG_LEVEL"] = "ERROR"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
logging.basicConfig(level=logging.ERROR)
for name in ("mimir", "mimir.api", "mimir.plugins", "mimir.model", "transformers", "uvicorn", "urllib3"):
    logging.getLogger(name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
except Exception:
    pass

# Ensure Mimir root is in Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from mimir.agent.core import MimirAgent
from mimir.agent.tools import ToolRegistry
from mimir.memory.rag import RAGEngine
from mimir.model.config import MimirConfig
from mimir.model.generate import GenerationConfig, MimirGenerator
from mimir.model.tokenizer import MimirTokenizer
from mimir.model.transformer import MimirModel
from mimir.plugins.builtin import (
    CalculatorPlugin,
    DateTimePlugin,
    FileManagerPlugin,
    WebSearchPlugin,
    WikipediaPlugin,
)
from mimir.plugins.loader import PluginLoader

console = Console()

# Background service tracking
_server_process = None
_web_process = None


def is_port_in_use(port: int) -> bool:
    """Check if a network port is already occupied."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_backend_server() -> bool:
    """Start the FastAPI backend server in a background thread if not already running."""
    if is_port_in_use(8000):
        return True

    def run_uvicorn():
        try:
            import uvicorn
            from mimir.api.server import app
            uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")
        except Exception:
            pass

    thread = threading.Thread(target=run_uvicorn, daemon=True)
    thread.start()

    # Wait for server to respond
    for _ in range(25):
        time.sleep(0.15)
        if is_port_in_use(8000):
            return True

    return is_port_in_use(8000)


def start_web_interface() -> None:
    """Launch Next.js web application and open in user's default web browser."""
    global _web_process
    web_dir = PROJECT_ROOT / "web"

    # 1. Start FastAPI backend
    start_backend_server()

    # 2. Start Next.js frontend if not running
    if not is_port_in_use(3000):
        console.print("[cyan]⚡ Starting Next.js Web Server on http://localhost:3000...[/]")
        try:
            # Run npm run start (if built) or npm run dev
            npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
            _web_process = subprocess.Popen(
                [npm_cmd, "run", "start"],
                cwd=str(web_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=(os.name == "nt"),
            )
        except Exception as e:
            console.print(f"[yellow]Falling back to npm run dev: {e}[/]")
            _web_process = subprocess.Popen(
                ["npm", "run", "dev"],
                cwd=str(web_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=(os.name == "nt"),
            )

        # Wait for Next.js to start listening
        for _ in range(25):
            time.sleep(0.4)
            if is_port_in_use(3000):
                break

    url = "http://localhost:3000"
    console.print(
        Panel.fit(
            f"[bold green]🌐 Mimir Web Interface Ready![/]\n"
            f"URL: [bold underline cyan]{url}[/]\n"
            f"[italic text-muted]Opening in your default browser...[/]",
            border_style="green",
        )
    )
    webbrowser.open(url)


def print_banner() -> None:
    """Print the clean stylized banner for Mimir."""
    banner_text = r"""
 ███╗   ███╗██╗███╗   ███╗██╗██████╗ 
 ████╗ ████║██║████╗ ████║██║██╔══██╗
 ██╔████╔██║██║██╔████╔██║██║██████╔╝
 ██║╚██╔╝██║██║██║╚██╔╝██║██║██╔══██╗
 ██║ ╚═╝ ██║██║██║ ╚═╝ ██║██║██║  ██║
 ╚═╝     ╚═╝╚═╝╚═╝     ╚═╝╚═╝╚═╝  ╚═╝"""
    console.print(f"[bold cyan]{banner_text}[/]")
    console.print(
        Panel(
            "[bold white]Mimir AI[/] [dim]•[/] [italic yellow]Autonomous Neural Intelligence[/] [dim]•[/] [bold green]by Shafayat[/]\n"
            "[dim]Commands:[/] [cyan]/web[/] [dim]•[/] [cyan]/wiki[/] [dim]•[/] [cyan]/plugins[/] [dim]•[/] [cyan]/ingest[/] [dim]•[/] [cyan]/clear[/] [dim]•[/] [cyan]/help[/] [dim]•[/] [cyan]/exit[/]",
            border_style="cyan",
            padding=(0, 2),
        )
    )
    console.print()


def print_help() -> None:
    """Print the interactive command palette on demand."""
    cmd_table = Table(show_header=False, box=None, padding=(0, 2))
    cmd_table.add_column("Command", style="bold green")
    cmd_table.add_column("Description", style="white")

    cmd_table.add_row("/web", "🌐 Launch real-time Next.js Web UI in browser")
    cmd_table.add_row("/wiki <topic>", "📖 Search & retrieve knowledge from English Wikipedia")
    cmd_table.add_row("/plugins", "🔧 View active autonomous tools & plugins")
    cmd_table.add_row("/ingest <file>", "📚 Ingest documents into RAG vector memory")
    cmd_table.add_row("/clear", "🧹 Clear terminal screen")
    cmd_table.add_row("/help", "❓ Show this command help palette")
    cmd_table.add_row("/exit", "🚪 Shutdown and exit session")

    console.print(
        Panel(
            cmd_table,
            title="[bold yellow]Command Palette[/]",
            border_style="yellow",
            padding=(0, 1),
        )
    )
    console.print()


def main():
    """Main CLI chat loop."""
    print_banner()

    # Automatically start unified backend API server silently
    start_backend_server()

    from mimir.api.server import get_services

    with console.status("[bold cyan]Waking Mimir...[/]", spinner="dots"):
        services = get_services()

    rag = services.rag
    loader = services.plugin_loader
    agent = services.agent
    pretrained_engine = services.pretrained
    generator = services.generator

    if pretrained_engine is not None:
        p_count = pretrained_engine.num_parameters
        p_str = f"{p_count / 1e9:.2f}B" if p_count >= 1e9 else f"{p_count / 1e6:.1f}M"
        ctx = getattr(pretrained_engine, "context_length", 8192)
        console.print(
            f"✨ [bold green]Mimir is awake and ready.[/] "
            f"[dim]({p_str} Parameters • {pretrained_engine.vocab_size:,} Tokens • {ctx:,} Context)[/]\n"
        )
    elif services.model is not None:
        p_count = services.model.num_parameters
        p_str = f"{p_count / 1e9:.2f}B" if p_count >= 1e9 else f"{p_count / 1e6:.2f}M"
        ctx = getattr(services.config, "max_seq_len", 2048) if hasattr(services, "config") else 2048
        console.print(
            f"✨ [bold green]Mimir is awake and ready.[/] "
            f"[dim]({p_str} Parameters • Mode: {services.model_mode})[/]\n"
        )
    else:
        console.print("✨ [bold green]Mimir is awake and ready.[/]\n")

    while True:
        try:
            user_input = console.input("[bold cyan]You > [/]").strip().lstrip("\ufeff")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Farewell, seeker of wisdom.[/]")
            break

        if not user_input:
            continue

        # Command handling
        lower = user_input.lower().strip()
        if lower.startswith("/exit") or lower.startswith("/quit"):
            console.print("[yellow]Farewell, seeker of wisdom.[/]")
            break

        elif lower.startswith("/web"):
            start_web_interface()
            continue

        elif lower.startswith("/wiki"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print("[red]Usage: /wiki <topic or question>[/]")
                continue
            wiki_topic = parts[1].strip()
            console.print(f"[cyan]📖 Searching English Wikipedia for '{wiki_topic}'...[/]")
            wiki_plugin = loader.loaded_plugins.get("wikipedia")
            if wiki_plugin:
                tools_map = {t.name: t.fn for t in wiki_plugin.get_tools()}
                summary = tools_map["get_wikipedia_summary"](wiki_topic)
                if "No summary extract available" in summary or "not found directly" in summary:
                    summary = tools_map["search_wikipedia"](wiki_topic, limit=4)
                console.print(Markdown(summary))
            console.print()
            continue

        elif lower.startswith("/clear"):
            console.clear()
            print_banner()
            continue

        elif lower.startswith("/plugins"):
            p_table = Table(title="🔧 Active Plugins & Autonomous Tools", border_style="cyan")
            p_table.add_column("Plugin", style="bold green")
            p_table.add_column("Tools", style="yellow")
            p_table.add_column("Description", style="white")

            for name, plugin in loader.loaded_plugins.items():
                tools_str = ", ".join(t.name for t in plugin.get_tools())
                p_table.add_row(name, tools_str, plugin.description)
            console.print(p_table)
            console.print()
            continue

        elif lower.startswith("/ingest"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print("[red]Usage: /ingest <path_to_file>[/]")
                continue
            target_path = Path(parts[1].strip('"').strip("'"))
            if not target_path.exists():
                console.print(f"[red]File or directory not found: {target_path}[/]")
                continue

            if target_path.is_file():
                chunks = rag.ingest_file(target_path)
                console.print(f"[green]✅ Ingested {chunks} chunks from '{target_path.name}' into RAG.[/]")
            else:
                total = 0
                for f in target_path.glob("**/*"):
                    if f.is_file() and f.suffix in (".txt", ".md", ".json", ".py"):
                        total += rag.ingest_file(f)
                console.print(f"[green]✅ Ingested {total} total chunks across directory.[/]")
            console.print()
            continue

        elif lower.startswith("/help"):
            print_help()
            continue

        # Agent / Model generation
        console.print("[bold yellow]Mimir > [/]", end="")
        try:
            # 1. Direct arithmetic calculation routing
            from mimir.model.pretrained import handle_conversational_intent, handle_math_expression
            math_ans = handle_math_expression(user_input)
            if math_ans is not None:
                console.print(math_ans)
                console.print()
                continue

            # 2. Conversational intent fast-path (greetings, identity, jokes)
            quick_intent = handle_conversational_intent(user_input)
            if quick_intent is not None:
                console.print(quick_intent)
                console.print()
                continue

            # Augment with RAG if context found
            rag_context = rag.build_rag_context(user_input, top_k=2)

            if pretrained_engine is not None:
                # Real-time token streaming with live output
                for chunk in pretrained_engine.stream_generate(user_input, rag_context=rag_context):
                    console.print(chunk, end="", highlight=False)
                console.print()
            elif generator is not None:
                query = f"{rag_context}\n\n{user_input}" if rag_context else user_input
                if services.model_mode == "aligned":
                    prompt = (
                        "<|im_start|>system\n"
                        "You are Mimir, an intelligent, helpful, and articulate AI assistant. "
                        "Provide thorough, well-structured, and satisfying answers with clear markdown formatting.<|im_end|>\n"
                        f"<|im_start|>user\n{query}<|im_end|>\n"
                        "<|im_start|>assistant\n"
                    )
                    gen_out = generator.generate(
                        prompt,
                        config=GenerationConfig(max_new_tokens=100, temperature=0.3, top_k=30, repetition_penalty=1.35),
                    )
                    response = gen_out.text
                    if "assistant" in response:
                        response = response.split("assistant")[-1].strip()
                    for end_token in ("<|im_end|>", "<|end_turn|>", "<|im_start|>", "<|user|>"):
                        if end_token in response:
                            response = response.split(end_token)[0].strip()
                    if not response:
                        response = gen_out.text
                elif services.model_mode == "wikipedia":
                    prompt = f"User: {query}\n\nAssistant:\n"
                    gen_out = generator.generate(
                        prompt,
                        config=GenerationConfig(max_new_tokens=120, temperature=0.35, top_k=30, repetition_penalty=1.3),
                    )
                    response = gen_out.text
                    if response.startswith(prompt):
                        response = response[len(prompt):].strip()
                else:
                    gen_out = generator.generate(
                        query,
                        config=GenerationConfig(max_new_tokens=90, temperature=0.35, top_k=30, repetition_penalty=1.3),
                    )
                    response = gen_out.text
                console.print(Markdown(response))
            else:
                response = agent.run(user_input)
                console.print(Markdown(response))
        except Exception as e:
            console.print(f"[red]Error during generation: {e}[/]")
        console.print()


if __name__ == "__main__":
    main()
