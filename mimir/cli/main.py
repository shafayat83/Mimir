"""
Mimir CLI — interactive terminal interface for Mimir AI.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click
import torch
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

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
)
from mimir.plugins.loader import PluginLoader

console = Console()


@click.group()
def mimir():
    """🧠 Mimir — A powerful AI system built from scratch."""
    pass


@mimir.command()
@click.option("--model-size", type=click.Choice(["tiny", "small", "medium", "large"]), default="tiny")
@click.option("--checkpoint", type=str, default=None, help="Path to trained model checkpoint .pt file")
def info(model_size: str, checkpoint: Optional[str]):
    """Display information about Mimir model architecture, parameters, and environment."""
    config_fn = getattr(MimirConfig, model_size)
    config = config_fn()

    table = Table(title=f"🧠 Mimir Model Specifications ({model_size.upper()})", border_style="cyan")
    table.add_column("Parameter", style="bold green")
    table.add_column("Value", style="yellow")

    table.add_row("Estimated Parameters", f"≈ {config.estimate_params() / 1e6:.1f} Million")
    table.add_row("Estimated VRAM (Training)", f"≈ {config.estimate_vram_gb(training=True):.2f} GB")
    table.add_row("Estimated VRAM (Inference)", f"≈ {config.estimate_vram_gb(training=False):.2f} GB")
    table.add_row("Hidden Dimension (d_model)", str(config.d_model))
    table.add_row("Layers", str(config.n_layers))
    table.add_row("Query Heads", str(config.n_heads))
    table.add_row("KV Heads (GQA)", str(config.n_kv_heads))
    table.add_row("FFN Intermediate (d_ff)", str(config.d_ff))
    table.add_row("Max Sequence Length", str(config.max_seq_len))
    table.add_row("Vocabulary Size", f"{config.vocab_size:,}")
    table.add_row("PyTorch Device", "CUDA" if torch.cuda.is_available() else "CPU")

    console.print(table)


@mimir.command()
@click.argument("path", type=click.Path(exists=True))
def ingest(path: str):
    """Ingest a text document into Mimir's RAG knowledge base."""
    target_path = Path(path)
    rag = RAGEngine()

    if target_path.is_file():
        console.print(f"📖 Ingesting file [bold green]{target_path.name}[/]...")
        chunks = rag.ingest_file(target_path)
        console.print(f"✅ Ingested [bold yellow]{chunks}[/] chunks into vector store.")
    elif target_path.is_dir():
        total_chunks = 0
        for f in target_path.glob("**/*"):
            if f.is_file() and f.suffix in (".txt", ".md", ".json", ".py"):
                chunks = rag.ingest_file(f)
                total_chunks += chunks
        console.print(f"✅ Ingested [bold yellow]{total_chunks}[/] chunks across directory.")


@mimir.command()
@click.option("--model-size", type=click.Choice(["tiny", "small", "medium", "large"]), default="tiny")
@click.option("--checkpoint", type=str, default=None, help="Path to checkpoint file")
@click.option("--temperature", type=float, default=0.7, help="Sampling temperature")
def chat(model_size: str, checkpoint: Optional[str], temperature: float):
    """Start an interactive chat session with Mimir."""
    console.print(
        Panel.fit(
            "[bold cyan]🧠 MIMIR AI CONVERSATIONAL INTERFACE[/]\n"
            "[italic yellow]The wise guardian of knowledge and counsel[/]\n\n"
            "Commands:\n"
            "  [bold green]/clear[/]    Clear conversation history\n"
            "  [bold green]/plugins[/]  List active tools & plugins\n"
            "  [bold green]/help[/]     Show help menu\n"
            "  [bold red]/exit[/]     Exit chat",
            border_style="cyan",
        )
    )

    # Initialize model
    config_fn = getattr(MimirConfig, model_size)
    config = config_fn()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    console.print(f"⚡ Loading Mimir ({model_size}) on [bold green]{device}[/]...")
    model = MimirModel(config).to(device)

    if checkpoint and Path(checkpoint).is_file():
        from mimir.training.utils import load_checkpoint
        model, step = load_checkpoint(checkpoint, model=model, device=device)
        console.print(f"✅ Loaded checkpoint from step [bold green]{step}[/]")

    model.eval()
    tokenizer = MimirTokenizer()
    generator = MimirGenerator(model, tokenizer)

    # Plugins & tools
    registry = ToolRegistry()
    loader = PluginLoader(registry)
    loader.load_plugin(CalculatorPlugin())
    loader.load_plugin(DateTimePlugin())
    loader.load_plugin(FileManagerPlugin())
    loader.load_plugin(WebSearchPlugin())

    agent = MimirAgent(
        model_generate_fn=lambda p: generator.generate(p, config=GenerationConfig(temperature=temperature)).text,
        tools=registry,
    )

    console.print("✨ Mimir is ready! Ask your question:\n")

    while True:
        try:
            user_input = console.input("[bold cyan]You > [/]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Farewell.[/]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/exit", "/quit"):
            console.print("[yellow]Farewell, seeker of wisdom.[/]")
            break

        if user_input.lower() == "/clear":
            console.clear()
            console.print("[green]Conversation cleared.[/]")
            continue

        if user_input.lower() == "/plugins":
            table = Table(title="🔧 Active Plugins & Tools", border_style="yellow")
            table.add_column("Plugin", style="bold green")
            table.add_column("Tools", style="cyan")
            for name, plugin in loader.loaded_plugins.items():
                tools_str = ", ".join(t.name for t in plugin.get_tools())
                table.add_row(name, tools_str)
            console.print(table)
            continue

        if user_input.lower() == "/help":
            console.print("Type your message to talk to Mimir. Use /plugins to see tools, /clear to reset, /exit to quit.")
            continue

        # Generate response
        console.print("[bold yellow]Mimir > [/]", end="")
        try:
            # First try agent ReAct flow if question looks tool-related
            response = agent.run(user_input)
            console.print(Markdown(response))
        except Exception as e:
            console.print(f"[red]Error during generation: {e}[/]")
        console.print()


if __name__ == "__main__":
    mimir()

