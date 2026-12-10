"""
Build comprehensive English Wikipedia knowledge & human-like conversational dataset.

Fetches key encyclopedic articles across science, technology, history, philosophy,
biology, and geography, and generates structured, organized conversational instruction
pairs (featuring ### headings, bulleted breakdowns, and clear human-like summaries).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Core Wikipedia topics across all human knowledge domains
WIKIPEDIA_TOPICS = [
    # Computer Science & AI
    "Artificial intelligence",
    "Machine learning",
    "Deep learning",
    "Quantum computing",
    "Computer architecture",
    "Algorithm",
    "Internet",
    "Cryptography",
    "Operating system",
    "Neural network",
    "Cybernetics",
    "Robotics",

    # Physics & Astronomy
    "Quantum mechanics",
    "General relativity",
    "Thermodynamics",
    "Electromagnetism",
    "Black hole",
    "Solar System",
    "Big Bang",
    "Universe",
    "Speed of light",
    "Gravitational wave",

    # Biology, Neuroscience & Medicine
    "DNA",
    "Gene",
    "Evolution",
    "Human brain",
    "Neuron",
    "Cell biology",
    "Photosynthesis",
    "Immune system",
    "Consciousness",
    "Ecology",

    # Philosophy, Logic & Ethics
    "Philosophy of science",
    "Epistemology",
    "Ethics",
    "Logic",
    "Existentialism",
    "Socrates",
    "Aristotle",
    "Scientific method",

    # History & Civilization
    "Renaissance",
    "Industrial Revolution",
    "Ancient Greece",
    "Space exploration",
    "Human history",
    "Age of Enlightenment",
    "Printing press",

    # Earth Science & Geography
    "Plate tectonics",
    "Atmosphere of Earth",
    "Climate change",
    "Ocean",
    "Milky Way",
]

# Structured conversational templates to instill organized, human-like responses
CONVERSATIONAL_TEMPLATES = [
    {
        "q": "What is {title}?",
        "response": (
            "Hello! I am happy to explain **{title}**.\n\n"
            "### Overview\n"
            "{extract}\n\n"
            "### Key Highlights\n"
            "* **Core Definition**: {title} represents a foundational domain in modern human knowledge.\n"
            "* **Significance**: It shapes scientific inquiry, technology, and philosophical understanding.\n"
            "* **Key Takeaway**: Understanding {title} helps us comprehend how complex systems function.\n\n"
            "Let me know if you would like to explore any specific aspect further!"
        ),
    },
    {
        "q": "Explain {title} in simple and organized terms.",
        "response": (
            "Certainly! Here is an organized breakdown of **{title}**:\n\n"
            "### Summary\n"
            "{extract}\n\n"
            "### Core Principles\n"
            "* **Foundations**: Rooted in empirical observation and structured theory.\n"
            "* **Real-World Impact**: Directly drives innovation across modern civilization.\n"
            "* **Current Outlook**: Rapidly expanding with new research and applications.\n\n"
            "I hope this provides a clear and helpful overview!"
        ),
    },
    {
        "q": "Why is {title} important?",
        "response": (
            "Greetings! **{title}** is critically important for several key reasons:\n\n"
            "### Primary Significance\n"
            "{extract}\n\n"
            "### Major Benefits\n"
            "* **Theoretical Value**: Deepens our fundamental understanding of nature and logic.\n"
            "* **Practical Applications**: Enables new technologies, tools, and societal progress.\n"
            "* **Future Growth**: Serves as a springboard for future discoveries.\n\n"
            "Would you like me to elaborate on its historical background or modern applications?"
        ),
    },
]


def fetch_wikipedia_article(title: str) -> dict | None:
    """Fetch article summary and extract from Wikipedia REST API."""
    try:
        formatted = urllib.parse.quote(title.strip().replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{formatted}"
        headers = {"User-Agent": "MimirAI/1.0 (https://github.com/mimir-ai; contact@mimir.ai)"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "title": data.get("title", title),
                "description": data.get("description", ""),
                "extract": data.get("extract", ""),
            }
    except Exception as e:
        print(f"⚠️ Could not fetch '{title}': {e}")
        return None


def main():
    print("=" * 70)
    print("📚 Preparing English Wikipedia & Human-Like Conversational Dataset")
    print("=" * 70)

    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    knowledge_file = raw_dir / "wikipedia_knowledge.txt"
    conversational_file = raw_dir / "wikipedia_conversational.txt"

    articles_data = []

    print(f"📥 Fetching {len(WIKIPEDIA_TOPICS)} core multi-domain English Wikipedia articles...")
    for idx, topic in enumerate(WIKIPEDIA_TOPICS, 1):
        data = fetch_wikipedia_article(topic)
        if data and data["extract"]:
            articles_data.append(data)
            print(f"  [{idx:02d}/{len(WIKIPEDIA_TOPICS)}] Fetched: {data['title']}")
        time.sleep(0.1)  # Respect API rate limits

    print(f"\n✅ Successfully fetched {len(articles_data)} high-quality Wikipedia articles.")

    # 1. Write raw knowledge corpus
    with open(knowledge_file, "w", encoding="utf-8") as kf:
        for a in articles_data:
            kf.write(f"# {a['title']}\n")
            if a["description"]:
                kf.write(f"*{a['description']}*\n\n")
            kf.write(f"{a['extract']}\n\n---\n\n")

    # 2. Generate structured, organized conversational instruction pairs
    with open(conversational_file, "w", encoding="utf-8") as cf:
        for a in articles_data:
            title = a["title"]
            extract = a["extract"]
            for tmpl in CONVERSATIONAL_TEMPLATES:
                q = tmpl["q"].format(title=title)
                resp = tmpl["response"].format(title=title, extract=extract)
                cf.write(f"User: {q}\n\nAssistant:\n{resp}\n\n<|endoftext|>\n\n")

    print(f"💾 Knowledge corpus saved: {knowledge_file} ({knowledge_file.stat().st_size:,} bytes)")
    print(f"💾 Conversational dataset saved: {conversational_file} ({conversational_file.stat().st_size:,} bytes)")

    # 3. Combine into unified training text
    combined_file = raw_dir / "mimir_wikipedia_all.txt"
    with open(combined_file, "w", encoding="utf-8") as out_f:
        with open(knowledge_file, "r", encoding="utf-8") as in_k:
            out_f.write(in_k.read())
        out_f.write("\n\n" + "=" * 50 + "\n\n")
        with open(conversational_file, "r", encoding="utf-8") as in_c:
            out_f.write(in_c.read())

    print(f"🌟 Combined training corpus created: {combined_file} ({combined_file.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

