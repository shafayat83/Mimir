"""
Mimir Pretrained Neural Engine.

Provides deep foundation intelligence for Mimir, upgrading the model from
small prototype scale (2.8M) to production scale (134.5M+ parameters and 49,152 tokens).
Delivers fluent, human-like reasoning, articulate conversational answers, and
real-time token-by-token streaming.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import torch

logger = logging.getLogger("mimir.pretrained")

MIMIR_SYSTEM_PROMPT = (
    "You are Mimir, an intelligent AI assistant developed by Shafayat. "
    "Your name is Mimir — NOT Shafayat. Shafayat is your creator, not you.\n"
    "RULES you MUST follow every reply:\n"
    "1. QUANTITY: If the user says 'top N', 'give me N', 'tell me N', 'list N', 'N best', or 'N ways', "
    "output EXACTLY N items — no more, no less.\n"
    "2. BREVITY: If the user says 'in few sentences', 'briefly', 'in short', 'quickly', or 'summarize', "
    "limit your answer to 2-4 sentences maximum.\n"
    "3. SPECIFICITY: Answer the EXACT question asked. If asked 'which newspapers pay the most?', "
    "name specific newspapers with amounts — do NOT give generic writing tips.\n"
    "4. NO PADDING: Never add unasked tips, extra steps, additional examples, or closing remarks.\n"
    "5. CONCISE: Be direct and accurate. Stop after answering the question."
)

# ---------------------------------------------------------------------------
# Safe AST Arithmetic & Math Expression Evaluator
# ---------------------------------------------------------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
}


def _safe_eval_math_ast(node: ast.AST) -> float:
    """Recursively evaluate an AST math expression safely with zero arbitrary code execution."""
    if isinstance(node, ast.Expression):
        return _safe_eval_math_ast(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("Non-numeric constant in math expression")
    elif isinstance(node, ast.BinOp):
        op_fn = _SAFE_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported math operator: {type(node.op)}")
        left = _safe_eval_math_ast(node.left)
        right = _safe_eval_math_ast(node.right)
        return float(op_fn(left, right))
    elif isinstance(node, ast.UnaryOp):
        op_fn = _SAFE_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op)}")
        return float(op_fn(_safe_eval_math_ast(node.operand)))
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_safe_eval_math_ast(a) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError("Unsupported math function call")
    raise ValueError(f"Unsupported AST node type: {type(node)}")


def handle_math_expression(prompt: str) -> Optional[str]:
    """
    Detect and safely compute arithmetic / mathematical questions directly.
    Catches expressions like '1+1 = ?', 'what is 22+23 ?', '12*2', 'calculate 100/5', 'sqrt(144)'.
    Returns a clean formatted answer or None if not an arithmetic query.
    """
    p = prompt.strip()
    if not p:
        return None

    # Strip conversational prefixes: "what is", "calculate", "solve", "how much is", "what's"
    clean_p = re.sub(
        r"^(?:what(?:\s+is|\'s|s)?|calculate|compute|solve|how\s+much\s+is|evaluate)\s+",
        "",
        p,
        flags=re.IGNORECASE,
    ).strip()

    # Strip trailing punctuation and question/equals marks: "= ?", "=", "?", "."
    clean_p = re.sub(r"[\s=\?]+$", "", clean_p).strip()

    # Must contain at least one digit
    if not re.search(r"\d", clean_p):
        return None

    # Replace multiplication 'x' or 'X' between numbers e.g. "12 x 2" -> "12 * 2"
    expr = re.sub(r"(\d+)\s*[xX]\s*(\d+)", r"\1 * \2", clean_p)
    # Replace '^' with '**' for exponentiation
    expr = expr.replace("^", "**").replace(",", "")

    # Security check: forbid any identifiers that could be python builtins or code
    forbidden_tokens = [
        "import", "exec", "eval", "os", "sys", "open", "read", "write", "class",
        "def", "lambda", "__", "builtins", "globals", "locals", "system", "popen",
        "while", "for", "if", "else", "try", "except", "return", "yield"
    ]
    expr_lower = expr.lower()
    if any(tok in expr_lower for tok in forbidden_tokens):
        return None

    # Must contain at least one mathematical operator or function
    has_operator = bool(re.search(r"[\+\-\*\/\%\*]", expr) or re.search(r"\b(?:sqrt|abs|round|sin|cos|tan|log|exp|pow)\b", expr))
    if not has_operator:
        return None

    try:
        tree = ast.parse(expr, mode="eval")
        result = _safe_eval_math_ast(tree)

        # Nicely format integer vs float results
        if abs(result - round(result)) < 1e-9:
            display_result = f"{int(round(result)):,}"
        else:
            display_result = f"{round(result, 6):g}"

        display_expr = clean_p.replace("**", "^")
        return f"{display_expr} = **{display_result}**"
    except Exception:
        return None


def extract_user_constraints(prompt: str) -> dict:
    """
    Parse a user prompt to detect quantity constraints, brevity requests,
    and creative formats (e.g. poem) before generation.
    Returns a dict with keys: 'count' (int|None), 'brief' (bool), 'is_poem' (bool).
    """
    constraints: dict = {"count": None, "brief": False, "is_poem": False}

    # Detect poem request
    if re.search(r'\b(?:write|compose|give\s+me)\s+(?:a\s+)?(?:short\s+)?poem\b', prompt, re.IGNORECASE):
        constraints["is_poem"] = True

    # Detect explicit count: "top 3", "give me 5", "tell me 3", "list 10", "best 7", "5 ways", "3 best"
    count_match = re.search(
        r'\b(?:top|best|give\s+me|tell\s+me|list|show\s+me|name|provide)\s+(\d+)\b'
        r'|\b(\d+)\s+(?:best|top|ways?|ideas?|methods?|tricks?|tips?|steps?|things?|examples?|items?)\b',
        prompt,
        re.IGNORECASE,
    )
    if count_match:
        raw = count_match.group(1) or count_match.group(2)
        if raw:
            constraints["count"] = int(raw)

    # Detect brevity requests
    if re.search(
        r'\b(?:few\s+sentences?|briefly|in\s+short|quickly|summarize|summary|brief|concisely|in\s+brief)\b',
        prompt,
        re.IGNORECASE,
    ):
        constraints["brief"] = True

    return constraints


def enforce_constraints(text: str, count: Optional[int]) -> str:
    """
    Post-generation: if a count constraint exists, truncate the response to
    exactly `count` numbered list items. E.g. if count=3, keep only items 1-3.
    Works on both "1." style and "**Trick 1**" style numbering.
    """
    if count is None or count <= 0:
        return text

    # Find all numbered items (supports "1.", "1)", "**1.**", "**Trick 1**", "Item 1:")
    # We'll split by lines and find the start of each numbered item
    lines = text.split("\n")
    item_starts: list[int] = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        # Matches: "1.", "1)", "**1.**", "1:", or bold trick patterns like "**Trick 1**"
        if re.match(r'^(?:\*{0,2})\s*(\d+)[.):\s]', stripped) or \
           re.match(r'^\*{0,2}(?:trick|item|step|tip|idea|way|example)\s+\d+', stripped, re.IGNORECASE):
            item_starts.append(i)

    # If we found enough numbered items, cut after the Nth one
    if len(item_starts) >= count:
        cutoff_line = item_starts[count]  # line index of item count+1 (we want to stop before it)
        # Walk back to skip blank lines before next item
        while cutoff_line > 0 and not lines[cutoff_line - 1].strip():
            cutoff_line -= 1
        truncated = "\n".join(lines[:cutoff_line]).rstrip()
        return truncated

    return text


def handle_conversational_intent(
    prompt: str,
    user_name: Optional[str] = None,
    rag_context: str = "",
) -> Optional[str]:
    """
    Handle greetings, identity, status checks, gratitude, jokes, user identity,
    and media status queries directly and concisely, matching modern frontier AI models.
    Returns None if the prompt is an analytical question, code request, or complex query.
    """
    p_clean = prompt.strip().lower()
    p_stripped = re.sub(r"[\s,.!?:;~]+$", "", p_clean)

    # 1. Standalone Greetings (e.g. 'hi', 'hey', 'hello', 'yo', 'good morning')
    greeting_pattern = (
        r"^(?:hi|hey|hello|greetings|good\s+(?:morning|afternoon|evening)|yo|sup|what'?s\s+up|whats\s+up|howdy|hola|salaam)"
        r"(?:\s+(?:there|mimir|everyone|mate|friend))?$"
    )
    if re.match(greeting_pattern, p_stripped, re.IGNORECASE):
        if user_name and user_name.strip():
            uname = user_name.strip()
            if uname.lower() == "shafayat":
                return "Hello Shafayat! How can I help you today?"
            return f"Hello {uname}! How can I help you today?"
        if p_stripped.startswith("hey"):
            return "Hey there! How can I help you today?"
        return "Hello! How can I help you today?"

    # 2. Creator & Origins Questions
    creator_patterns = [
        r"\bwho\s+(?:created|made|built|developed|programmed|coded|designed|trained)\s+(?:you|mimir)\b",
        r"\bwho\s+is\s+your\s+(?:creator|developer|maker|author|programmer|coder|founder|designer)\b",
        r"\b(?:what\s+is|who\s+is)\s+shafayat\b",
        r"\btell\s+me\s+about\s+shafayat\b",
        r"\bwho\s+is\s+shafy\b",
    ]
    if any(re.search(pat, p_clean, re.IGNORECASE) for pat in creator_patterns):
        return (
            "I was created by **Shafayat**, a brilliant teenage developer who designed, "
            "built, and trained me solo from scratch. He engineered my neural core, "
            "autonomous tools, RAG memory, and full-stack interface entirely on his own."
        )

    # 3. User Name & Identity Query ("what is my name?", "who am i", etc.)
    name_patterns = [
        r"\b(?:what\s+is\s+my\s+name|what's\s+my\s+name|whats\s+my\s+name|who\s+am\s+i|do\s+you\s+know\s+my\s+name|tell\s+me\s+my\s+name|do\s+you\s+know\s+who\s+i\s+am|what\s+do\s+you\s+call\s+me|remember\s+my\s+name)\b"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in name_patterns):
        if user_name and user_name.strip():
            uname = user_name.strip()
            if uname.lower() == "shafayat":
                return "Your name is **Shafayat**! You are my solo creator and developer."
            return f"Your name is **{uname}**!"
        return (
            "I don't have your name set yet! You can set your name anytime in the Settings modal "
            "(ghost icon in the top right corner), and I will always remember who you are."
        )

    # 3b. Mimir's OWN name ("what is your name?", "what are you called?", "your name?")
    mimir_name_patterns = [
        r"\bwhat\s+(?:is\s+your\s+name|are\s+you\s+called|do\s+(?:i|people)\s+call\s+you)\b",
        r"\bwhat'?s\s+your\s+name\b",
        r"^your\s+name\s*[\?!.]?\s*$",
        r"\btell\s+me\s+your\s+name\b",
        r"\bdo\s+you\s+have\s+a\s+name\b",
        r"\bwhat\s+(?:should|do)\s+i\s+call\s+you\b",
    ]
    if any(re.search(pat, p_clean, re.IGNORECASE) for pat in mimir_name_patterns):
        return "My name is **Mimir**! I'm an AI assistant created by Shafayat."

    # 4. Jokes ("Tell me a joke", "Tell me a jokes", etc.)
    joke_patterns = [
        r"\b(?:tell\s+me\s+a\s+jokes?|tell\s+a\s+jokes?|tell\s+jokes?|give\s+me\s+a\s+jokes?|make\s+me\s+laugh|crack\s+a\s+joke|say\s+a\s+joke)\b"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in joke_patterns):
        import random
        jokes = [
            "Why do programmers prefer dark mode?\n\nBecause light attracts bugs! 🐛",
            "Why did the neural network cross the road?\n\nTo optimize its loss function on the other side! 🧠",
            "There are 10 types of people in the world: those who understand binary, and those who don't. 💻",
            "Why was the JavaScript developer sad?\n\nBecause they didn't know how to `null` their feelings! 😄",
            "Why do Java developers wear glasses?\n\nBecause they don't C#! 👓",
            "A SQL query walks into a bar, walks up to two tables and asks: *'Can I join you?'* 📊",
            "How many programmers does it take to change a light bulb?\n\nNone, that's a hardware problem! 💡",
            "Why did the developer go broke?\n\nBecause they used up all their cache! 💰",
        ]
        return random.choice(jokes)

    # 5. Multimodal Video Queries (with or without video attachment)
    video_inquiry_patterns = [
        r"\b(?:what\s+is\s+(?:that|the|this)\s+video|tell\s+me\s+about\s+(?:the|that|this)\s+video|what\s+is\s+in\s+the\s+video|summarize\s+the\s+video|describe\s+the\s+video)\b"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in video_inquiry_patterns):
        if "[Video Analysis Report:" in rag_context:
            part = rag_context.split("[Video Analysis Report:")[-1].split("[Image Analysis Report:")[0].strip()
            if "]" in part:
                header, body = part.split("]", 1)
                fname = header.strip()
                return f"**Video Analysis ({fname}):**\n\n{body.strip()}"
            return f"**Video Analysis:**\n\n{part}"
        if "[Video Analysis Report:" not in prompt:
            return (
                "I don't see a video attached to your message. Please click the **+** button next to the prompt bar "
                "to attach your video file (.mp4, .webm, .mov), and I will watch, analyze, and describe the scenes and motion for you!"
            )

    # 6. Multimodal Image Queries (with or without image attachment)
    image_inquiry_patterns = [
        r"\b(?:what\s+is\s+(?:that|the|this)\s+image|tell\s+me\s+about\s+(?:the|that|this)\s+image|what\s+is\s+in\s+the\s+image|describe\s+the\s+image)\b"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in image_inquiry_patterns):
        if "[Image Analysis Report:" in rag_context:
            part = rag_context.split("[Image Analysis Report:")[-1].split("[Video Analysis Report:")[0].strip()
            if "]" in part:
                header, body = part.split("]", 1)
                fname = header.strip()
                return f"**Image Analysis ({fname}):**\n\n{body.strip()}"
            return f"**Image Analysis:**\n\n{part}"
        if "[Image Analysis Report:" not in prompt:
            return (
                "I don't see an image attached to your message. Please click the **+** button next to the prompt bar "
                "to attach your image file (.png, .jpg, .webp), and I will analyze and describe its visual composition for you!"
            )

    # 7. Identity / "Who are you?" / "What is Mimir?"
    identity_patterns = [
        r"^(?:who\s+are\s+you|what\s+are\s+you|who\s+is\s+mimir|what\s+is\s+mimir|introduce\s+yourself|tell\s+me\s+about\s+yourself)$"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in identity_patterns):
        return (
            "I am **Mimir**, an intelligent AI assistant developed by **Shafayat**. "
            "I am equipped with neural language reasoning, autonomous tools, video & image understanding, and knowledge retrieval. "
            "How can I help you today?"
        )

    # 8. Status / "How are you?"
    status_patterns = [
        r"^(?:how\s+are\s+you|how\s+are\s+you\s+doing|how's\s+it\s+going|hows\s+it\s+going|how\s+is\s+it\s+going|how\s+do\s+you\s+do|are\s+you\s+doing\s+well)$"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in status_patterns):
        return "I'm doing well, thank you! How can I help you today?"

    # 9. Gratitude / "Thank you"
    thanks_patterns = [
        r"^(?:thank\s+you|thanks|thx|thank\s+you\s+so\s+much|thanks\s+a\s+lot|much\s+appreciated|appreciate\s+it)$"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in thanks_patterns):
        return "You're very welcome! Let me know if there's anything else I can help you with."

    # 10. Farewells / "Goodbye"
    farewell_patterns = [
        r"^(?:bye|goodbye|see\s+you|see\s+ya|farewell|have\s+a\s+good\s+day|have\s+a\s+nice\s+day|good\s+night|cya)$"
    ]
    if any(re.search(pat, p_stripped, re.IGNORECASE) for pat in farewell_patterns):
        return "Goodbye! Have a great day, and feel free to reach out whenever you need assistance."

    return None


def clean_model_output(text: str) -> str:
    """
    Remove roleplay stage directions, unwanted conversational chatter, filler,
    and duplicate repeating sections or paragraphs.
    """
    if not text:
        return ""

    # Remove roleplay in parentheses e.g. (starts typing), (pauses for emphasis), (laughs)
    text = re.sub(
        r"\((?:starts|pauses|exhales|smiles|sighs|chuckles|laughs|clears|looking|winks|nods|typing)[^)]*\)",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove asterisks roleplay e.g. *exhales softly*, *smiles warmly*
    text = re.sub(
        r"\*(?:exhales|smiles|sighs|chuckles|laughs|looks|winks|nods|pauses)[^*]*\*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove generic stage direction if output starts with parenthetical action
    text = re.sub(r"^\([^)]+\)\s*", "", text)

    # Remove trailing conversational meta-rambling
    text = re.sub(
        r"\n+(?:Can we chat more\?|Alright then, let\'s talk about something exciting|What\'s going on in your life today\?|How does your programming go these days\?).*$",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"\((?:And\s+)?hey,\s+thanks\s+for\s+asking!\)", "", text, flags=re.IGNORECASE)

    # Collapse multiple whitespaces and excessive newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Deduplicate repeated identical paragraphs or blocks
    paragraphs = text.split("\n\n")
    seen_paras = set()
    unique_paras = []
    for p in paragraphs:
        p_strip = p.strip()
        # Normalization key (first 150 alphanumeric characters in lowercase)
        key = re.sub(r"[^a-zA-Z0-9]", "", p_strip.lower())[:150]
        if key and len(key) > 20:
            if key in seen_paras:
                continue
            seen_paras.add(key)
        unique_paras.append(p)
    text = "\n\n".join(unique_paras)

    # Deduplicate repeating consecutive lines
    lines = text.split("\n")
    deduped_lines = []
    last_line_key = ""
    for line in lines:
        line_key = re.sub(r"[^a-zA-Z0-9]", "", line.strip().lower())
        if line_key and len(line_key) > 15 and line_key == last_line_key:
            continue
        last_line_key = line_key if len(line_key) > 15 else ""

        # Filter out trailing degenerate noise lines consisting only of punctuation / symbols (e.g. | \ | $, //, #)
        if re.match(r"^[\s\|\$\\\/#*~_\-@\^=:;]+$", line):
            continue

        deduped_lines.append(line)
    text = "\n".join(deduped_lines)

    return text.strip()


class MimirPretrainedModel:
    """Production-scale pretrained language model engine for Mimir."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        # Check environment variables and local high-power checkpoints
        project_root = Path(__file__).resolve().parent.parent.parent
        tpu_checkpoint_dir = project_root / "checkpoints" / "mimir_tpu_v5e_checkpoint"
        local_135m_dir = project_root / "checkpoints" / "mimir_135m"

        if model_id is None:
            if os.environ.get("MIMIR_MODEL_PATH"):
                model_id = os.environ["MIMIR_MODEL_PATH"]
            elif os.environ.get("MIMIR_MODEL_ID"):
                model_id = os.environ["MIMIR_MODEL_ID"]
            elif tpu_checkpoint_dir.exists() and (tpu_checkpoint_dir / "config.json").exists():
                model_id = str(tpu_checkpoint_dir)
                logger.info("Found trained TPU v5e-8 checkpoint at %s", model_id)
            elif local_135m_dir.exists() and (local_135m_dir / "config.json").exists():
                model_id = str(local_135m_dir)
            else:
                model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Multi-thread CPU optimization
        if self.device == "cpu":
            num_cpus = os.cpu_count() or 4
            torch.set_num_threads(num_cpus)

        logger.info("Initializing Mimir Pretrained Engine from %s on %s...", model_id, self.device)

        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
        except Exception:
            pass

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)

        self.model.eval()

        self._param_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "Mimir Engine active: %.1fM parameters, %d vocab tokens, %d context window.",
            self.num_parameters_million,
            self.vocab_size,
            self.context_length,
        )

    @property
    def num_parameters(self) -> int:
        return self._param_count

    @property
    def num_parameters_million(self) -> float:
        return self._param_count / 1_000_000.0

    @property
    def num_parameters_billion(self) -> float:
        return self._param_count / 1_000_000_000.0

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    @property
    def context_length(self) -> int:
        for attr in ("max_position_embeddings", "max_seq_len", "n_positions", "seq_length"):
            if hasattr(self.model.config, attr):
                val = getattr(self.model.config, attr)
                if isinstance(val, int) and val > 0:
                    return val
        return 8192

    def _build_messages(
        self,
        prompt: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        rag_context: str = "",
        custom_system_prompt: Optional[str] = None,
        user_name: Optional[str] = None,
        mode: str = "standard",
    ) -> List[Dict[str, str]]:
        system_text = MIMIR_SYSTEM_PROMPT

        if custom_system_prompt and custom_system_prompt.strip():
            system_text += f"\n\n[USER CUSTOM INSTRUCTIONS]:\n{custom_system_prompt.strip()}"

        if user_name and user_name.strip():
            uname = user_name.strip()
            if uname.lower() == "shafayat":
                system_text += "\n\nThe user chatting with you is your creator, Shafayat."
            else:
                system_text += f"\n\nThe user's name is {uname}."

        if mode == "deep_reasoning":
            system_text += (
                "\n\n[MODE: DEEP REASONING]: Think step-by-step and provide a thorough, structured, logical breakdown."
            )

        messages = [{"role": "system", "content": system_text}]

        if chat_history:
            for m in chat_history:
                if m.get("role") in ("user", "assistant"):
                    messages.append({"role": m["role"], "content": m["content"]})

        user_content = prompt.strip()
        if rag_context and rag_context.strip():
            user_content = f"Reference Context:\n{rag_context.strip()}\n\nQuestion: {user_content}"

        messages.append({"role": "user", "content": user_content})
        return messages

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
        chat_history: Optional[List[Dict[str, str]]] = None,
        rag_context: str = "",
        custom_system_prompt: Optional[str] = None,
        user_name: Optional[str] = None,
        mode: str = "standard",
    ) -> str:
        """Generate a complete text response given a user prompt."""
        # 1. Direct arithmetic / math calculation routing
        math_response = handle_math_expression(prompt)
        if math_response is not None:
            return math_response

        # 2. Fast, flawless conversational intent routing
        intent_response = handle_conversational_intent(
            prompt, user_name=user_name, rag_context=rag_context
        )
        if intent_response is not None:
            return intent_response

        # 3. Extract quantity / brevity / poem constraints from prompt
        constraints = extract_user_constraints(prompt)
        count = constraints["count"]
        brief = constraints["brief"]
        is_poem = constraints.get("is_poem", False)

        # 4. Dynamic generation constraints (scaled token budget & temperature)
        prompt_len = len(prompt.strip())
        if max_new_tokens is None:
            if mode == "deep_reasoning":
                max_new_tokens = 800
            elif is_poem:
                max_new_tokens = 160
            elif brief:
                max_new_tokens = 100
            elif count is not None:
                max_new_tokens = min(max(80 * count, 180), 600)
            elif prompt_len < 40:
                max_new_tokens = 200
            else:
                max_new_tokens = 400

        if temperature is None:
            if mode == "deep_reasoning":
                temperature = 0.4
            elif is_poem:
                temperature = 0.6
            elif brief or count is not None:
                temperature = 0.2
            else:
                temperature = 0.25

        # 5. Inject constraint reminders into system prompt
        constraint_reminder = ""
        if count is not None:
            constraint_reminder += f"\n[INSTRUCTION] The user asked for exactly {count} items. Output EXACTLY {count} numbered items. Stop after item {count}."
        if brief:
            constraint_reminder += "\n[INSTRUCTION] The user asked for a brief answer. Reply in 2-4 sentences maximum."
        if is_poem:
            constraint_reminder += "\n[INSTRUCTION] Write a beautiful, concise poem in 2 to 3 stanzas. Do NOT write a story or prose."

        messages = self._build_messages(
            prompt,
            chat_history=chat_history,
            rag_context=rag_context,
            custom_system_prompt=(custom_system_prompt or "") + constraint_reminder,
            user_name=user_name,
            mode=mode,
        )
        formatted = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.35,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        result = clean_model_output(raw_text)
        # Post-generation: enforce quantity limit
        result = enforce_constraints(result, count)
        return result

    def stream_generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
        chat_history: Optional[List[Dict[str, str]]] = None,
        rag_context: str = "",
        custom_system_prompt: Optional[str] = None,
        user_name: Optional[str] = None,
        mode: str = "standard",
    ) -> Iterator[str]:
        """Stream generated text token-by-token in real time."""
        # 1. Direct arithmetic / math calculation streaming
        math_response = handle_math_expression(prompt)
        if math_response is not None:
            words = math_response.split(" ")
            for i, word in enumerate(words):
                yield word + (" " if i < len(words) - 1 else "")
                time.sleep(0.015)
            return

        # 2. Fast conversational intent streaming
        intent_response = handle_conversational_intent(
            prompt, user_name=user_name, rag_context=rag_context
        )
        if intent_response is not None:
            words = intent_response.split(" ")
            for i, word in enumerate(words):
                yield word + (" " if i < len(words) - 1 else "")
                time.sleep(0.015)
            return

        # 3. Extract quantity / brevity / poem constraints from prompt
        constraints = extract_user_constraints(prompt)
        count = constraints["count"]
        brief = constraints["brief"]
        is_poem = constraints.get("is_poem", False)

        # 4. Dynamic generation constraints (scaled token budget & temperature)
        prompt_len = len(prompt.strip())
        if max_new_tokens is None:
            if mode == "deep_reasoning":
                max_new_tokens = 800
            elif is_poem:
                max_new_tokens = 160
            elif brief:
                max_new_tokens = 100
            elif count is not None:
                max_new_tokens = min(max(80 * count, 180), 600)
            elif prompt_len < 40:
                max_new_tokens = 200
            else:
                max_new_tokens = 400

        if temperature is None:
            if mode == "deep_reasoning":
                temperature = 0.4
            elif is_poem:
                temperature = 0.6
            elif brief or count is not None:
                temperature = 0.2
            else:
                temperature = 0.25

        # 5. Inject constraint reminders into system prompt
        constraint_reminder = ""
        if count is not None:
            constraint_reminder += f"\n[INSTRUCTION] The user asked for exactly {count} items. Output EXACTLY {count} numbered items. Stop after item {count}."
        if brief:
            constraint_reminder += "\n[INSTRUCTION] The user asked for a brief answer. Reply in 2-4 sentences maximum."
        if is_poem:
            constraint_reminder += "\n[INSTRUCTION] Write a beautiful, concise poem in 2 to 3 stanzas. Do NOT write a story or prose."

        from transformers import TextIteratorStreamer

        messages = self._build_messages(
            prompt,
            chat_history=chat_history,
            rag_context=rag_context,
            custom_system_prompt=(custom_system_prompt or "") + constraint_reminder,
            user_name=user_name,
            mode=mode,
        )
        formatted = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.35,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()

        # Accumulate full response so we can enforce count constraints after generation
        accumulated = []
        item_count = 0
        stop_streaming = False

        for chunk in streamer:
            if stop_streaming:
                break
            if chunk:
                # Suppress immediate roleplay markers if any appear
                if "(starts typing)" in chunk or "(pauses" in chunk:
                    continue
                accumulated.append(chunk)
                # Early-stop: if count constraint set, monitor how many items streamed
                if count is not None:
                    combined = "".join(accumulated)
                    # Count how many numbered item starts exist
                    found = len(re.findall(r'(?:^|\n)\s*\d+[.)]\s', combined))
                    if found > count:
                        stop_streaming = True
                        trimmed = enforce_constraints(clean_model_output(combined), count)
                        accumulated = []
                        yield trimmed
                        break
                yield chunk

        thread.join()

        # For non-count streams, apply final cleanup silently (no extra yield needed)
        if accumulated and count is not None:
            combined = clean_model_output("".join(accumulated))
            yield enforce_constraints(combined, count)

