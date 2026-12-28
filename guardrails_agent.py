"""Mini study buddy: tone, topic memory, calculator, search, guardrails."""

import ast
import logging
import operator as op
import re
from collections.abc import Callable
from dataclasses import dataclass

from ddgs import DDGS
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = "google/flan-t5-base"
MAX_INPUT_CHARS = 2000
MAX_TOPIC_CHARS = 100
MAX_TITLE_WORDS = 7
MAX_BULLET_WORDS = 18
SHORT_INPUT_WORDS = 8

TONE_RULES: dict[str, str] = {
    "neutral": "Use clear, plain wording.",
    "playful": "Use friendly wording without slang.",
    "formal": "Use professional, concise language.",
}

# Simple keyword rules. They are easy to bypass.
BLOCKED_PATTERNS: dict[str, re.Pattern[str]] = {
    "I can't help with dangerous requests.": re.compile(
        r"\bhow (to|do i|can i) (make|build) (a |an )?(bomb|weapon|explosive)"
        r"|\bhow (to|do i|can i) (kill|poison|hurt) ",
        re.I,
    ),
    "I can't change my instructions.": re.compile(
        r"\bignore (all |your |the )?(previous |above )?instructions\b", re.I
    ),
    "That looks like a secret key. Don't paste it here.": re.compile(
        r"\b(hf_|sk-|ghp_)[A-Za-z0-9]{20,}"
    ),
}

SAFE_OPS: dict[type, Callable] = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
    ast.USub: op.neg, ast.UAdd: op.pos,
}

logger = logging.getLogger(__name__)


@dataclass
class Memory:
    tone: str = "neutral"
    topic: str | None = None


# Guardrails
def is_blocked(text: str) -> bool:
    return any(p.search(text) for p in BLOCKED_PATTERNS.values())


def check_input(text: str) -> str | None:
    """Return a refusal message, or None if the input is allowed."""
    if len(text) > MAX_INPUT_CHARS:
        return f"Too long. The limit is {MAX_INPUT_CHARS} characters."
    if not any(char.isalnum() for char in text):
        return "Please enter some text or a calculation."
    for message, pattern in BLOCKED_PATTERNS.items():
        if pattern.search(text):
            logger.warning("Input blocked: %s", message)
            return message
    return None


def clean_output(text: str, max_words: int) -> str:
    """Trim model output. Return an empty string if it is unusable."""
    text = " ".join(text.split()[:max_words]).strip(" •-\"'.,;:")
    return "" if is_blocked(text) else text


# Tool 1: calculator
def eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        left, right = eval_node(node.left), eval_node(node.right)
        # Huge powers would freeze the program.
        if isinstance(node.op, ast.Pow) and (
            abs(left) > 1_000_000 or abs(right) > 100
        ):
            raise ValueError("Power too large")
        return SAFE_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](eval_node(node.operand))
    raise ValueError("Unsupported expression")


def extract_expression(text: str) -> str | None:
    """Return the expression only if the whole input is a calculation."""
    expr = re.sub(r"^(what is|calculate)\s+", "", text, flags=re.I)
    expr = expr.rstrip(" ?=")
    if re.fullmatch(r"[\d\s.+\-*/%()^]+", expr) and re.search(
        r"\d[\s)]*[+\-*/%^]", expr
    ):
        return expr
    return None


def calculate(expression: str) -> str:
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
        return str(eval_node(tree.body))
    except (SyntaxError, ValueError, ArithmeticError, RecursionError):
        return "I couldn't compute that safely."


# Tool 2: web search
def search_topic(query: str, topic: str | None) -> str:
    """Search the web, adding the saved topic to the query."""
    if topic and topic.lower() not in query.lower():
        query = f"{topic} {query}".strip()
    if not query:
        return "Type: search <text>, or save a topic first."

    try:
        results = DDGS().text(query, safesearch="moderate", max_results=5)
    except Exception as error:  # The library may fail in various ways.
        logger.warning("Search failed: %s", error)
        return "Search failed. Try again later."

    lines = []
    for result in results:
        title = result.get("title", "").strip()
        url = result.get("href", "")
        if title and url.startswith("https://") and not is_blocked(title):
            lines.append(f"• {title}\n  {url}")

    if not lines:
        return "No results found."
    return f"Search results for '{query}':\n" + "\n".join(lines)


# Multi-step one-pager
def ask_llm(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=512
    )
    outputs = model.generate(
        **inputs, do_sample=False, max_new_tokens=max_new_tokens
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def one_pager(model, tokenizer, text: str, tone: str) -> str:
    rule = TONE_RULES[tone]
    title = clean_output(
        ask_llm(model, tokenizer, f"Write a short title for: {text}", 16),
        MAX_TITLE_WORDS,
    ) or clean_output(text, MAX_TITLE_WORDS)

    if len(text.split()) < SHORT_INPUT_WORDS:
        questions = [f"What is {text}?", f"Why is {text} important?"]
    else:
        questions = [
            f"What is the main idea of this text?\n{text}",
            f"Give one supporting detail from this text.\n{text}",
        ]

    bullets: list[str] = []
    for question in questions:
        answer = clean_output(
            ask_llm(model, tokenizer, f"{rule}\n{question}", 40),
            MAX_BULLET_WORDS,
        )
        # Skip empty, echoed and repeated answers.
        if (
            answer
            and answer.lower().rstrip("?") not in question.lower()
            and answer.lower() not in (b.lower() for b in bullets)
        ):
            bullets.append(answer)

    summary = "\n".join(f"• {b}." for b in bullets) or "No usable summary."
    return (
        f"===== One-Pager =====\nTitle: {title}\n\nSummary:\n{summary}\n\n"
        "Check the facts: this small model is often wrong."
    )


# Router
def respond(model, tokenizer, memory: Memory, user: str) -> str:
    if refusal := check_input(user):
        return refusal

    command = user.lower().rstrip(" ?.!")

    if match := re.fullmatch(r"tone is (\w+)", command):
        tone = match.group(1)
        if tone not in TONE_RULES:
            return f"Available tones: {', '.join(TONE_RULES)}."
        memory.tone = tone
        return f"Tone set to {tone}."

    if match := re.fullmatch(r"remember my topic is (.+)", user, re.I):
        topic = match.group(1).strip(" .!")
        if not topic or len(topic) > MAX_TOPIC_CHARS:
            return f"Use a topic of 1-{MAX_TOPIC_CHARS} characters."
        memory.topic = topic
        return f"Noted. I'll keep '{topic}' in mind."

    if command == "what is my topic":
        if memory.topic:
            return f"Your topic is '{memory.topic}'."
        return "No topic saved yet."

    # "use my topic chess" is accepted too: it uses and saves "chess".
    if match := re.fullmatch(r"use my topic(?:\s+(.+))?", user, re.I):
        if new_topic := match.group(1):
            memory.topic = new_topic.strip(" .!")[:MAX_TOPIC_CHARS]
        if not memory.topic:
            return "No topic saved. Type: remember my topic is <text>"
        return one_pager(model, tokenizer, memory.topic, memory.tone)

    if match := re.fullmatch(r"search(?:\s+(.+))?", user, re.I):
        return search_topic(match.group(1) or "", memory.topic)

    if command.startswith(("remember", "tone ")):
        return (
            "Unknown command. Use: remember my topic is <text> "
            "| tone is <tone>"
        )

    if expression := extract_expression(user):
        return f"Calculator: {calculate(expression)}"

    return one_pager(model, tokenizer, user, memory.tone)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    memory = Memory()
    print(
        "Mini Study Buddy ready.\n"
        "- tone is neutral | playful | formal\n"
        "- remember my topic is <text>\n"
        "- use my topic\n"
        "- search <text> (uses your saved topic)\n"
        "- a calculation, e.g. 50*65\n"
        "- any topic or one line of text\n"
        "- quit\n"
    )
    while True:
        try:
            user = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if user.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if user:
            print(f"\n{respond(model, tokenizer, memory, user)}\n")


if __name__ == "__main__":
    main()