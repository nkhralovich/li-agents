"""Tool-enabled agent: calculator, web search and an LLM fallback."""

import ast
import logging
import operator as op
import re
from collections.abc import Callable
from urllib.parse import quote

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = "google/flan-t5-base"
WIKI_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "li-agents-course/0.1 (https://github.com/nkhralovich/li-agents)"
MAX_EXPONENT = 100
MAX_BASE = 1_000_000

logger = logging.getLogger(__name__)

SAFE_OPS: dict[type, Callable] = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
    ast.USub: op.neg, ast.UAdd: op.pos,
}

OFFLINE_FACTS: dict[str, str] = {
    "capital of japan": "Tokyo",
    "capital of france": "Paris",
    "capital of germany": "Berlin",
    "who founded hugging face": (
        "Clément Delangue, Julien Chaumond, and Thomas Wolf."
    ),
    "what is langchain": (
        "LangChain is a framework for building LLM-powered apps "
        "using chains, tools, and agents."
    ),
    "define agentic ai": (
        "Agentic AI refers to AI systems that can plan, choose tools, "
        "and act autonomously toward goals."
    ),
}

SEARCH_PAT = re.compile(
    r"\b(who|when|where|what is|what's|what are|latest|capital|define|search|"
    r"find|founder|founded|meaning of)\b",
    re.I,
)
PREFIX_PAT = re.compile(
    r"^(what is|what's|what are|who is|define|search for|search|find|"
    r"meaning of)\s+((a|an|the)\s+)?",
    re.I,
)
# Two numbers joined by an operator.
OPERATION_PAT = re.compile(r"\d[\s)]*(\*\*|//|[+\-*/%^])[\s(+\-]*\d")


# Tool 1: calculator
def extract_expression(text: str) -> str | None:
    """Return the first arithmetic expression found in the text."""
    for candidate in re.findall(r"[-+(\s]*\d[\d\s.+\-*/%()^]*", text):
        if OPERATION_PAT.search(candidate):
            return candidate.strip()
    return None


def eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        left, right = eval_node(node.left), eval_node(node.right)
        # Huge powers would freeze the program.
        if isinstance(node.op, ast.Pow) and (
            abs(left) > MAX_BASE or abs(right) > MAX_EXPONENT
        ):
            raise ValueError("Power too large")
        return SAFE_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](eval_node(node.operand))
    raise ValueError("Unsupported expression")


def safe_calculate(expression: str) -> str:
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
        return str(eval_node(tree.body))
    except (SyntaxError, ValueError, ArithmeticError, RecursionError):
        return "I couldn't compute that safely."


# Tool 2: search
def canon(query: str) -> str:
    """Lowercase, remove punctuation and collapse spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", query.lower()).split())


def offline_answer(query: str) -> str | None:
    padded = f" {canon(query)} "
    for key, value in OFFLINE_FACTS.items():
        if f" {key} " in padded:
            return value
    return None


def ddgs_search(query: str) -> str | None:
    try:
        results = DDGS().text(query, region="us-en", max_results=3)
    except Exception as error:  # The library may fail in various ways.
        logger.warning("DDGS search failed: %s", error)
        return None
    if not results:
        return None
    title = results[0].get("title", "").strip()
    body = results[0].get("body", "").strip()
    return f"{title} - {body}".strip(" -") or None


def wiki_summary(query: str) -> str | None:
    term = PREFIX_PAT.sub("", query).strip(" ?!.,")
    if not term:
        return None
    title = quote((term[0].upper() + term[1:]).replace(" ", "_"), safe="")
    try:
        response = requests.get(
            WIKI_URL + title, headers={"User-Agent": USER_AGENT}, timeout=5
        )
        response.raise_for_status()
        extract = response.json().get("extract", "")
    except (requests.RequestException, ValueError) as error:
        logger.warning("Wikipedia lookup failed: %s", error)
        return None
    return extract.split(". ")[0] or None


# LLM
def ask_llm(model, tokenizer, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=40)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer or "No results found."


# Router
def agent_reply(model, tokenizer, user_input: str) -> str:
    if expression := extract_expression(user_input):
        return f"Calculator: {safe_calculate(expression)}"
    if fact := offline_answer(user_input):
        return f"Offline fact: {fact}"
    if SEARCH_PAT.search(user_input):
        if hit := ddgs_search(user_input) or wiki_summary(user_input):
            return f"Search: {hit}"
    return ask_llm(
        model, tokenizer, f"Answer in one short sentence: {user_input}"
    )


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    load_dotenv()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    print("Tool agent ready. Type a question, or 'quit' to stop.\n")

    while True:
        try:
            query = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if query.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if query:
            print(f"\n{agent_reply(model, tokenizer, query)}\n")


if __name__ == "__main__":
    main()