import re

from dotenv import load_dotenv
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = "google/flan-t5-base"
UNKNOWN = "I don't know."

FAV_PAT = re.compile(r"\bmy (?:favou?rite|best)\s+(\w+)\s+is\s+([^.!?,]+)", re.I)
LIKE_PAT = re.compile(r"\bi (?:like|love)\s+([^.!?,]+)", re.I)
QUESTION_PAT = re.compile(
    r"(what|who|which|when|where|why|how|do|does|did|can|could|is|are|am)\b", re.I
)

history: list[str] = []
favorites: dict[str, str] = {}
likes: list[str] = []


def normalize_key(word: str) -> str:
    word = word.lower().strip()
    mapping = {"sports": "sport", "foods": "food", "songs": "song", "movies": "movie"}
    return mapping.get(word, word)


def is_question(message: str) -> bool:
    return message.endswith("?") or bool(QUESTION_PAT.match(message))


def store_fact(message: str) -> bool:
    """Store a favorite or a like. Return True if something was found."""
    if match := FAV_PAT.search(message):
        favorites[normalize_key(match.group(1))] = match.group(2).strip()
        return True
    if match := LIKE_PAT.search(message):
        likes.append(match.group(1).strip())
        return True
    return False


def answer_from_facts(message: str) -> str | None:
    """Answer a question about the user from stored facts."""
    msg = message.lower()
    for key, value in favorites.items():
        if re.search(rf"\b{re.escape(key)}s?\b", msg):
            return f"You said your favorite {key} is {value}."
    if re.search(r"\bfavou?rites\b", msg) and favorites:
        listed = ", ".join(f"{k}: {v}" for k, v in favorites.items())
        return f"Your favorites are {listed}."
    if re.search(r"\bdo i (like|love)\b", msg) and likes:
        return f"You said you like {', '.join(likes)}."
    if re.search(r"\bmy favou?rite\b|\bdo i (like|love)\b", msg):
        return "You haven't told me that yet."
    return None


def respond(model, tokenizer, message: str) -> str:
    if not is_question(message):
        if store_fact(message):
            return "Got it."
    elif recall := answer_from_facts(message):
        return recall

    context = "\n".join(history[-6:]) or "(no prior messages)"
    prompt = (
        "Answer the user in one short sentence using the conversation.\n\n"
        f"Conversation:\n{context}\n\nQuestion:\n{message}\n\nShort answer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=40)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer or UNKNOWN


def main() -> None:
    load_dotenv()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    print("Memory agent ready. Type anything, or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not user_input:
            continue

        answer = respond(model, tokenizer, user_input)
        history.extend([f"You: {user_input}", f"Agent: {answer}"])
        print(f"Agent: {answer}\n")


if __name__ == "__main__":
    main()