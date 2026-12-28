from dotenv import load_dotenv
import os
import re
from huggingface_hub import login
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

load_dotenv()
hf_token = os.getenv("HF_token")
if not hf_token:
    raise SystemExit("No HF token found.")
login(token=hf_token)

MODEL_ID="google/flan-t5-base"
STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with",
    "at", "by", "from", "is", "are", "this", "that", "those", "these",
    "about", "into", "as", "it", "its", "be", "being", "been", "was", "were",
})

def keywords(text: str) -> list[str]:
    """Return unique non-stopwords in their original order."""
    unique: dict[str, str] = {}
    for word in re.findall(r"[^\W_]+", text):
        if word.lower() not in STOPWORDS:
            unique.setdefault(word.lower(), word)
    return list(unique.values())


def one_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[0].strip() if lines else ""


def clip(text: str, max_chars: int = 160) -> str:
    line = one_line(text)
    if len(line) <= max_chars:
        return line
    # Cut at the last full word that fits.
    return line[: max_chars + 1].rsplit(" ", 1)[0][:max_chars].rstrip(" ,.;:!-")

def make_title(text: str, max_words: int = 5) -> str:
    words = keywords(text)[:max_words]
    return " ".join(w[0].upper() + w[1:] for w in words) or "Untitled"

def make_hashtags(summary: str, topic: str, count: int = 3) -> str:
    words = [w for w in keywords(f"{topic} {summary}") if len(w) >= 3]
    return " ".join(f"#{w.lower()[:24]}" for w in words[:count])

def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def process_topic(model, tokenizer, topic: str) -> tuple[str, str, str]:
    """Return a summary, a title and hashtags for the topic."""
    summary = clip(generate(
        model, tokenizer,
        f"Write one short sentence explaining this topic: {topic}",
        40,
    ), 140) or topic

    title = clip(generate(
        model, tokenizer, f"Write a short title for this text: {summary}", 16
    ))
    # Fall back to keywords if the output is empty or copies the summary.
    if not title or title.lower().rstrip(".") in summary.lower():
        title = make_title(summary)

    # A small model is unreliable at hashtags, so build them in Python.
    # Step 3: ask the model for hashtags.
    raw_tags = generate(
        model, tokenizer, f"Suggest three hashtags for this text: {summary}", 24
    )
    found = re.findall(r"#\w+", raw_tags)

    # Use the model's hashtags if there are at least three, otherwise use Python's.
    if len(found) >= 3:
        hashtags = " ".join(found[:3])
    else:
        hashtags = make_hashtags(summary, topic)

    return summary, title, hashtags

def main() -> None:
    load_dotenv()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    print("Agent is ready. Write your topic.")
    while True:
        try:
            user_input=input("> ").strip()
            if user_input.lower() in ("exit", "stop"):
                print("Bye!")
                break
            if not user_input:
                continue
            summary, title, hashtags = process_topic(model, tokenizer, user_input)
            print(f"Title: {title}\nSummary: {summary}\nHashtags: {hashtags}")
        except KeyboardInterrupt:
            print("Stopped.")
            break

if __name__ == "__main__":
    main()