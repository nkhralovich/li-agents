from dotenv import load_dotenv
import os
from huggingface_hub import login
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

load_dotenv()
hf_token = os.getenv("HF_token")
if not hf_token:
    raise SystemExit("No HF token found.")
login(token=hf_token)

MODEL_ID="google/flan-t5-base"
TEMPLATE="Write one clean original one line joke about {topic}. Format:  setup - punchline. Keep it under 18 words."

def make_joke(model, tokenizer, topic: str = "data engineers") -> str:
    inputs = tokenizer(TEMPLATE.format(topic=topic), return_tensors="pt")
    outputs = model.generate(
        **inputs, max_new_tokens=40, do_sample=True, temperature=0.9
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def main() -> None:
    load_dotenv()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    print("Agent is ready. Press enter to read a joke about data engineering or put your own topic.")
    while True:
        try:
            user_input=input("> ").strip()
            if user_input.lower() in ("exit", "stop"):
                print("Bye!")
                break
            print(make_joke(model, tokenizer, user_input or "data engineers"))
        except KeyboardInterrupt:
            print("Stopped.")
            break

if __name__ == "__main__":
    main()