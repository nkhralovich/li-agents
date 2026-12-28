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

def main() -> None:
    load_dotenv()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    print("Agent is ready. What do you want to know?")
    while True:
        try:
            user_input=input("> ").strip()
            if user_input.lower() in ("exit", "stop"):
                print("Bye!")
                break
            if not user_input:
                continue

            inputs = tokenizer(user_input, return_tensors="pt")
            outputs = model.generate(**inputs, max_new_tokens=100)
            print(tokenizer.decode(outputs[0], skip_special_tokens=True))
        except KeyboardInterrupt:
            print("Stopped.")
            break

if __name__ == "__main__":
    main()