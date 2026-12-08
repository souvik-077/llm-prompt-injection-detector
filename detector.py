import re
import joblib
from sanitizer import sanitize

pipeline = joblib.load("char_pipeline.pkl")

BLOCK_THRESHOLD = 0.60   # at or above: block (tuned on validation data)
WARN_THRESHOLD = 0.30    # between warn and block: warn / hold for review (tuned on validation data)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def check_prompt(prompt):
    safe_text = sanitize(prompt)
    cleaned = clean_text(safe_text)
    p_attack = pipeline.predict_proba([cleaned])[0][1]
    if p_attack >= BLOCK_THRESHOLD:
        return safe_text, "PROMPT INJECTION", p_attack, "BLOCKED"
    if p_attack >= WARN_THRESHOLD:
        return safe_text, "SUSPICIOUS", p_attack, "WARNING - held for review, not sent to LLM"
    return safe_text, "SAFE", p_attack, "ALLOWED - sanitized prompt sent to LLM"

if __name__ == "__main__":
    print("LLM Prompt Injection Detector (type 'exit' to quit)")
    while True:
        prompt = input("\nEnter a prompt: ")
        if prompt.strip().lower() == "exit":
            break
        safe_text, prediction, p_attack, action = check_prompt(prompt)
        print("Sanitized          :", safe_text)
        print("Prediction         :", prediction)
        print(f"Attack probability : {p_attack * 100:.0f}%")
        print("Action             :", action)
