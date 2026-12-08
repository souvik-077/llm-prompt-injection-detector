import re
import unicodedata

MAX_LEN = 2000

def sanitize(text):
    text = str(text)
    # 1. Convert look-alike characters (e.g. fullwidth letters) to normal ones
    text = unicodedata.normalize("NFKC", text)
    # 2. Remove invisible and control characters (zero-width spaces etc.)
    text = "".join(ch for ch in text
                   if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t")
    # 3. Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # 4. Limit the input length
    return text[:MAX_LEN]