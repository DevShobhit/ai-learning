import re

PHONE_REGEX = re.compile(r"\+?\d[\d\s\-]{8,}\d")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")

def sanitize_pii(text: str) -> str:
    if not text:
        return ""
    text = PHONE_REGEX.sub("[PHONE]", text)
    text = EMAIL_REGEX.sub("[EMAIL]", text)
    return text
