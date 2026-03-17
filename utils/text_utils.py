from __future__ import annotations

import re


def clean_text(text: str) -> str:
    if not text:
        return ""

    cleaned = text.replace("\u00a0", " ")
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
