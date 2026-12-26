"""Metni, mümkün olduğunca paragraf ve cümle sınırlarından bölerek parçalara ayırır."""

import re

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    """Metni en fazla `size` uzunluğunda, ayırıcıları koruyan küçük parçalara böler."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        pieces: list[str] = []
        parts = text.split(sep)
        for j, part in enumerate(parts):
            piece = part + sep if j < len(parts) - 1 else part
            if not piece:
                continue
            if len(piece) > size:
                pieces.extend(_split(piece, size, separators[i + 1 :]))
            else:
                pieces.append(piece)
        return pieces
    return [text[i : i + size] for i in range(0, len(text), size)]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = _normalize(text)
    if not text:
        return []

    chunks: list[str] = []
    current = ""
    for piece in _split(text, size, SEPARATORS):
        if current and len(current) + len(piece) > size:
            chunks.append(current.strip())
            # Bağlam kopmasın diye önceki parçanın sonunu yeni parçanın başına taşı.
            tail = current[-overlap:] if overlap else ""
            space = tail.find(" ")
            current = tail[space + 1 :] if space != -1 else tail
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks
