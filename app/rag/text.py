"""Text normalization shared by BM25 and the offline embeddings."""

import re
import unicodedata

STOPWORDS = set(
    "a al algo como con cual cuales cuando de del el en entre es esa ese eso esta este esto hay la las lo los "
    "mas me mi muy no o para pero por que se sea si sin sobre su sus tambien te tiene un una uno unos y ya "
    "puedo hago hace hacer debo cuanto cuanta cuantos cuantas donde"
    .split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, no accents, alphanumeric tokens (keeps "ipx4", "usb", "5.3" → "5", "3"), no Spanish stopwords.

    BM25 needs it: its default only splits on spaces, so "garantía," and "garantia" would not match.
    """
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text) if len(t) > 1 and t not in STOPWORDS]


def stem(token: str) -> str:
    """Minimal Spanish stemming: singular and plural match ("bisagras" = "bisagra", "baterias" = "bateria",
    "devoluciones" = "devolucion"). A real stemmer (Snowball) would go further; this covers the common case
    without another dependency."""
    if len(token) > 5 and token.endswith("es") and token[-3] in "lrndzj":   # auriculares, devoluciones
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token
