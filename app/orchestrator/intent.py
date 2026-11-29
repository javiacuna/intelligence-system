"""What a request needs, decided in code (not by an LLM) so the supervisor's rubric is predictable.

- market: reviews and prices → researcher + analyst ("¿cuál conviene?", "¿qué opinan?", "¿cuánto cuesta?")
- knowledge: the documentation (RAG) → knowledge agent ("¿cuánto dura la batería?", "¿qué cubre la garantía?",
  "¿puedo devolverlo?")
A request can need both ("¿cuál conviene para el gimnasio y qué garantía tiene?"). A request that matches
neither falls back to market (the original behaviour of the system).

The keywords are prefixes over normalized text (lowercase, no accents), so "garantía", "garantias" and
"garantizan" all match "garanti".
"""

import re
from dataclasses import dataclass

from app.orchestrator.data.sources import PRODUCTS, normalize, products_mentioned
from app.rag.text import STOPWORDS

MARKET_TERMS = (
    "opin", "resen", "review", "valoracion", "puntaje", "estrella", "sentimiento", "queja", "critica",
    "precio", "cuesta", "cuestan", "sale ", "salen", "barat", "caro", "tienda", "presupuesto", "alcanza",
    "conviene", "convien", "recomend", "mejor", "peor", "compar", "ranking", " vs", "versus",
)
KNOWLEDGE_TERMS = (
    "garanti", "devol", "devuelv", "cambi", "reembols", "reintegr", "politica", "cuota", "reclamo",
    "especificacion", "ficha", "tecnic", "bateria", "autonomia", "carga", "cargar", "peso", "pesa",
    "bluetooth", "multipunto", "codec", "ldac", "resisten", "agua", "sudor", "ipx", "ip67", "sumerg",
    "lluvia", "pileta", "playa", "microfono", "firmware", "actualiz", "configur", "empareja", "resete",
    "restablec", "desconect", "limpi", "cuidado", "bisagra", "manual", "partylink", "powerbank", "caja",
    "incluye", "alcance", "drivers", "watts", " w ", "dura ",
)


@dataclass(frozen=True)
class Needs:
    market: bool
    knowledge: bool

    def describe(self) -> str:
        yes_no = lambda flag: "sí" if flag else "no"  # noqa: E731
        return (f"datos de mercado (reseñas y precios): {yes_no(self.market)}; "
                f"documentación (fichas, garantías, políticas, FAQ): {yes_no(self.knowledge)}")


def classify(question: str) -> Needs:
    text = f" {normalize(question)} "
    market = any(term in text for term in MARKET_TERMS)
    knowledge = any(term in text for term in KNOWLEDGE_TERMS)
    if not market and not knowledge:
        return Needs(market=True, knowledge=False)
    return Needs(market=market, knowledge=knowledge)


def requested_products(task: str, context: str = "") -> list[str]:
    """Products of the current question; for a follow-up without products ("¿y la garantía?"), the ones of the
    conversation so far."""
    return products_mentioned(task) or (products_mentioned(context) if context else [])


# Names that look like a product (CamelCase or with a number) but are stores, certifications or features
NOT_PRODUCTS = {"tecnoshop", "audioworld", "megastore", "partylink", "ipx4", "ip67", "ipx7", "ldac", "aac", "sbc",
                "usb", "usb-c", "anc", "bt", "bluetooth", "wifi", "hz", "khz", "mah", "db", "firmware", "version",
                "modelo", "auriculares", "parlante", "ficha"}
_NAME = re.compile(r"\b[A-Z][\w.-]*(?:[ ][A-Z0-9][\w.-]*)*")


def unknown_products(text: str) -> list[str]:
    """Product-like names that are NOT in the catalog ("SonicWave 9000", "XB-500"), so the system can say it has
    no data about them instead of answering with another product's documentation.
    A name counts when it is CamelCase or has a number; stores and features (TecnoShop, IPX4, LDAC) do not."""
    catalog = [normalize(p) for p in PRODUCTS] + [a for info in PRODUCTS.values() for a in info["aliases"]]
    found = []
    for match in _NAME.finditer(text):
        name = match.group(0).strip(" -.")
        words = [w for w in re.split(r"[ ]", name) if w]
        # "Los XB-500" → "XB-500", "TecnoShop SonicWave 9000" → "SonicWave 9000", "Firmware 2.1.4" → "2.1.4"
        while words and (normalize(words[0]) in NOT_PRODUCTS or normalize(words[0]) in STOPWORDS):
            words.pop(0)
        name = " ".join(words)
        norm = normalize(name)
        looks_like_product = any(ch.isdigit() for ch in name) or any(re.search(r"[a-z][A-Z]", w) for w in words)
        just_a_number = norm.replace(".", "").replace("-", "").isdigit()
        if (len(name) > 2 and looks_like_product and norm not in NOT_PRODUCTS and not just_a_number
                and not any(c in norm or norm in c for c in catalog)):
            found.append(name)
    return list(dict.fromkeys(found))
