"""Draws the graph AS COMPILED (LangGraph's own Mermaid), so the README diagram can be checked against the code.

    python scripts/draw_graph.py      → docs/grafo_langgraph.mmd (and .png if mmdc is installed)
"""

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LLM_PROVIDER", "fake")   # drawing needs no model or key

import fakeredis  # noqa: E402

from app.checkpointer import AsyncRedisCheckpointer  # noqa: E402
from app.config import Settings  # noqa: E402
from app.graph import build_task_graph  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"


async def compiled_mermaid() -> str:
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    graph = build_task_graph(AsyncRedisCheckpointer(redis), redis, Settings(phoenix_enabled=False))
    await redis.aclose()
    return graph.get_graph(xray=True).draw_mermaid()


def main() -> None:
    mermaid = asyncio.run(compiled_mermaid())
    target = DOCS / "grafo_langgraph.mmd"
    target.write_text(mermaid, encoding="utf-8")
    print(f"{target.relative_to(DOCS.parent)}: {len(mermaid.splitlines())} líneas")
    if shutil.which("mmdc"):   # optional: the PNG (Mermaid CLI)
        png = target.with_suffix(".png")
        subprocess.run(["mmdc", "-i", str(target), "-o", str(png), "-b", "white", "-s", "2", "-q"], check=True)
        print(png.relative_to(DOCS.parent))


if __name__ == "__main__":
    main()
