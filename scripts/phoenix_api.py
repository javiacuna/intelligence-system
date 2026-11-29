"""Small async client for the Phoenix GraphQL API (the same numbers the Phoenix UI shows)."""

from datetime import datetime, timedelta
from typing import Any

import httpx

TRACE_QUERY = """query($id: ID!, $trace: ID!) { node(id: $id) { ... on Project { trace(traceId: $trace) {
    latencyMs numSpans errorCount
    spanCountsByKind { spanKind count }
    session { sessionId }
    costSummary { prompt { tokens cost } completion { tokens cost } total { tokens cost } }
} } } }"""


class Phoenix:
    def __init__(self, base_url: str, project: str):
        self.base_url, self.project = base_url, project
        self._client = httpx.AsyncClient(base_url=base_url, timeout=30)
        self._project_id: str | None = None

    async def __aenter__(self) -> "Phoenix":
        return self

    async def __aexit__(self, *exc) -> None:
        await self._client.aclose()

    async def gql(self, query: str, variables: dict | None = None) -> dict:
        response = await self._client.post("/graphql", json={"query": query, "variables": variables or {}})
        response.raise_for_status()
        body = response.json()
        if body.get("errors"):
            raise RuntimeError(body["errors"][0]["message"])
        return body["data"]

    async def project_id(self) -> str:
        if self._project_id is None:
            data = await self.gql("{ projects { edges { node { id name } } } }")
            self._project_id = next((e["node"]["id"] for e in data["projects"]["edges"]
                                     if e["node"]["name"] == self.project), None)
            if self._project_id is None:
                raise RuntimeError(f"Phoenix no tiene el proyecto {self.project!r}")
        return self._project_id

    async def trace(self, trace_id: str) -> dict[str, Any] | None:
        data = await self.gql(TRACE_QUERY, {"id": await self.project_id(), "trace": trace_id})
        raw = data["node"]["trace"]
        if raw is None:
            return None
        cost = raw.get("costSummary") or {}
        return {
            "latency_s": round((raw["latencyMs"] or 0) / 1000, 2), "spans": raw["numSpans"], "errors": raw["errorCount"],
            "kinds": {k["spanKind"]: k["count"] for k in raw["spanCountsByKind"]},
            "session": (raw.get("session") or {}).get("sessionId"),
            "prompt_tokens": int((cost.get("prompt") or {}).get("tokens") or 0),
            "completion_tokens": int((cost.get("completion") or {}).get("tokens") or 0),
            "cost_usd": round((cost.get("total") or {}).get("cost") or 0, 6),
        }

    async def latency_quantiles(self, start: datetime, end: datetime) -> dict[str, float | None]:
        window = {"start": (start - timedelta(seconds=5)).isoformat(), "end": (end + timedelta(seconds=30)).isoformat()}
        data = await self.gql(
            """query($id: ID!, $range: TimeRange) { node(id: $id) { ... on Project {
                 p50: latencyMsQuantile(probability: 0.5, timeRange: $range)
                 p95: latencyMsQuantile(probability: 0.95, timeRange: $range) } } }""",
            {"id": await self.project_id(), "range": window})
        return {"p50_ms": data["node"]["p50"], "p95_ms": data["node"]["p95"]}
