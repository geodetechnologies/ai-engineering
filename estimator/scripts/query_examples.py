"""Run five representative semantic queries against ``POST /search`` (Session 8).

Replaces the Session 7 ``compare.py`` pairwise check with real retrieval over the
persisted corpus. Each query embeds once with OpenAI (paid, tiny cost).

Usage (service running and corpus ingested with scripts/ingest_budgets.py):
    docker compose run --rm estimator python scripts/query_examples.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

API_BASE_URL = os.environ.get("API_BASE_URL", "http://estimator:8000").rstrip("/")
K = 5
PREVIEW_CHARS = 120

QUERIES: list[tuple[str, str]] = [
    ("1. Direct known component (sanity check)",
     "REST API development with JWT authentication for financial sector"),
    ("2. Semantic rephrasing (different vocabulary)",
     "secure backend service with token-based access control for banking applications"),
    ("3. Out-of-domain (should be far / irrelevant)",
     "mobile application for restaurant reservations"),
    ("4. Ambiguous, generic",
     "integration with external system"),
    ("5. Very specific technical vocabulary",
     "migration from monolith to microservices architecture using Kubernetes"),
]


def search(query: str, k: int) -> dict:
    request = urllib.request.Request(
        f"{API_BASE_URL}/search",
        data=json.dumps({"query": query, "k": k}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def component_label(hit: dict) -> str:
    """``component_id`` + component name, so chunks of the same budget are distinguishable.

    Every structural chunk starts with the same parent-budget header, so the first
    ~120 characters alone look identical across components of one budget.
    """
    name = next(
        (line.removeprefix("Component:").strip()
         for line in hit["content"].splitlines() if line.startswith("Component:")),
        "?",
    )
    return f"{hit['metadata'].get('component_id', '?')} — {name}"


def preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[: PREVIEW_CHARS - 1] + "…"


def main() -> int:
    for label, query in QUERIES:
        try:
            body = search(query, K)
        except urllib.error.URLError as exc:
            print(f"Search failed for {query!r}: {exc}", file=sys.stderr)
            return 1
        print("=" * 100)
        print(f"{label}\nQuery: {query!r}  (k={body['k']}, search_time_ms={body['search_time_ms']})")
        print("-" * 100)
        if not body["results"]:
            print("  (no results — is the corpus ingested?)")
        for rank, hit in enumerate(body["results"], start=1):
            print(f"  #{rank}  chunk_id={hit['chunk_id']:<5} distance={hit['distance']:.4f}  "
                  f"type={hit['chunk_type']}  component={component_label(hit)}")
            print(f"       {preview(hit['content'])}")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
