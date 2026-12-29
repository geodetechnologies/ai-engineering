"""Session 09 pre-work: trace a raw transcript through the current (Session 08) system.

Client-only script. It does not modify the service: it calls OpenAI directly to inspect the
query vector (the service exposes no vector endpoint) and calls the existing POST /search.

Usage:
    python scripts/trace_s09.py [examples/transcripts/02_ambiguous.txt]

Environment:
    OPENAI_API_KEY   required for step 1
    AI_SERVICE_URL   default http://localhost:8010
"""

import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

EMBEDDING_MODEL = "text-embedding-3-small"  # same model the ingestion uses (app/embedder.py)
SEARCH_MAX_CHARS = 2000  # SearchRequest.query max_length (app/schemas.py)
TOP_K = 5


def post_json(url: str, payload: dict, headers: dict | None = None) -> tuple[int, dict]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def embed(text: str) -> list[float]:
    status, body = post_json(
        "https://api.openai.com/v1/embeddings",
        {"model": EMBEDDING_MODEL, "input": text},
        {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
    )
    if status != 200:
        raise SystemExit(f"OpenAI embeddings failed: {status} {body}")
    return body["data"][0]["embedding"]


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/transcripts/02_ambiguous.txt")
    base_url = os.environ.get("AI_SERVICE_URL", "http://localhost:8010").rstrip("/")
    transcript = path.read_text(encoding="utf-8")
    print(f"# Trace of {path.name}: {len(transcript)} chars\n")

    print("## Step 1 - embed the full transcript")
    vector = embed(transcript)
    norm = math.sqrt(sum(value * value for value in vector))
    print(f"model={EMBEDDING_MODEL} dimension={len(vector)} norm={norm:.6f}")
    print(f"first={vector[0]:.6f} last={vector[-1]:.6f}\n")

    print("## Step 2a - POST /search with the full transcript")
    status, body = post_json(f"{base_url}/search", {"query": transcript, "k": TOP_K})
    print(f"HTTP {status}")
    print(json.dumps(body, indent=2, ensure_ascii=False)[:1500], "\n")

    print(f"## Step 2b - POST /search with the first {SEARCH_MAX_CHARS} chars")
    truncated = transcript[:SEARCH_MAX_CHARS]
    print(f"dropped tail: {transcript[SEARCH_MAX_CHARS:][:200]!r}...")
    status, body = post_json(f"{base_url}/search", {"query": truncated, "k": TOP_K})
    print(f"HTTP {status}")
    results = body.get("results", [])
    raw = {**body, "query": f"<{len(truncated)} chars omitted>"}
    print(json.dumps(raw, indent=2, ensure_ascii=False), "\n")

    print("## Step 3 - summary per chunk")
    for rank, chunk in enumerate(results, start=1):
        meta = chunk["metadata"]
        print(
            f"{rank}. distance={chunk['distance']:.4f} budget={meta.get('budget_id')} "
            f"component={meta.get('component_id')} sector={meta.get('client_sector')} "
            f"tech={meta.get('main_technology')} hours={meta.get('estimated_hours')}"
        )
        print(f"   {chunk['content'][:160]!r}")


if __name__ == "__main__":
    main()
