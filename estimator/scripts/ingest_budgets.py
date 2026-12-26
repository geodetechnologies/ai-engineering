"""Ingest every budget under ``data/budgets/`` through ``POST /embeddings/ingest``.

Idempotent: a 409 (already ingested) is reported and skipped, so re-running is safe.
Each run of a NEW document embeds its chunks with OpenAI (paid, tiny cost).

Usage (with the ``estimator`` service running):
    docker compose run --rm estimator python scripts/ingest_budgets.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_BASE_URL = os.environ.get("API_BASE_URL", "http://estimator:8000").rstrip("/")
BUDGETS_DIR = Path(os.environ.get("BUDGETS_DIR", "data/budgets"))


def post_json(path: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{API_BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def main() -> int:
    files = sorted(BUDGETS_DIR.glob("*.json"))
    if not files:
        print(f"No budgets found in {BUDGETS_DIR}", file=sys.stderr)
        return 1
    failures = 0
    for file in files:
        payload = {
            "source_path": file.as_posix(),
            "document_type": "historical_budget",
            "content": json.loads(file.read_text(encoding="utf-8")),
        }
        status, body = post_json("/embeddings/ingest", payload)
        if status == 200:
            print(f"OK   {file.name}: document_id={body['document_id']} "
                  f"chunks={body['chunks_created']} time={body['ingestion_time_ms']}ms")
        elif status == 409:
            print(f"SKIP {file.name}: already ingested (document_id={body['document_id']})")
        else:
            failures += 1
            print(f"FAIL {file.name}: HTTP {status} {body}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
