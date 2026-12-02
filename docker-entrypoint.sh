#!/bin/sh
# Build the synthetic scenario data if it is missing (a fresh volume), then start the API.
set -e
if [ ! -f artifacts/scenarios.db ]; then
  python -m src.data
fi
exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 20
