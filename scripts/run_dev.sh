#!/usr/bin/env bash
# Run the API for development.
#
#   ./scripts/run_dev.sh
#
# --workers 1 is REQUIRED, not a preference: the worker thread, the job queue, the
# Docling converter and the embedding model all live in-process. N workers would mean
# N queues, N converters, N models and N reconcilers racing the same rows.
#
# `python -m uvicorn` rather than the venv's `uvicorn` console script: those shebangs
# break if the venv is ever copied between machines.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m uvicorn graph_rag.api.main:app \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" --workers 1 "$@"
