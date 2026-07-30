#!/usr/bin/env bash
# Run the Streamlit front end.
#
#   ./scripts/run_ui.sh              # http://localhost:8501
#
# The API must be running separately (./scripts/run_dev.sh). This process is a pure
# HTTP client -- it never imports graph_rag, never opens a database connection, and never
# loads the embedding model. See ui/api_client.py for why.
set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${UI_PORT:-8501}"
export GRAPH_RAG_API_URL="${GRAPH_RAG_API_URL:-http://127.0.0.1:8000}"

if ! .venv/bin/python -c "import streamlit" 2>/dev/null; then
  echo "streamlit is not installed. Run:" >&2
  echo "  .venv/bin/python -m pip install -r requirements-ui.txt" >&2
  exit 1
fi

echo "==> API at ${GRAPH_RAG_API_URL}"
echo "==> UI  at http://localhost:${PORT}"

# `python -m streamlit` rather than the console script, per the CLAUDE.md note about
# brittle venv shebangs. `--server.headless` stops it trying to open a browser over ssh.
exec .venv/bin/python -m streamlit run ui/app.py \
  --server.port "${PORT}" \
  --server.headless true \
  --browser.gatherUsageStats false
