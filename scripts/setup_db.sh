#!/usr/bin/env bash
# Create the local Postgres cluster, role and databases this project needs.
#
#   sudo ./scripts/setup_db.sh
#
# Idempotent: safe to re-run. Does NOT run migrations -- do that afterwards with
#   .venv/bin/python -m alembic upgrade head
#
# Why port 5433 and not 5432: on the original dev machine 5432 was already held by
# an unrelated pgvector container, and binding over it would have been destructive.
# If 5432 is free on your machine you can pass PORT=5432 and update DATABASE_URL.
set -euo pipefail

PG_VERSION="${PG_VERSION:-16}"
PORT="${PORT:-5433}"
CLUSTER="${CLUSTER:-graphrag}"
DB_USER="${DB_USER:-graphrag}"
DB_PASS="${DB_PASS:-graphrag}"
DB_NAME="${DB_NAME:-graphrag}"
TEST_DB_NAME="${TEST_DB_NAME:-graphrag_test}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "error: must run as root (installs apt packages and creates a cluster)." >&2
  echo "       sudo ./scripts/setup_db.sh" >&2
  exit 1
fi

echo "==> installing postgresql-${PG_VERSION} and pgvector"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# postgresql-${PG_VERSION}-pgvector is in Ubuntu noble/universe (0.6.0), which is
# new enough for HNSW (added in pgvector 0.5.0). If apt cannot find it, add the
# PGDG repo or build pgvector from source -- it is a small C extension.
apt-get install -y -qq "postgresql-${PG_VERSION}" "postgresql-${PG_VERSION}-pgvector"

echo "==> ensuring a cluster is serving port ${PORT}"
# Whichever cluster ends up on PORT is the one we use. Do NOT assume it is called
# ${CLUSTER}: installing postgresql-${PG_VERSION} creates a `main` cluster first, and
# modern postgresql-common picks its port by probing for a free LISTENER -- so with an
# unrelated container on 5432, `main` lands on 5433 by itself. Creating a second
# cluster pinned to the same port then produces a cluster that can never start, which
# is exactly the state an earlier version of this script left behind.
# Prefer an ONLINE cluster on that port. When two clusters are configured for the same
# port only one can be bound to it, and picking the down one by name order would then
# try to start a cluster that cannot bind -- so status is the tie-break, not the name.
existing_on_port="$(
  pg_lsclusters 2>/dev/null | tail -n +2 \
    | awk -v v="${PG_VERSION}" -v p="${PORT}" '$1 == v && $3 == p && $4 == "online" {print $2; exit}'
)"
if [[ -z "${existing_on_port}" ]]; then
  existing_on_port="$(
    pg_lsclusters 2>/dev/null | tail -n +2 \
      | awk -v v="${PG_VERSION}" -v p="${PORT}" '$1 == v && $3 == p {print $2; exit}'
  )"
fi

if [[ -n "${existing_on_port}" ]]; then
  CLUSTER="${existing_on_port}"
  echo "    cluster ${PG_VERSION}/${CLUSTER} already serves ${PORT}; using it"
elif pg_lsclusters 2>/dev/null | tail -n +2 | awk '{print $1"/"$2}' | grep -qx "${PG_VERSION}/${CLUSTER}"; then
  echo "    cluster ${PG_VERSION}/${CLUSTER} exists but is not on ${PORT}"
  echo "    (its configured port is in postgresql.conf; fix or drop it)" >&2
  pg_lsclusters >&2
  exit 1
elif ss -ltn 2>/dev/null | grep -qE "[:.]${PORT}\b"; then
  # Something that is not a Postgres cluster holds the port -- most likely a
  # container. Refuse rather than create a cluster that cannot bind.
  echo "error: port ${PORT} is already in use by something that is not a" >&2
  echo "       postgresql cluster. Choose another: sudo PORT=5434 $0" >&2
  ss -ltnp 2>/dev/null | grep -E "[:.]${PORT}\b" >&2 || true
  exit 1
else
  pg_createcluster --start -p "${PORT}" "${PG_VERSION}" "${CLUSTER}"
fi
pg_ctlcluster "${PG_VERSION}" "${CLUSTER}" start || true

PSQL="psql --port=${PORT} --host=/var/run/postgresql"

echo "==> ensuring role ${DB_USER}"
if sudo -u postgres ${PSQL} -tAc "SELECT 1 FROM pg_roles WHERE rolname='${DB_USER}'" | grep -q 1; then
  echo "    role exists"
else
  sudo -u postgres ${PSQL} -c "CREATE ROLE ${DB_USER} LOGIN PASSWORD '${DB_PASS}' CREATEDB;"
fi

for db in "${DB_NAME}" "${TEST_DB_NAME}"; do
  echo "==> ensuring database ${db}"
  if sudo -u postgres ${PSQL} -tAc "SELECT 1 FROM pg_database WHERE datname='${db}'" | grep -q 1; then
    echo "    database exists"
  else
    sudo -u postgres createdb --port="${PORT}" -O "${DB_USER}" "${db}"
  fi
  # CREATE EXTENSION needs elevated rights, so do it here as postgres rather than
  # relying on migration 0002 to have the privilege.
  echo "==> ensuring pgvector extension in ${db}"
  sudo -u postgres ${PSQL} -d "${db}" -c "CREATE EXTENSION IF NOT EXISTS vector;"
done

echo
echo "==> checking for redundant clusters"
# A previous run of this script could have created a second cluster pinned to the same
# port, which can never start. Report it rather than deleting a data directory.
pg_lsclusters 2>/dev/null | tail -n +2 \
  | awk -v v="${PG_VERSION}" -v p="${PORT}" -v keep="${CLUSTER}" \
      '$1 == v && $3 == p && $2 != keep {
         print "    WARNING: cluster " $1 "/" $2 " is also configured for port " p
         print "             and can never start. Remove it with:"
         print "               sudo pg_dropcluster " $1 " " $2
       }'

echo
echo "Done. Cluster ${PG_VERSION}/${CLUSTER} is listening on ${PORT}."
echo
echo "Next:"
echo "  echo 'DATABASE_URL=postgresql+psycopg2://${DB_USER}:${DB_PASS}@localhost:${PORT}/${DB_NAME}' >> .env"
echo "  .venv/bin/python -m alembic upgrade head"
echo "  .venv/bin/python -m scripts.check_pgvector"
