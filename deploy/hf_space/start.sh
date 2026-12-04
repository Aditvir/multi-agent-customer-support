#!/usr/bin/env bash
# Starts Postgres and Redis inside the container, prepares the data, then runs the API on $PORT.
# Postgres refuses to run as root; some hosts run the app as root, so then it is started as the "postgres" user.
set -euo pipefail

PGBIN=$(ls -d /usr/lib/postgresql/*/bin | head -1)
PGDATA=/tmp/pgdata
PGLOG=/tmp/pg.log
AS_PG=""
if [ "$(id -u)" = "0" ]; then
  AS_PG="runuser -u postgres --"
  mkdir -p "$PGDATA"
  chown postgres:postgres "$PGDATA"
  touch "$PGLOG" && chown postgres:postgres "$PGLOG"
fi

rm -rf "$PGDATA"/* 2>/dev/null || true
$AS_PG "$PGBIN/initdb" -D "$PGDATA" -U capstone --auth=trust >/dev/null
$AS_PG "$PGBIN/pg_ctl" -D "$PGDATA" -o "-c listen_addresses=127.0.0.1 -c unix_socket_directories=/tmp" -l "$PGLOG" -w start
$AS_PG "$PGBIN/createdb" -h 127.0.0.1 -U capstone capstone_db

redis-server --daemonize yes --save "" --appendonly no >/dev/null

export DATABASE_URL="postgresql+psycopg2://capstone@127.0.0.1:5432/capstone_db"
export REDIS_URL="redis://127.0.0.1:6379/0"

alembic upgrade head
python scripts/seed_db.py
python scripts/build_index.py
if [ "${1:-}" = "--setup-only" ]; then exit 0; fi      # app.py serves the API itself (Gradio Spaces)
exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT:-7860}"
