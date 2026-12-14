"""Connect to Postgres, enable pgvector, and print its version.

Run with: uv run --env-file .env python scripts/db_check.py
"""

import os
import sys

import psycopg
from psycopg.conninfo import make_conninfo


def conninfo() -> str:
    try:
        return make_conninfo(
            host=os.environ.get("POSTGRES_HOST", "localhost"),
            port=os.environ.get("POSTGRES_PORT", "5432"),
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            dbname=os.environ["POSTGRES_DB"],
        )
    except KeyError as missing:
        sys.exit(f"Missing environment variable {missing}. Did you create .env from .env.example?")


def main() -> None:
    try:
        with psycopg.connect(conninfo(), connect_timeout=5) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError as err:
        sys.exit(f"Could not connect to Postgres: {err}\nIs the database running? Try: make db-up")
    print(f"pgvector {row[0]}")


if __name__ == "__main__":
    main()
