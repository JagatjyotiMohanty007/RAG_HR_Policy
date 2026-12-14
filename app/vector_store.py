"""One local library per installation. Each write is atomic."""
import json
import sqlite3
from pathlib import Path
from contextlib import contextmanager

DB = Path(__file__).resolve().parents[1] / "data" / "library.sqlite3"


@contextmanager
def connection():
    DB.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(DB, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS passages(
                source TEXT, seq INTEGER, page INTEGER, content TEXT,
                encoder TEXT, embedding TEXT, PRIMARY KEY(source,seq))""")
            yield db
    finally:
        db.close()


def replace_document(name, chunks, encoder, vectors):
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("Expected one vector per passage.")
    with connection() as db:
        db.execute("DELETE FROM passages WHERE source=?", (name,))
        db.executemany("INSERT INTO passages VALUES (?,?,?,?,?,?)", (
            (name, i, page, text, encoder, json.dumps(v, allow_nan=False))
            for i, ((page, text), v) in enumerate(zip(chunks, vectors), 1)
        ))


def sources():
    with connection() as db:
        return db.execute("SELECT source, encoder, count(*) AS n FROM passages "
                          "GROUP BY source,encoder ORDER BY source").fetchall()


def get_chunks(names):
    if not names:
        return []
    with connection() as db:
        marks = ",".join("?" for _ in names)
        return [dict(row) for row in db.execute(
            f"SELECT * FROM passages WHERE source IN ({marks}) ORDER BY source,seq", names)]


def remove_source(name):
    with connection() as db:
        db.execute("DELETE FROM passages WHERE source=?", (name,))
