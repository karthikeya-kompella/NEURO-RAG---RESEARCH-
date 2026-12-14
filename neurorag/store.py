"""SQLite case base. The file path is UNIQUE, so rebuilding never creates
duplicates (v1 accumulated 336 rows for 112 recordings by re-running the loop)."""
import json
import sqlite3
from pathlib import Path

from . import config
from .features import Recording, process
from .narrative import generate_narrative, stress_level

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path       TEXT UNIQUE NOT NULL,
    condition       TEXT NOT NULL,
    recording_day   TEXT NOT NULL,
    tar             REAL, faa REAL, ei REAL,
    stress_index    REAL,
    stress_level    TEXT,
    n_epochs        INTEGER, n_good_epochs INTEGER,
    mean_quality    REAL, low_quality INTEGER,
    vector          TEXT NOT NULL,
    narrative       TEXT NOT NULL
)
"""


def connect(path: Path = config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.execute(SCHEMA)
    return conn


def upsert(conn: sqlite3.Connection, rec: Recording, rel_path: str) -> None:
    bm = rec.biomarkers
    conn.execute(
        """INSERT INTO recordings (file_path, condition, recording_day, tar, faa, ei,
               stress_index, stress_level, n_epochs, n_good_epochs, mean_quality,
               low_quality, vector, narrative)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(file_path) DO UPDATE SET
               condition=excluded.condition, recording_day=excluded.recording_day,
               tar=excluded.tar, faa=excluded.faa, ei=excluded.ei,
               stress_index=excluded.stress_index, stress_level=excluded.stress_level,
               n_epochs=excluded.n_epochs, n_good_epochs=excluded.n_good_epochs,
               mean_quality=excluded.mean_quality, low_quality=excluded.low_quality,
               vector=excluded.vector, narrative=excluded.narrative""",
        (rel_path, rec.condition, rec.recording_day, bm["theta_alpha_ratio"],
         bm["frontal_alpha_asymmetry"], bm["engagement_index"], bm["stress_index"],
         stress_level(bm["stress_index"]), rec.n_epochs, rec.n_good_epochs,
         rec.mean_quality, int(rec.low_quality), json.dumps(rec.vector),
         generate_narrative(rec)),
    )


def build(dataset_root: Path = config.DATASET_ROOT, db_path: Path = config.DB_PATH,
          verbose: bool = True) -> int:
    conn = connect(db_path)
    count = 0
    for cond, folder in config.CONDITIONS.items():
        for edf in sorted((dataset_root / folder).glob("*.edf")):
            rel = str(edf.relative_to(dataset_root))
            try:
                upsert(conn, process(str(edf), cond), rel)
                count += 1
            except Exception as exc:  # keep going; report at the end
                print(f"skip {rel}: {exc}")
        conn.commit()
        if verbose:
            print(f"{cond}: done")
    conn.close()
    return count


def load_all(conn: sqlite3.Connection) -> list[dict]:
    cur = conn.execute(
        "SELECT id, file_path, condition, recording_day, tar, faa, ei, stress_index, "
        "stress_level, n_epochs, n_good_epochs, mean_quality, low_quality, vector, narrative "
        "FROM recordings ORDER BY id"
    )
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    for r in rows:
        r["vector"] = json.loads(r["vector"])
    return rows
