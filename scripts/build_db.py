"""Process every EDF file and (re)build the SQLite case base.

    python scripts/build_db.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neurorag import config, store  # noqa: E402

if __name__ == "__main__":
    n = store.build()
    print(f"Stored {n} recordings in {config.DB_PATH}")
