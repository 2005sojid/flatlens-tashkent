"""Export labels from the bot database to CSV and copy the database to another disk.

    python -m labeling.export      # -> data/processed/photo_labels.csv

The bot does it every 30 minutes. Annotators are codes (A1, A2, ...), names stay in the local database.
"""
import logging
import sqlite3
from datetime import datetime

import pandas as pd

import labeling.db as db
from config import BACKUP_DIR, LABELS_CSV, LABELS_DB
from labeling.classes import PILOT_TO_CURRENT

KEEP_BACKUPS = 200


def load_labels(con=None):
    con = con or db.connect()
    d = pd.read_sql("""SELECT l.photo, l.label, u.code AS annotator, p.batch,
                                 datetime(l.ts, 'unixepoch', 'localtime') AS ts
                          FROM labels l JOIN users u USING (user_id) JOIN photos p USING (photo)
                          ORDER BY l.ts, l.photo, u.code""", con)
    pilot = d.batch == "pilot"
    d.loc[pilot, "label"] = d.loc[pilot, "label"].replace(PILOT_TO_CURRENT)
    return d


def export(path=LABELS_CSV):
    d = load_labels()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    tmp.replace(path)
    return d


def backup_db():
    """sqlite backup works while the bot is writing."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    out = BACKUP_DIR / f"labels_{datetime.now():%Y%m%d_%H%M%S}.db"
    src, dst = sqlite3.connect(LABELS_DB), sqlite3.connect(out)
    with dst:
        src.backup(dst)
    src.close()
    dst.close()
    for old in sorted(BACKUP_DIR.glob("labels_*.db"))[:-KEEP_BACKUPS]:
        old.unlink()
    return out


def backup():
    try:
        return f"{len(export())} labels, copy of the database: {backup_db()}"
    except Exception as e:
        logging.exception("Backup failed")
        return f"backup failed: {e}"


if __name__ == "__main__":
    print(backup())
