"""SQLite storage for the labeling bot.

Pilot: everyone labels every photo. Main round: a photo needs `need` labels (1 or 2), the annotators share the work.
A photo shown to someone is reserved for RESERVE_MIN minutes.
"""
import sqlite3
import time

from config import LABELS_DB

RESERVE_MIN = 20
SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (photo TEXT PRIMARY KEY, batch TEXT, file_id TEXT);
CREATE TABLE IF NOT EXISTS users  (user_id INTEGER PRIMARY KEY, name TEXT, code TEXT);
CREATE TABLE IF NOT EXISTS labels (photo TEXT, user_id INTEGER, label INTEGER, ts REAL,
                                   PRIMARY KEY (photo, user_id));
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS shown (photo TEXT, user_id INTEGER, ts REAL, PRIMARY KEY (photo, user_id));
CREATE INDEX IF NOT EXISTS photos_batch ON photos (batch);
"""
NEW_COLUMNS = {"need": "INTEGER", "split": "TEXT", "stratum": "TEXT"}   # added for the main round


def connect(path=LABELS_DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA busy_timeout = 30000")
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(photos)")}
    for col, typ in NEW_COLUMNS.items():
        if col not in have:
            con.execute(f"ALTER TABLE photos ADD COLUMN {col} {typ}")
    con.commit()
    return con


def add_photos(con, photos, batch):
    con.executemany("INSERT OR IGNORE INTO photos (photo, batch) VALUES (?, ?)",
                    [(p, batch) for p in photos])
    con.commit()


def add_round(con, rows, batch):
    """rows: (photo, need, split, stratum). Photos already in the db (pilot, examples) are skipped."""
    con.executemany("INSERT OR IGNORE INTO photos (photo, batch, need, split, stratum) VALUES (?, ?, ?, ?, ?)",
                    [(p, batch, n, s, st) for p, n, s, st in rows])
    con.commit()


def get_user(con, user_id):
    return con.execute("SELECT code FROM users WHERE user_id = ?", (user_id,)).fetchone()


def add_user(con, user_id, name):
    n = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    code = f"A{n + 1}"
    con.execute("INSERT INTO users VALUES (?, ?, ?)", (user_id, name, code))
    con.commit()
    return code


def next_photo(con, user_id, batch):
    """A random photo of the batch that this user has not labeled and that still needs labels."""
    since = time.time() - RESERVE_MIN * 60
    row = con.execute("""
        SELECT p.photo, p.file_id FROM photos p
        WHERE p.batch = ?
          AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.photo = p.photo AND l.user_id = ?)
          AND (p.need IS NULL OR
               (SELECT COUNT(*) FROM labels l WHERE l.photo = p.photo)
             + (SELECT COUNT(*) FROM shown s WHERE s.photo = p.photo AND s.user_id != ? AND s.ts > ?
                  AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.photo = s.photo AND l.user_id = s.user_id))
               < p.need)
        ORDER BY p.file_id IS NULL, RANDOM() LIMIT 1""", (batch, user_id, user_id, since)).fetchone()
    # photos already uploaded to Telegram first: they open in ~1 s
    return row or (None, None)


def mark_shown(con, photo, user_id):
    con.execute("INSERT OR REPLACE INTO shown VALUES (?, ?, ?)", (photo, user_id, time.time()))
    con.commit()


def progress(con, user_id, batch):
    """(labeled by this user, total for this user). In the main round total = own + what is still left."""
    done = con.execute("""SELECT COUNT(*) FROM labels JOIN photos USING (photo)
                          WHERE user_id = ? AND batch = ?""", (user_id, batch)).fetchone()[0]
    if con.execute("SELECT COUNT(*) FROM photos WHERE batch = ? AND need IS NOT NULL", (batch,)).fetchone()[0]:
        return done, done + round_left(con, batch, user_id)
    total = con.execute("SELECT COUNT(*) FROM photos WHERE batch = ?", (batch,)).fetchone()[0]
    return done, total


def round_left(con, batch, user_id=None):
    """Labels still missing in the round (for one user: only photos they haven't labeled)."""
    return con.execute("""
        SELECT COALESCE(SUM(MAX(p.need - (SELECT COUNT(*) FROM labels l WHERE l.photo = p.photo), 0)), 0)
        FROM photos p WHERE p.batch = ? AND p.need IS NOT NULL
          AND (? IS NULL OR NOT EXISTS (SELECT 1 FROM labels l WHERE l.photo = p.photo AND l.user_id = ?))""",
                       (batch, user_id, user_id)).fetchone()[0]


def round_total(con, batch):
    return con.execute("SELECT COALESCE(SUM(need), 0) FROM photos WHERE batch = ?", (batch,)).fetchone()[0]


def save_label(con, photo, user_id, label):
    con.execute("INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?)", (photo, user_id, label, time.time()))
    con.commit()


def undo_last(con, user_id, batch):
    """Delete the user's last label in the batch, return that photo."""
    row = con.execute("""SELECT photo FROM labels JOIN photos USING (photo)
                         WHERE user_id = ? AND batch = ? ORDER BY ts DESC LIMIT 1""",
                      (user_id, batch)).fetchone()
    if row:
        con.execute("DELETE FROM labels WHERE photo = ? AND user_id = ?", (row[0], user_id))
        con.commit()
    return row[0] if row else None


def reset_user(con, user_id, batch):
    """Delete all labels of the user in the batch."""
    con.execute("""DELETE FROM labels WHERE user_id = ?
                   AND photo IN (SELECT photo FROM photos WHERE batch = ?)""", (user_id, batch))
    con.commit()


def file_id(con, photo):
    row = con.execute("SELECT file_id FROM photos WHERE photo = ?", (photo,)).fetchone()
    return row[0] if row else None


def save_file_id(con, photo, fid):
    con.execute("UPDATE photos SET file_id = ? WHERE photo = ?", (fid, photo))
    con.commit()


def leaderboard(con, batch):
    return con.execute("""SELECT u.code, u.name, COUNT(l.photo) FROM users u
                          LEFT JOIN labels l ON l.user_id = u.user_id
                               AND l.photo IN (SELECT photo FROM photos WHERE batch = ?)
                          GROUP BY u.user_id ORDER BY 3 DESC""", (batch,)).fetchall()


def get_setting(con, key):
    row = con.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def set_setting(con, key, value):
    con.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, str(value)))
    con.commit()
