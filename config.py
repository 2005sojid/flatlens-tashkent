"""Paths of the project. They can be changed in .env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
PHOTOS_DIR = Path(os.getenv("PHOTOS_DIR", DATA_DIR / "photos"))
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs"))
BACKUP_DIR = Path(os.getenv("LABELS_BACKUP_DIR", DATA_DIR / "backup"))

RAW_CSV = DATA_DIR / "raw" / "listings_raw.csv"
CLEAN_CSV = DATA_DIR / "processed" / "listings_clean.csv"
GROUPS_CSV = DATA_DIR / "processed" / "photo_groups.csv"     # copies of one flat
LABELS_DB = DATA_DIR / "labels.db"
LABELS_CSV = DATA_DIR / "processed" / "photo_labels.csv"
