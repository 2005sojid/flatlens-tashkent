"""Paths of the project. They can be changed in .env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
PHOTOS_DIR = Path(os.getenv("PHOTOS_DIR", DATA_DIR / "photos"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs"))
BACKUP_DIR = Path(os.getenv("LABELS_BACKUP_DIR", DATA_DIR / "backup"))
PACK_DIR = Path(os.getenv("PACK_DIR", DATA_DIR / "pack"))                      # photos packed for training (cv.photos)
CLIP_FILE = Path(os.getenv("CLIP_FILE", DATA_DIR / "processed" / "clip.npz"))   # reference row only (cv.clip_reference)

RAW_CSV = DATA_DIR / "raw" / "listings_raw.csv"
CLEAN_CSV = DATA_DIR / "processed" / "listings_clean.csv"
GROUPS_CSV = DATA_DIR / "processed" / "photo_groups.csv"           # copies of one flat
LABELS_DB = DATA_DIR / "labels.db"
LABELS_CSV = DATA_DIR / "processed" / "photo_labels.csv"
CONDITION_CSV = DATA_DIR / "processed" / "listing_condition.csv"   # condition of every apartment by photos
LOOK_FILE = DATA_DIR / "processed" / "listing_look.npz"             # look of every apartment, 384 numbers
ESTIMATES_CSV = DATA_DIR / "processed" / "price_estimates.csv"     # price model estimate of every apartment

PHOTO_MODEL = MODELS_DIR / "flatnet.pt"
PRICE_MODEL = MODELS_DIR / "price.pkl"
DEMO_DIR = MODELS_DIR / "demo"                                   # everything the user bot loads
