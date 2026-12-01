# FlatLens

Real renovation condition and fair price of Tashkent apartments, from listing photos and details.

**Problem.** Apartment prices in Tashkent depend on many factors at once (district, area, floor, building type and the real
condition of the apartment), so it is hard to tell what an apartment is actually worth. Listings often overstate the
renovation, and many photos are renders or plans.

**Solution.** A computer vision model, built and trained from scratch, reads the renovation condition from the photos.
A price model combines it with the apartment details, a comparison module finds similar apartments.
All models are trained on our own dataset, collected and labeled by the team.

**Result.** A Telegram bot: send a listing and get its real condition, an estimated price and similar apartments.

## Pipeline

```mermaid
flowchart LR
    A[OLX.uz] --> B[scraping] --> C[cleaning] --> D[photos] --> E[copies and split] --> F[labeling]
    F -.-> G[photo model] -.-> H[price and comparison] -.-> I[bot]
```

Solid lines are in this repository, dotted ones are in progress.

| folder | what |
|---|---|
| [`data/`](data/README.md) | scraping, cleaning, photos, copies, train / val / test split |
| [`labeling/`](labeling/README.md) | labeling bot, agreement between annotators |

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Linux / macOS: cp
```

Run every script from the root of the project: `python -m data.scrape`.
Listings and photos are not in git, only the labels are.
