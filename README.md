# FlatLens

Real renovation condition and fair price of Tashkent apartments, from listing photos and details.

**Problem.** Apartment prices in Tashkent depend on many factors at once (district, area, floor, building type and the real
condition of the apartment), so it is hard to tell what an apartment is actually worth. Listings often overstate the
renovation, and many photos are renders or plans.

**Solution.** A CNN built and trained from scratch reads the renovation condition from the photos. A price model combines
it with the apartment details, a comparison module finds similar apartments in the same real condition and gives a fair
price from their prices. All models are trained on our own dataset, collected and labeled by the team.

**Result.** A Telegram bot: send an OLX link and get the real condition, a fair price and similar apartments.

```mermaid
flowchart LR
    P[photos] --> M1["1. FlatNet, CNN"]
    M1 --> C["condition<br/>unfinished / old / fresh"]
    M1 --> L["look<br/>384 numbers"]
    D["parameters<br/>+ place from the text"] --> M2["2. price model<br/>boosted trees"]
    C --> M2
    C --> S["3. similar apartments<br/>same condition, closest look"]
    L --> S
    D --> S
    M2 --> F["fair price"]
    S --> F
```

| model | input | output | test |
|---|---|---|---|
| 1. FlatNet (`cv/`), CNN from scratch | one photo | 4 classes and 384 numbers (look) | 90.5% of photos right, macro-F1 0.91 |
| 2. price model (`price/`), boosted trees | 10 numbers: district, place, area, rooms, floor, floors, year, market, house type, condition by photos | price per m² | median error 10.3% |
| 3. similar apartments (`price/`) | same district, market, rooms ±1 and condition; closest by parameters and look | 40 apartments → fair price | median error 10.1% |

Place = one number from the words of the title ("Юнусабад 14", "ЖК Boulevard"), see [`price/`](price/README.md).
The seller's words about the renovation are not used by any model, the bot only compares them with the photos.

| folder | what |
|---|---|
| [`data/`](data/README.md) | scraping, cleaning, photos, copies, train / val / test split |
| [`labeling/`](labeling/README.md) | labeling bot (in Russian), agreement between annotators |
| [`cv/`](cv/README.md) | photo model |
| [`price/`](price/README.md) | price model, similar apartments, fair price |
| [`bot/`](bot/README.md) | user bot |
| `windows/` | autostart of both bots |

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Linux / macOS: cp
```

Run every script from the root of the project. Listings, photos and models are not in git, only the labels are.

## Run the bot

Needs the folder `models/demo` (made by `bot.build`, about 75 MB) and `USER_BOT_TOKEN` in `.env`.

```bash
python -m bot.main
```

## Everything from the start

```bash
python -m data.scrape            # listings
python -m data.clean
python -m data.download_photos
python -m data.photo_dups        # copies
                                 # labels are already in data/processed/photo_labels.csv (labeling/)
python -m cv.photos              # pack the photos
python -m cv.train               # photo model, about an hour on a GPU
python -m cv.apartments          # condition and look of every apartment
python -m price.train            # price model
python -m price.experiments      # comparison tables
python -m bot.build              # -> models/demo
```
