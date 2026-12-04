# data

```bash
python -m data.scrape             # 1. listings  -> data/raw/listings_raw.csv
python -m data.clean              # 2. cleaning  -> data/processed/listings_clean.csv
python -m data.download_photos    # 3. photos    -> PHOTOS_DIR
python -m data.photo_dups         # 4. copies    -> data/processed/photo_groups.csv
```

Steps 1 and 3 can be stopped and started again.

## 1. Scraping

Apartments for sale in Tashkent from OLX.uz, through the public JSON endpoint the site itself uses. One request at a time
with a pause, no names or phone numbers. Collected in November 2026.

## 2. Cleaning: 48 045 listings → 29 131 apartments

| step | removed |
|---|---|
| missing price / area / rooms / floor | 1 |
| price outside $10k-3M | 199 |
| area outside 15-500 m² or rooms outside 1-10 | 231 |
| price per m² outside $300-10k | 36 |
| floor above the number of floors, or over 60 floors | 162 |
| copies of the same apartment | 18 285 |

Examples from the raw data:

| raw listing | problem | after cleaning |
|---|---|---|
| $1 476 for 105 m² | price per m² instead of the full price | removed |
| $62 500 for 5 848 m², 2 rooms | area typed wrong | removed |
| floor 11 of 1 | floor above the number of floors | removed |
| ceiling 280 | centimetres | 2.8 m |
| year "1980 - 1989" | a range | 1984 (middle) |
| price in sum (500 listings) | other currency | the $ price OLX gives |
| the same flat posted several times | copies | one row, median price |

Copies: the same district, rooms, area, floor, floors, stated renovation and market, prices within 10%. We keep the one with
most photos and take the median price.

## 3. Photos

219 655 photos, up to 15 per apartment.

## 4. Hidden copies

The same flat is often posted again with a typo in the parameters, but with the same photos. Every photo gets a 64-bit
difference hash (dHash); listings that share a photo (at most 4 different bits) form one group. A photo in 8 or more listings
is a render or a facade and is ignored. 57% of the listings have a copy.

## 5. Split

Train / validation / test = 70 / 15 / 15 **by group of copies** (`split.py`), so a copy of a test flat is never in train.

## Columns of listings_clean.csv

| column | meaning |
|---|---|
| id, url | listing |
| price_usd, price_m2 | asking price, $ and $ per m² |
| area_m2, living_m2, kitchen_m2, rooms, ceiling_m | size |
| floor, floors_total, year_built, house_type | building |
| district_id, district | district of Tashkent |
| market | `new` or `secondary` |
| layout, bathroom, furnished | apartment details |
| business | 1 = agency or developer |
| renovation_text | renovation as the seller states it |
| created, n_copies, n_photos, photo_urls | listing details |
