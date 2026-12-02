# price: price model, similar apartments, fair price

```bash
python -m price.train          # -> models/price.pkl
python -m price.experiments    # -> price/results/
```

## Models

| model | input | output |
|---|---|---|
| place (`place.py`), ridge regression on words | words of the title and of the first 600 letters of the description, renovation and price words removed | one number: how expensive the spot is |
| price model (`model.py`, `gbm.py`), boosted trees | 10 numbers: district, place, area, rooms, floor, floors, year, market, house type, condition by photos | price per m² |
| similar apartments (`similar.py`) | the same district, market, rooms ±1 and condition by photos; the closest by area, rooms, floor, floors, year, place and look | 40 closest apartments |
| fair price (`similar.py`) | the 40 similar apartments and the price model | median of their prices, each corrected for the differences |

**Place.** The district is too rough, sellers name the spot in the title: "Юнусабад 14", "Ц-5", "ЖК Boulevard".
The regression learns from train listings how much every word changes the price per m², the place of a listing is the sum.
Examples: "жк boulevard" +31%, "tashkent city" +18%, "сергели" −12%. The map point of OLX does not help: 9 882 listings
have the same point, the centre of the city.

**Correction.** corrected price of a similar apartment = its price × estimate of ours ÷ estimate of it.

**Error** = |our price / asking price − 1|. Median error 10% = for half of the apartments our price is within 10% of the
asking price. Range in the bot: the middle 60% of the errors on validation apartments.

## Results: 4264 test apartments, trained on 70%

| approach | median error | within 10% |
|---|---|---|
| district median | 19.0% | 28% |
| linear regression | 18.1% | 30% |
| neural network | 13.9% | 38% |
| boosted trees: parameters | 13.6% | 39% |
| + place | 11.4% | 46% |
| + place + seller's words (comparison only) | 10.6% | 48% |
| + place + condition by photos (price model) | 10.3% | 49% |
| **fair price: 40 similar apartments** | **10.1%** | **50%** |

Is the difference more than luck (95% interval, the test apartments redrawn 2000 times):

| comparison | error smaller by | 95% interval | proven |
|---|---|---|---|
| whole system against no photos | 1.22 points | 0.75 … 1.72 | yes |
| condition by photos against no photos | 1.08 points | 0.62 … 1.50 | yes |
| condition by photos against the seller's words | 0.34 points | −0.03 … 0.74 | no, about equal |
| fair price against the price model alone | 0.14 points | −0.12 … 0.43 | no, about equal |

The bot's models use 80% of the apartments: price model 10.0%, fair price 10.0%.

**Condition in the estimate** (the same test apartments, only the condition is changed)

| against old | new building | secondary market |
|---|---|---|
| unfinished | −6% | −6% |
| fresh | +18% | +12% |

**Median price of the 10 closest apartments, 1500 test apartments**

| similar by | median error |
|---|---|
| parameters | 14.4% |
| + place | 12.0% |
| + condition by photos | 11.4% |
| **+ look by photos (bot)** | **10.7%** |
