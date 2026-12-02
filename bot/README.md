# bot

```bash
python -m bot.build    # once, after training: collects models/demo
python -m bot.main     # USER_BOT_TOKEN in .env
```

| input | answer |
|---|---|
| link to an OLX apartment | full check |
| `/examples` | full check of saved test listings, works without OLX |
| `/manual` | full check of parameters and photos typed in by hand |
| one photo | class of the photo and Grad-CAM |

| part of the answer | how |
|---|---|
| class of every photo | photo model |
| condition | photos of the apartment only, mean of their class probabilities |
| seller's words | only compared with the condition, no model uses them |
| similar apartments | same district, market, rooms ±1 and condition; the closest by parameters and look first; median of 10, 5 shown |
| fair price | 40 similar apartments, each corrected by the price model, the median |
| range | middle 60% of the errors on validation apartments |
| verdict | above the range 🔴, inside 🟢, below 🔵 |
| the same, but renovated | fair price of the same apartment among fresh ones (for unfinished and old) |
| same apartment, developer's picture | the same photo in other listings (dHash) |
