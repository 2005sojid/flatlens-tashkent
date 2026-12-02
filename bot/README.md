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
| 🔥 button | Grad-CAM of every photo of the listing: the places that decided its class, albums of 10 |

## On another laptop

Nothing is trained there, the bot only loads `models/demo`. A GPU is not needed.

1. Python 3.12, then the setup from the main README (`pip install -r requirements.txt`, about 1 GB with torch).
2. Copy the folder `models/demo` (about 75 MB, the photo model, the price models, the catalog of apartments and
   the saved examples) into the same place: `models/demo`.
3. `.env` with `USER_BOT_TOKEN`.
4. `python -m bot.main`, wait for "Bot ... is ready" (first start about a minute).

One token = one running bot. If the same token runs on two computers, Telegram answers "Conflict" to one of them:
stop the bot on the other computer (`windows\stop.bat`) or make a separate bot with @BotFather.
`/examples` works even when OLX is not reachable.
