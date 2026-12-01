# labeling

The team labels photos by the condition of the renovation in a Telegram bot. The bot is in Russian, the language of the team.

## Classes

| | class | what it looks like |
|---|---|---|
| 0 | Not an apartment | facade, yard, lobby, plan, ad, 3D render |
| 1 | Unfinished | concrete, brick, plaster, screed |
| 2 | Old | wear or Soviet finish, a buyer would want to redo it |
| 3 | Fresh renovation | fresh finish of any style |
| ❓ | Can't tell | not used for training |

Only what stays after the sale counts: walls, ceiling, floor, doors, windows, plumbing, built-in furniture.
The annotator sees only the photo, not the listing. The full rules are in `classes.py`.

## Agreement

**Pilot round.** 3 people labeled the same 100 photos, with 5 classes: two kinds of fresh renovation were often confused
(Fleiss' kappa 0.62), so we merged them. With 4 classes it is **0.73**.

**Main round.** 5 people labeled 3000 photos. 600 test photos have two labels from different people, 599 of them without ❓:

| agreement | Cohen's kappa |
|---|---|
| **84%** | **0.77** |

Disagreements on these 599 photos (94):

| classes | photos |
|---|---|
| old / fresh | 66 |
| not an apartment / fresh | 15 |
| not an apartment / unfinished | 4 |
| unfinished / old | 3 |
| unfinished / fresh | 3 |
| not an apartment / old | 3 |

## Photos of the main round

| part | photos | labels each | how they were chosen |
|---|---|---|---|
| test | 600 | 2 | 450 random + 150 from listings that say "unfinished" or "needs renovation" (rare classes) |
| validation | 300 | 1 | random |
| train | 2100 | 1 | random inside groups (stated renovation × market), rare groups more often |

At most 2 photos per apartment, no near-identical photos, the same split by group of copies as everywhere.

## Run

```bash
python -m labeling.make_pilot                # photos of the pilot round
python -m labeling.make_main                 # photos of the main round
python -m labeling.bot                       # the bot, LABEL_BOT_TOKEN in .env
python -m labeling.export                    # labels -> data/processed/photo_labels.csv
python -m labeling.agreement --batch main    # agreement, needs the bot database
```

`photo_labels.csv`: photo, label (-1 = can't tell), annotator (a code, no names), batch, time.
