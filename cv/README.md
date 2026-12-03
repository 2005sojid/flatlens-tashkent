# cv: photo model

```bash
python -m cv.photos        # pack the photos into one file
python -m cv.train         # -> models/flatnet.pt
python -m cv.apartments    # condition and look of every apartment
python -m cv.baselines     # comparison table
python -m cv.figures       # confusion matrix and Grad-CAM pictures
```

**FlatNet** (`model.py`): our CNN, 8 residual blocks, 7.8 M parameters, random initial weights.

| input | output |
|---|---|
| one photo, 224 × 224 | probabilities of 4 classes: not an apartment / unfinished / old / fresh renovation |
| | 384 numbers before the last layer: the look of the photo |

The network sees only photos: no prices, no words of sellers.

## Training: 3 steps

| step | photos | task |
|---|---|---|
| 1. look | 200 026, no labels | find two pieces of the same photo |
| 2. learn | 2173, labeled by us | the 4 classes |
| 3. practise | 149 434 labeled by the network itself (at least 80% sure) + our 2173 | the 4 classes |

19 629 photos of the apartments with validation and test labels (and of their copies) are never trained on.

**Step 1 in plain words.** 2173 labels are few for 7.8 M parameters, so first the network learns to see on all photos.

1. Two random pieces are cut from every photo (from 30% of the photo to the whole photo), slightly turned,
   sometimes mirrored, brighter or darker, warmer or colder.
2. A batch of 224 photos gives 448 pieces, the network turns every piece into 128 numbers.
3. Every piece has to find its pair among the other 447: the pair has the closest numbers.
   The right answer is known without people, so all 200 026 photos are used.
4. To find the pair the network has to notice what is on the piece: wallpaper, laminate, concrete, tiles, light.
   These are the same things that tell the renovation. Step 2 starts from these weights.

This kind of training is called contrastive learning (the idea of SimCLR, Chen et al., 2020); the code is ours.

**How we know step 1 helps.** 3-fold cross-validation on the 2173 train photos, macro-F1:

| step 1 | steps 1-2 | steps 1-3 |
|---|---|---|
| none | 0.790 | 0.809 |
| guess how the photo is rotated | 0.817 | 0.830 |
| find photos of the same apartment | 0.807 | 0.819 |
| **find two pieces of the same photo** | **0.835** | **0.845** |

The other step 1 variants were tried only in this comparison, `train.py` keeps the best one.
On the test: our labels only 0.87 → with step 1 0.90 → with step 3 0.91.

Step 3 with 95% sureness instead of 80% gave 0.840 against 0.845: sure photos are fewer and the easiest ones.

## Test: 506 photos with one clear answer

| approach | macro-F1 | photos right |
|---|---|---|
| most frequent class | 0.16 | 46.6% |
| HOG + linear SVM | 0.56 | 57.9% |
| colour histogram + softmax regression | 0.71 | 74.3% |
| FlatNet, our labels only | 0.87 | 87.4% |
| FlatNet, steps 1-2 | 0.90 | 90.3% |
| **FlatNet, steps 1-3 (final)** | **0.91** | **90.5%** |
| CLIP + softmax regression (pretrained, reference only) | 0.94 | 94.1% |

macro-F1 = F1 of every class, averaged: a rare class counts as much as a frequent one.
F1 by class: 0.96 / 0.93 / 0.84 / 0.90. On all 600 test photos FlatNet agrees with people on 84%, as two people do with each other.

**Mistakes on the test** (rows: people, columns: FlatNet). Most of them are old ↔ fresh, the same border people argue about.

| people \ FlatNet | not an apartment | unfinished | old | fresh |
|---|---|---|---|---|
| not an apartment | **107** | 0 | 0 | 4 |
| unfinished | 2 | **48** | 2 | 1 |
| old | 0 | 0 | **94** | 12 |
| fresh | 3 | 3 | 21 | **209** |

## Grad-CAM: where the network looks

For one photo and one class: how much every place of the last 7 × 7 map pushed the answer to this class.
Each of the 384 channels gets a weight, the mean gradient of the class score; the picture is the weighted sum of the
channels, only the positive part, stretched to the photo.
Red = decided most, green = a little, no colour = not used. The bot draws it for every photo of a listing (button "What did the network look at?") and for a single photo sent to it.

![Grad-CAM](results/gradcam.jpg)

It shows a region, not exact objects: the map is only 7 × 7. It helps to see that the network looks at walls, window
and floor, not at the OLX watermark.

## Apartment

Photos that are not an apartment (p0 ≥ 50%) are dropped. One wrong photo does not change the apartment: the others outvote it.

| output | how | used for |
|---|---|---|
| condition: unfinished / old / fresh | mean of the class probabilities | price model, choice of similar apartments, check of the seller's words |
| look: 384 numbers | mean of the numbers before the last layer | order of similar apartments inside the same condition |
