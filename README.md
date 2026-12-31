# F1 track recognition

Give it an image of a Formula 1 circuit, and it tells you which one it is.

The image can be a satellite photo or a 2D map, and it can show the whole circuit or only a few corners. It covers the 24 circuits of the 2026 calendar.

For each image, the program answers five simple questions:

1. Is it a satellite photo or a 2D map?
2. Is it the whole circuit or only a portion?
3. Which circuit is it?
4. If it is a portion, which part of the lap is it?
5. If it is not sure, what are the other candidates?

Here is a real answer, on a close view of one corner of Yas Marina:

```
Image      : satellite
Framing    : portion
Circuit    : Yas Marina (Abu Dhabi)
Portion    : from 60 to 78 % of the lap
```

The part of the lap is counted from the start line.

## The idea

A circuit has a shape that is easy to recognise when you see all of it, the right way up. It gets harder when the image is rotated, mirrored, taken in another season, or when only three corners are visible.

I did not want to write rules by hand to compare shapes. I wanted the model to learn by itself, from a lot of varied images.

A satellite photo and a 2D map have almost nothing in common, so I trained two models, one for each kind of image. They have the same structure, but each one learns alone.

```mermaid
flowchart LR
    A[Image] --> B[Satellite model]
    A --> C[2D model]
    B --> D{Which one says<br>this is my kind of image?}
    C --> D
    D --> E[Its answer: circuit,<br>whole or portion,<br>part of the lap]
```

Both models look at the image. The one that is the most sure that the image is its kind gives the answer. The user never has to say what type of image it is.

## The data

This was the biggest part of the work. A model only learns what you show it.

| Images | Training | Validation | Test |
|---|---|---|---|
| Sentinel-2 satellite photos (10 m per pixel) | 920 | 94 | 96 |
| Sharp aerial and satellite photos | 69 | 4 | 12 |
| Sharp close-ups of a few corners | 0 | 0 | 9 |
| Maps drawn by my code | 10,800 | 720 | 720 |
| Real 2D maps | 126 | 0 | 45 (final exam) |

**Satellite photos.** Sentinel-2 passes over each circuit all year long, so I have many dates, seasons and lights. But the photos are blurry. I added sharper ones from free sources (national mapping agencies, Satellogic, Wikimedia Commons, fMoW) to get closer to what we see on online maps.

**2D maps.** Real maps under a free licence are rare. So I took the GPS outline of each circuit and wrote a script that draws it in many styles: colours, line width, background, corner numbers, captions. The name of the circuit is never written on them, otherwise the model could just learn to read it. The real maps complete these drawings.

**Validation and test.** The most recent Sentinel-2 dates are kept for validation and test. The 45 maps of the final exam were never used in training.

### Never the same image twice

The images are not used as they are. At each step, the code creates a new view on the fly:

- rotated in any direction, mirrored or not, slightly tilted
- whole circuit, or a portion (down to about 5 % of the lap for photos and 12 % for maps)
- different light, contrast, colours, haze, blur and image quality
- small areas hidden, so that the model cannot rely on one single detail
- fake place names and pins on some satellite photos, like on an online map

I do not need to store thousands of rotated copies, and the model cannot simply learn the images by heart.

## The model

Each model is a ConvNeXt-Tiny, a network of about 29 million parameters.

I did not start from zero. The network was already trained on ImageNet, about 1.3 million everyday photos sorted into 1,000 categories. It does not know any circuit, but it already knows how to see edges, curves and textures. It is like teaching circuits to someone who can already see.

Then I replaced its last layer, so that it gives four answers instead of the 1,000 categories:

- the score of each of the 24 circuits
- whole circuit or portion
- "is this my kind of image?"
- which parts of the lap are visible. The lap is cut into 50 parts of 2 %

To learn the third answer, each model also sees about 10 % of images of the other kind.

## The training

| Setting | Value |
|---|---|
| Epochs | 100 |
| New views per epoch | 24,000 |
| Batch size | 128 |
| Image size | 256 x 256 |
| Optimiser | AdamW, learning rate 2e-4, decreasing to 0 (cosine) |
| Machine | Google Colab, NVIDIA L4 |
| Time | about 3 h 30 for satellite, 2 h 55 for 2D |

All the layers are trained, not only the last one. The version that is kept is not the last one but the best one on the validation images, epoch 93 for both models.

This is how the validation scores moved:

| Epoch | Satellite, circuit | Satellite, part of the lap | 2D, circuit | 2D, part of the lap |
|---|---|---|---|---|
| 5 | 99.9 % | 72 % | 90.0 % | 69 % |
| 20 | 99.9 % | 86 % | 97.4 % | 85 % |
| 50 | 99.9 % | 90 % | 97.8 % | 89 % |
| 100 | 100 % | 92 % | 98.1 % | 91 % |

The circuit is found very early. The part of the lap is harder and takes longer. Looking back, around 50 epochs would have given almost the same result in half the time.

## The results

On images that were never used in training:

| Test | Right circuit | Whole or portion | Part of the lap |
|---|---|---|---|
| Satellite, Sentinel-2 | 99.95 % | 99.95 % | 92 % |
| Satellite, sharp photos | 99.7 % | 99.9 % | 83 % |
| Satellite, close-ups | 98.7 % | 100 % | 85 % |
| 2D, drawn maps | 98.6 % | 99.95 % | 91 % |
| **Exam, 45 real maps** | **45 / 45** | 44 / 45 | not measured |

"Part of the lap" is the overlap between the parts given by the model and the real ones, for portions whose circuit was found. 100 % would be a perfect match.

I also collected 16 images myself, mostly from the web and online maps. The model found the right circuit on 15 of them. Three of these images were already in my test or exam sets or came from the same photo, so this is a check in real conditions and not a proper benchmark.

### How to read these numbers

They are very high, and I want to be careful with them:

- The test photos show the same places as the training photos, at other dates or from other sources. This is what the project needs, since the 24 circuits are known, but it is easier than discovering a new place.
- There are only 12 sharp photos and 9 close-ups in the test, and the close-ups cover 3 circuits (Shanghai, Silverstone, Singapore). The percentages come from many random views of these few photos.
- The 45 real maps are the most independent test for the 2D model.

## What it does not do well

This is a first version, and I know some of its limits:

- **Old layouts.** It learned the current circuits. On a small crop of the old Singapore layout, it answered Madrid, with doubt.
- **A track drawn on top of a photo.** It is between the two kinds of images. On one of them, the circuit was right, but the model saw a portion instead of the whole circuit.
- **Very tight 2D crops.** A few black corners on a white background can belong to several circuits.
- **Photos taken from the side.** It is made for views from directly above.
- **Any other circuit.** It always answers with one of the 24, even if the image shows something else.

## What I would improve next

1. Draw the tracks on top of the photo of the right circuit, to fix the mixed images.
2. Use tighter crops of the real 2D maps, and remove the few old layouts left in the training maps.
3. Find more sharp photos for the circuits that have only one (Shanghai, Silverstone, Jeddah, Singapore).
4. Move from 256 to 384 pixels, to place the portions better.
5. Train again for a shorter time, then compare both versions on the same images.

## Use it

```bash
pip install -r requirements.txt
python3 src/predict.py image.png
```

You can give several images at once. It reads PNG, JPEG and WebP files.

The trained weights and the images are not in the repository, because they are too heavy or cannot be shared again. The program expects the weights in `models/satellite.pt` and `models/2d.pt`.

To build everything again, in this order:

```bash
python3 src/fetch_satellite.py    # Sentinel-2 photos
python3 src/fetch_sharp.py        # sharp photos
python3 src/fetch_maps.py         # real 2D maps
python3 src/draw_maps.py          # drawn maps
python3 src/train.py satellite    # a GPU is needed
python3 src/train.py 2d
python3 src/evaluate.py           # final scores
```

`draw_maps.py` uses the fonts of macOS, so it runs on a Mac as it is. The last command also needs the exam maps in `data/real`. 43 of them are listed in `data/real/sources_wikimedia.csv`. The other two are protected by copyright, so I only use them locally.

## The files

```
data/
  circuits/          GPS outline of each circuit
  satellite/         satellite photos, sorted into train, val and test
  maps/              2D maps, sorted the same way
  real/              the 45 real maps of the final exam
models/              trained weights, scores and training logs
src/
  config.py          paths and list of the 24 circuits
  circuits.py        reads the GPS outlines
  fetch_*.py         download the photos and the maps
  draw_maps.py       draws the 2D maps
  views.py           creates the random views
  dataset.py         gives the views and their answers to the model
  model.py           the network
  train.py           the training
  evaluate.py        the final scores
  predict.py         recognises an image
```

## Sources and licences

- GPS outlines: [bacinger/f1-circuits](https://github.com/bacinger/f1-circuits), MIT licence
- Satellite photos: Copernicus Sentinel-2, and the sources listed in `data/satellite/sources.csv`
- Real maps: Wikimedia Commons, with authors and licences in `data/maps/sources.csv` and `data/real/sources_wikimedia.csv`
- Pretrained network: ConvNeXt-Tiny from torchvision

This repository shares no photo, no map image and no trained weights: only the code, the GPS outlines and the lists of sources.

Some training photos (fMoW) are for non-commercial use only, and a few services do not state clear terms (marked "terms to check" in the list). Check them before you download or reuse these images. This is a study project, not a commercial one.

It is not affiliated with Formula 1.
