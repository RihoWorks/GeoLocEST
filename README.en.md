# GeoLocEST

*Eesti keeles: [README.md](README.md)*

**Give it an aerial photo, and it tells you where in Estonia it was taken.** To within a few metres, often in a few
seconds.

![Query photo overlaid on the map at the found location](docs/liides.jpg)

The photo needs no coordinates or metadata. GeoLocEST compares it with the orthophoto of all of Estonia and
places it on the map where it fits. A slider lets you check for yourself whether the roads and buildings line
up. Everything runs on your own computer, and no model was trained for this.

[Try it](#try-it) · [How it works](#how-it-works) · [How well it works](#how-well-it-works) ·
[How it was built](#how-it-was-built) · [Limits](#limits) · [Further reading](#further-reading)

## Try it

You need an NVIDIA GPU, Python 3.12 and PyTorch with CUDA.

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python ehita.py --koht 58.38 26.72 --raadius 15     # Tartu and 15 km around it
python server.py                                    # http://127.0.0.1:7861
```

`ehita.py` ("build") downloads the orthophoto and builds a search index from it. Start with a small area:

| area                        | download                                     | disk                           |
|-----------------------------|----------------------------------------------|--------------------------------|
| 15 km around a chosen place | ~50 min outside office hours                 | ~1 GB of images                |
| all of Estonia (`--eesti`)  | ~47 h outside office hours, ~3 calendar days | ~55 GB of images + 11 GB index |

Computing the index for all of Estonia takes about 5 more hours on an RTX 3090, and searching needs ~11 GB of
GPU memory. An interrupted build resumes with the same command.

> **Why so slow?** The download is throttled on purpose. The orthophoto comes from a free public service of the
> Estonian Land and Spatial Development Board, whose
> [terms](https://geoportaal.maaamet.ee/est/teenused/wms-wfs-wcs-teenused/maa-ja-ruumiameti-kaarditeenuste-kasutustingimused-p24.html)
> allow bulk downloads only outside office hours and forbid disturbing other users. So for areas of more than
> 2000 tiles the script downloads only on weekdays 18:00–08:00 and at weekends (Estonian time); started during
> office hours, it waits. It also asks for at most 25 tiles per second. That limit is not in the terms: it is a
> polite rate we chose, and you can change it with `--tempo`.

You can also search from the command line, without the web page:

```
python search.py photo.jpg             # north direction unknown
python search.py photo.jpg --no-rot    # north is up
```

The web page is in Estonian and English; the command-line tools and the technical documents are in Estonian.

## How it works

Estonia is big: comparing a photo carefully with every place would take about 27 days per answer. So the search
has two stages. The first is fast and approximate, the second slow and exact.

### Preparation: Estonia as 17 million windows

The orthophoto is cut into overlapping squares 125 m to 2 km wide. The neural network **DINOv2** turns each
square into an **embedding**: a row of numbers describing what is in the square and where. Similar places get
similar embeddings. DINOv2 is a *foundation model* that has learned to see in general from a huge number of
images, so it works on aerial photos without extra training. This step is done once.

### Stage 1: where does it look roughly like this?

Your photo gets an embedding too, which is compared with all 17 million. This takes under 0.1 seconds and keeps
the 200 most similar places.

![200 candidates on the map of Estonia](docs/etapp1.jpg)

*The 200 candidates for a photo of Viljandi. The search suggests densely built-up towns: Tallinn, Pärnu, Tartu,
Kuressaare. The pink circle is the right place.*

### Stage 2: is it exactly the same place?

In each candidate, **DISK** looks for recognisable points such as roof corners and road crossings, and
**LightGlue** finds their partners in your photo. Then **RANSAC** checks whether the pairs agree on a single
shift, rotation and scale. In the wrong place a few points match by chance; in the right place, often hundreds.

![Matching points on the Viljandi example](docs/etapp2.jpg)

*Left, a photo from 2020; right, the current orthophoto. 241 points match in total; the figure shows some of
them.*

The number of points also decides the answer:

| matching points | answer                                         |
|-----------------|------------------------------------------------|
| 50 or more      | sure match                                     |
| 25–49           | weak match, with a warning                     |
| under 25        | not found; you see the 10 closest candidates   |

A found place often comes in a few seconds. If nothing fits, all 200 are checked, which takes about a minute.

A sure match is then tried again with eight shifted map cut-outs. If it falls apart, you get a warning. The
program does not hide doubtful matches: you make the final call by comparing the photo with the map.

## How well it works

The test bench was the weekly
[Pildimõistatus](https://geograafia.ut.ee/et/sisu/pildimoistatuse-arhiiv) ("picture puzzle") of the University
of Tartu geography department: 335 questions from 2016–2026, with public answers. They make a good test because
the photos were chosen by a person who wanted them to be hard. Many are years older than the orthophoto being
searched, and some are not aerial photos at all but relief maps.

* **201 of 335 photos found**, about 63% of the aerial photos.
* **Of 194 sure matches, one was wrong**, and the stability check now flags it as doubtful.
* **Photos from the last season** were all found; older ones get harder: forests are cut, houses built, a solar
  park appears in a field.

The 50-point threshold was chosen on these same photos, so new photos may give slightly more wrong sure matches.

GeoLocEST grew out of curiosity about whether such a search can be done automatically. It is not meant for
solving Pildimõistatus: the point of the puzzle is to search yourself. Whenever the author has sent an answer
found by GeoLocEST to the puzzle, it has always said that a machine found it.

## How it was built

**1. First version (early October 2026).** DINOv2, LightGlue and two window sizes. Test photos cut from the
current orthophoto were found almost always. Of real photos, about half. Lesson: testing with the same
orthophoto fools yourself.

**2. An embedding that knows where things are.** The original embedding said well that the photo has a lake and
a road, but poorly that the lake is on the left. The photo's four quarters went into the embedding separately,
and of the same 141 photos 77 were found instead of 70. Of the whole set, 158 were now found.

**3. Small photos.** A 150 m wide photo is a dot in a two-kilometre window. At first, separate embeddings were
made from the quarters of large windows, searched north-up: **187**.

**4. A detour: training.** We tried fine-tuning DINOv2 on photos of the same place from different years. The
result was 191: 20 photos gained, 16 lost. We left the model untrained.

**5. Real 125 m windows.** Instead of a quarter, each small area got its own sharp image and its own embedding.
A simple idea, 12 million windows and the best result: **201**.

**6. One stubborn false match.** The swan pond of Kadriorg was "found" at Nasva with 58 points. Shifting the map
cut-out slightly made the match disappear, while all 193 correct ones held. That became the stability check.

**7. Public version (December 2026).** The new web page exposed an old bug: for a rotated photo the right place
was found first, but the points were compared with the unrotated photo. The Kuressaare example gave 5 points
before the fix and 553 after.

What did not help: colour normalisation, greyscale, a balanced PCA sample and simply more candidates. The numbers
are in the [technical description](docs/TEHNIKA.md#8-katsed-ja-õppetunnid) (in Estonian).

## Limits

* **Photos under ~80 m wide** are mostly not found. For a ~45 m photo of a compass-rose-shaped square in
  Raasiku, verification at the right place would have given 32 points, but the right window was only 109th and
  50 small windows are checked.
* **Forest, fields, bog and water:** no corners to hold on to.
* **Big changes, snow and very old photos.** Sometimes even the right place has nothing in common any more.
* **Photos rotated by about 45°.** Straighten them on the page first.
* **Oblique photos** work only with a small tilt.
* **Only Estonia and only aerial photos.**

## Further reading

* [Technical description](docs/TEHNIKA.md) (in Estonian): data, vectors, verification, measurements and files
* [Related research](docs/KIRJANDUS.md) (in Estonian): what this builds on; the closest predecessor is AnyLoc
* [Terms of the models, data and services](THIRD_PARTY.md)

The code is under the [MIT licence](LICENSE). Orthophoto and addresses: Estonian Land and Spatial Development
Board, open data. To look up the address of a found place, its coordinates are sent to the Board's address
service (with OpenStreetMap Nominatim as fallback); the photo itself never leaves your computer.
