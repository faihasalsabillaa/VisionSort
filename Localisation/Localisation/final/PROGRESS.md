# VisionSort — P3 Progress Log

**My part (P3):** P1 finds the rubbish in a photo, and P2 says what each piece is made of. I take their results, work out **where** each piece is in the photo, decide **which bin** it goes in, and **show it on screen**.

## At a glance

| Week | Goal | Status |
|---|---|---|
| 1 | Get set up and build a first prototype | ✅ Done |
| 2 | Make each part work on its own | ✅ Done (and a first test of all three parts together) |
| 3 | First end-to-end demo | ✅ Done |
| 4 | Measure how well it works and find the problems | ✅ Done |
| 5 | Fix the biggest problems, live camera, website | 🟡 In progress: results improved and live demo working; website next |

---

## Week 1 — Getting started

**Goal:** agree what we're building, prepare the data, and get the code running.

**What I did**
- Wrote down the **data format**: one JSON file per photo. P1 adds the boxes, P2 adds what each object is, and both use the same id for each object, so I can match them up.
- Worked out how to turn a box into a **position**: take its centre, turn it into a 0–1 value (so it works for any photo size), and place it in a **3×3 grid** (e.g. "top-left").
- Made the **virtual bins**, with one safety rule: if P2 is less than 50% sure, the object goes to **General Waste**, so uncertain items don't spoil the recycling.
- Drew the **output screen**: the photo with boxes on the left, the bins on the right.
- Made some **sample data** to test with, because P1 and P2 weren't ready yet.

**Testing: I tried to break it**
- A box sticking out of the photo, an object P2 forgot, an empty photo, a low-confidence object: all handled correctly.
- ⚠️ `"Plastic"` with a capital P went to the wrong bin. **Fixed:** names are now made lowercase first.
- ⚠️ A misspelled field name crashed with a confusing message. **Fixed:** the error now says exactly which field is missing.
- A stray comma in a JSON file breaks it completely. **Lesson:** P1 and P2 should always save JSON with code, never by hand.

**Evidence:** the sample output screen, and the tests passing.

---

## Week 2 — Each part working on its own

**Goal:** make each part work by itself.

**What I did**
- **Centre calculation:** x = (x1 + x2) / 2, y = (y1 + y2) / 2. Done and tested.
- **Visualisation:** the screen shows each object, its centre dot, its zone and its bin.
- **Bin test with made-up objects:** 7 objects using P2's exact class names and a real TACO photo size. **7/7 passed.**

**What I learned about the dataset (TACO)**
- TACO has 60 categories, but P2 groups them into **6 materials**: Plastic, Paper, Metal, Glass, Styrofoam, Contaminated waste. I changed my bins to match.
- The team decided **Styrofoam gets its own bin**, so there are now 5 bins.
- TACO photos are big phone photos, often portrait and saved sideways. The screen now keeps their shape and turns them upright.

**Bonus: a first test of all three parts together.** I ran P1's detector, then P2's classifier, then my code on real test photos. It worked without changing anyone's code. Example: a plastic cup and a straw, both classified as plastic, both sent to Plastic & Metal.

**Evidence:** the 7/7 test output, the test screen, and the first real merged screens.

---

## Week 3 — First end-to-end demo

**Goal:** detection, classification and sorting working together.

**What I did**
- My code now reads **P1's new team format** (schema v1.0), so it accepts boxes and labels straight from the other parts.
- The centre is shown as a dot **and** as numbers, e.g. `centre (1323, 980)`.
- Each object goes into its bin, and my code fills in the **"bin"** field of the team format.
- Built a Colab notebook that runs **everyone's own Week 3 code** together, and can also run our own photos.

**Example result (photo 1134):** a plastic bag → Plastic & Metal, and a wrapper → Paper & Card.

**Problems found when connecting the three parts**
| Problem | What I did |
|---|---|
| P1's format was different from mine | Wrote a small "translator" (`frame_from_p1`) |
| P1's cut-outs use BGR colour order, P2 needs RGB | Convert the colours in between |
| P2 renamed Styrofoam to "trash", which sends it to General Waste | Used P2's original names instead, and told P2 |
| P1's demo used made-up bins | Told P1 the real bins come from my part |

**The cardboard mystery (photo 821):** a big cardboard envelope was never detected. I built a "detective" tool that shows everything YOLO sees. YOLO was **90% sure** it was rubbish, but P1's size filter throws away anything bigger than 40% of the photo, and the cardboard covered 56%. With the limit raised to 70%, it's found and correctly sent to **Paper & Card** (confirmed in Week 4).

**Lesson:** each part looked fine on its own; this problem only showed up when all three ran together.

**Screen improvements:** labels on white boxes (readable on busy photos), labels never cut off at the edges, and a "No objects detected" message.

**Evidence:** screens for photos 1134, 411 and 821; the detective tool's output; one team JSON file with every field filled in.

---

## Week 4 — Measuring and finding the problems

**Goal:** get real numbers, find examples of errors, and show what works and what doesn't.

### Part A: testing my own code (121 checks, all passing)
I wrote `test_week4.py`, which checks three things:
- **Bin rules:** every P2 class, plus tricky inputs (capitals, extra spaces, exactly 50% confidence, unknown names). 15/15.
- **The screen:** it opens the saved picture and checks each centre dot is in the right place and each label is inside the photo. 92/92.
- **Hard cases:** objects on grid lines, at the edges, overlapping, tiny, or covering the whole photo. 14/14.

⚠️ **Bug found:** for a small object at the top edge, the label covered the object and its centre dot. **Fixed:** the label now goes below the object instead. The fix also shows up on real photos (photo 821).

**Still not perfect (measured):** in a crowded scene, 3 pairs of labels overlap, and a full bin shows "+3 more" instead of every name.

### Part B: how well does the whole system sort?
I ran everything on all **225 test photos (669 pieces of rubbish)** and compared each object's bin with the correct bin from TACO's hand-made labels.

**The headline:** VisionSort **found 264** pieces (39%), and **197 went to the right bin**. That's **74.6% of what it found**, but only **29.4% of all the rubbish**. It also made 47 false detections (things that aren't rubbish).

**What the numbers tell us**
- **Finding rubbish is the biggest problem.** 61% is never found, including almost all General Waste (mostly tiny cigarettes).
- **When something is found, 3 out of 4 go to the right bin.** The main mix-up is **Paper ↔ Plastic & Metal** (32 of the 67 mistakes). Paper is the weakest bin: only 54% of found paper reaches it.
- **Most mistakes put something in the wrong recycling bin**, which contaminates it (50 of 67). False detections mostly end up in Plastic & Metal too.
- **Some mistakes don't matter:** 16 times P2 named the wrong material, but it still went to the right bin (Plastic and Metal share a bin).
- **The size limit:** 70% instead of P1's 40% finds 7 more objects with **no** extra false detections. A free win.
- **Lower confidence (25%):** about 30 more objects sorted correctly, but 107 more false detections. A trade-off for the team to decide.
- **My 50% confidence rule:** it prevented 6 bad mistakes, but also cost 9 correct answers (74.6% with the rule, 77.7% without). I'll tune it in Week 5.

### What P1 and P2 did this week
Both measured their own part. Neither changed their model, because their experiments weren't clearly better. I checked this with file fingerprints: P1's and P2's files are identical to Week 3.

### Organising the project
- **`testing` and `final` folders:** I try changes in `testing`. `copy_to_final.py` runs every test and only copies the code to `final` if they all pass.
- **Running on my own computer (VS Code):** the pipeline now runs locally too, reading P1's and P2's files through Google Drive for desktop.
- **Saved copies of teammates' work:** `get_teammates.py` saves P1's and P2's files for each week (`teammates/week3`, `week4`, ...) and says whether anything changed. So my results don't change when they update their files, and old and new versions can be compared.
- **`VisionSort_week4_final.ipynb`:** the Colab version of this week's pipeline, with a plain explanation before every step.

**Evidence:** the 121/121 test output; the screens before and after the label fix; the crowded-scene screen; the Part B tables (settings and confusion table); screens of the most confident mistakes; `summary.json` and `objects.csv`.

---

## Week 5 — Making it better (in progress)

**Goal:** fix the biggest problems from Week 4, get a live camera demo working, then build the website.

### What P1 and P2 delivered
- **P1 (detector v1.1):** the size limit went from 40% to 70% of the photo (as Part B suggested), and the detector now looks at photos at 960 px instead of 640. P1 measured more rubbish found (recall 0.39 → 0.44), but more false detections (precision 0.86 → 0.79).
- **P2:** a new `inference.py` with a "reject rule" (classifier less than 80% sure → "unknown"), a P1 + P2 pipeline with a camera mode (`p2_integration.py`), and their own evaluation on P1's real crops.

### Week 4 vs Week 5 (same 225 test photos, same scoring)
| | Week 4 | Week 5 (new detector, old rule) |
|---|---|---|
| Rubbish found | 264 | **291** |
| In the right bin | 197 | **212** |
| Right bin, of all rubbish | 29.4% | **31.7%** |
| False detections | 47 | **91** |

The new detector finds more rubbish, but nearly doubles the false detections, and with the old rule those land in recycling. So it needed a better filter.

### Finding better rules (all tested on saved results, no models needed)
- **Threshold sweep:** the old "P2 below 50% → General Waste" rule was never the best choice for any trade-off.
- **Idea A, decide by bin:** add up P2's scores for materials that share a bin (Plastic + Metal). It helped with the Week 4 detector, but hardly at all with Week 5's.
- **Idea B, use P1's confidence:** false detections get much lower YOLO confidence than real rubbish (60% of false detections are below 0.7, against 17% of real rubbish). So **"P1 below 0.7 → General Waste"** catches most false detections without losing much real rubbish.
- **P2's 0.8 reject rule** throws away 110 real recyclables. Rule B puts **35 more items in the right bin** for only 10 more contaminations.

### Fewer missed AND fewer false detections
- **Tiled detection** (P1's built-in option to look at 640-px tiles): found 88 more objects but added about **1,700 false detections**, because the detector never learned what zoomed-in photos look like. **Rejected.**
- **Merging duplicate boxes** (two boxes on one object): removes about 10% of false detections, losing very few real objects. **Kept.**
- **Catch wide, then filter:** detect at a low threshold (0.25) to miss less, and let rule B send everything uncertain to General Waste. Contamination stays the same while more rubbish is found.

**Best setup:** detect at 0.25 + merge duplicates + rule B.
| | Week 4 original | **Week 5 best** |
|---|---|---|
| Missed rubbish | 405 | **336** (−17%) |
| In the right bin | 197 | **206** |
| Contaminations | 95 | **69** (−27%) |
| Net score | 0.152 | **0.205** (best ever) |

Most of the extra correct items are General Waste things like cigarettes, found at low confidence and sent safely to General Waste.

### Built into the real code
- `bins.py`: rule B (`MIN_DETECTION = 0.7`), used by every part of the system.
- `pipeline.py`: one shared pipeline for the notebooks, the live demo and the website. It merges duplicate boxes, and marks which boxes to draw (only P1 ≥ 0.7, so the screen isn't full of boxes on reflections).
- Tests for all of it: 5 test scripts, all passing through `copy_to_final.py`.

### Live webcam demo (`live_demo.py`)
- Runs P1 → P2 → P3 on the webcam and shows the same output screen as the notebooks.
- **A steadiness filter:** a box only appears after it has been seen in 3 frames in a row, because reflections flicker and real rubbish stays put.
- **Made faster:** the AI runs in the background so the video stays smooth; it detects at 640 px (webcam size) and only classifies boxes that will be shown.

### Tools
- `get_teammates.py` now reads P2's new `handoff` folder and shows where and when each file came from. That helped us spot that Google Drive hadn't synced P1's update yet, so P1's v1.1 detector was copied in by hand.

### Things the team still needs to decide
- **Styrofoam:** P2's new code sends it to "trash" (Residual), but the team agreed it has its own bin. My pipeline uses P2's material names, so it isn't affected.
- **One pipeline:** P2's `p2_integration.py` and my `pipeline.py` do overlapping jobs. Suggestion: keep `pipeline.py` and borrow P2's batch classification.
- **How to score:** P2's net score treats a lost recyclable as costing nothing; Part B counts it.

### Next
- Measure the live demo properly: empty table = 0 boxes, then test real items.
- Build the website on top of `pipeline.py` (its `to_web()` already gives the JSON a website needs).

**Evidence:** Week 5 Part B tables (Cells 11, 12, 15–18), the tiled vs normal comparison, live demo screenshots (`s` key).
