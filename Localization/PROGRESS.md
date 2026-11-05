# P3 – Localisation & Simulation: Progress Log

Part of **VisionSort**: P1 detects waste objects (YOLO26), P2 classifies each object's material (ResNet-18), and P3 works out where each object is and which virtual bin it goes into.

---

## Week 1 — Setup and basic prototype

**Goal:** agree the scope, prepare the data, and get the project running.

### Tasks
| Task | Status |
|---|---|
| Design how bounding-box centres represent image positions | ✅ Done |
| Sketch the virtual bins and the intended output screen | ✅ Done |
| Decide the data format needed from P1 and P2 | ✅ Done |

### What was built
- **Data format** (`contracts.py`, described in `README.md`): one JSON file per image.
  - P1 supplies `detections`: an `id`, a box `bbox_xyxy = [x1, y1, x2, y2]` in pixels, YOLO's label and confidence.
  - P2 supplies `classifications`: the matching `detection_id`, a material `category` and a confidence.
  - P3 joins the two lists on the id.
- **Localisation** (`localisation.py`): box → centre point → position scaled to 0–1 (so it works for any image size) → zone in a 3×3 grid, e.g. `top-left`.
- **Virtual bins** (`bins.py`): each bin lists the categories it accepts. Objects with confidence below 0.5, or with an unknown category, go to General Waste, so uncertain items don't contaminate recycling.
- **Output screen** (`simulation.py`): the image with boxes, centre points and grid on the left; the bins on the right, with a line from each object to its bin.
- **Sample data** (`sample_data/frame_001.json`): 6 made-up objects, used until P1 and P2 had real output.
- **Demo and tests:** `run_demo.py` runs the whole chain; `test_localisation.py` checks the maths.

### Testing: trying to break the code
Unusual inputs were edited into the sample data to see how the code reacts:

| Input | Result |
|---|---|
| Box partly outside the image | ✅ Centre capped at the edge (1.00, 1.00), zone still correct |
| Confidence below 0.5 | ✅ Sent to General Waste |
| Object with no classification | ✅ Shown as `unknown`, sent to General Waste |
| Empty image (no objects) | ✅ Empty bins, no crash |
| Category with a capital letter (`"Plastic"`) | ⚠️ Went to the wrong bin → **fixed**: categories are now lowercased and trimmed |
| Wrong field name (`"box"` instead of `"bbox_xyxy"`) | ⚠️ Unclear crash → **fixed**: the error now names the missing field and the entry it is in |
| Broken JSON (stray comma) | Python cannot read the file. Lesson: P1 and P2 should save JSON with `json.dump`, never by hand |

New tests were added for both fixes. Result: `All tests passed`.

### Evidence (`evidence/week1/`)
- `frame_001.png`: output screen for the sample data
- Screenshot of `run_demo.py` output table
- Screenshot of `All tests passed`

---

## Week 2 — First working version of each component

**Goal:** make each component work independently.

### Tasks
| Task | Status |
|---|---|
| Implement bounding-box centre calculation: x_c = (x1+x2)/2, y_c = (y1+y2)/2 | ✅ Done (`bbox_centre` in `localisation.py`) |
| Create a basic visualisation of objects and virtual bins | ✅ Done (`simulation.py`) |
| Test bin assignment using manually supplied categories and coordinates | ✅ Done (`test_bin_assignment.py`, 7/7 passed) |
| **Checkpoint:** all three modules work separately | ✅ Done, and also tested working **together** with P1 and P2 |

### Checking the dataset (TACO)
- TACO has 60 categories, while the Week 1 bins used TrashNet's 6 names, so TACO labels would all have gone to General Waste.
- P2's notebook maps TACO's 60 categories to **6 materials**: Plastic, Paper, Metal, Glass, Styrofoam, Contaminated waste. The bins were updated to match.
- TACO's own annotation boxes are `[x, y, width, height]`, but P1's YOLO outputs `[x1, y1, x2, y2]`, which matches P3's format.
- TACO photos are large phone photos (e.g. 1537×2049), many in portrait, with an EXIF rotation tag.

### Bins (agreed with the team)
| P2 material | Bin |
|---|---|
| Paper | Paper & Card |
| Plastic, Metal | Plastic & Metal |
| Glass | Glass |
| Styrofoam | Styrofoam (own bin) |
| Contaminated waste | General Waste |

### Manual bin assignment test
`test_bin_assignment.py` uses 7 hand-written objects with P2's exact class names and a real TACO image size (1537×2049). Each case states the expected zone and bin, and the script prints PASS or FAIL:

```
 id  category                conf  zone           bin        result
  0  plastic                 0.90  top-left       recycle    PASS
  1  metal                   0.85  top-centre     recycle    PASS
  2  paper                   0.80  top-right      paper      PASS
  3  glass                   0.75  middle-centre  glass      PASS
  4  styrofoam               0.90  middle-right   styrofoam  PASS
  5  contaminated waste      0.95  bottom-left    general    PASS
  6  metal                   0.30  bottom-right   general    PASS

7/7 passed.
```

### Improvements to the output screen
- Photos keep their shape: portrait photos are no longer squashed into a landscape box.
- Photos are rotated upright using their EXIF tag, matching how P1's boxes are measured.
- If a bin has more items than fit, the last line shows `+N more`.
- Five bins fit beside the image.

### Merge with P1 and P2
`colab/VisionSort_merge.ipynb` runs the full pipeline in Google Colab:
1. P1's fine-tuned YOLO26 (`capstone_p1/.../best.pt`) detects objects in a TACO **test** photo.
2. Each box is cropped and classified by P2's ResNet-18 (`capstone_p2/models/resnet18_visionsort_best.pt`).
3. The results are saved in P3's JSON format, then P3 works out zones and bins and draws the output screen.

Example result, `taco_411`:

| Object | P2 material | Confidence | Zone | Bin |
|---|---|---|---|---|
| #0 straw | Plastic | 0.99 | middle-right | Plastic & Metal |
| #1 plastic cup | Plastic | 0.85 | top-centre | Plastic & Metal |

P3's code accepted P1's and P2's real output without any changes to their code.

### Known issues (for later weeks)
- Labels are hard to read on busy photos, and labels near the top edge can be cut off.
- The 3×3 zones are coarse: an object whose centre is near a grid line can land in the neighbouring zone.

### Evidence (`evidence/week2/`)
- Screenshots of `All tests passed` and `7/7 passed`
- `manual_test.png`: output screen for the manual test
- The 4 merged output screens from Colab (also saved in Drive under `capstone_p3/merged_output/`)
