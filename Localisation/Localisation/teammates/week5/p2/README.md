# P2 → P3 handoff: classifier + P1 integration

## 1. Setup (5 minutes, CPU is fine)

Put these in **one folder**:

| File | From |
|---|---|
| `inference.py`, `p2_integration.py`, `README.md` | P2 |
| `models/resnet18_visionsort_best.pt` | P2 (`capstone_p2/models/`) |
| `p1_detector.py` (v1.1), `best.pt` | P1 (`capstone_p1/handoff/`) |

Install: `pip install torch torchvision ultralytics opencv-python pillow numpy`

Check it works on your machine:

```
python p2_integration.py --selftest
```

Expected: the device, six class names, `blank frame -> 0 detection(s)`, `Self-test finished OK`.

## 2. Use it

```python
from p2_integration import VisionSortPipeline

pipe = VisionSortPipeline(det_conf=0.7)      # det_conf = your final detector threshold
result = pipe.process_frame(frame_bgr)       # camera frame (BGR array) or an image path
payload = pipe.to_json(result)               # JSON-ready, crops removed
```

Try it on a photo or the live camera:

```
python p2_integration.py photo.jpg --out result.json --annotate photo_out.jpg
python p2_integration.py --camera 0 --det-conf 0.7      # press q to quit
```

## 3. What you get per detection

P1's JSON, with the P2 fields filled in:

| Field | Meaning |
|---|---|
| `bbox_xyxy`, `center`, `center_norm`, `confidence` | P1 (detector) |
| `category` | `plastic`, `paper`, `metal`, `glass`, `trash` or `unknown` |
| `category_confidence` | classifier confidence, 0–1 |
| `material` | six-class best guess: Plastic, Paper, Metal, Glass, Styrofoam, Contaminated waste. Kept even when `category` is `unknown` |
| `uncertain` | `true` exactly when `category` is `unknown` |
| `top3` | three most likely materials with confidences |
| `bin` | left as `null` unless you pass `bin_map=` (P3 owns this) |
| `classification_error` | only present if the crop was unusable |

**Six classes → five bins:** Styrofoam and Contaminated waste both become `trash`.

**`unknown` → Residual bin.** It means classifier confidence is below the reject threshold (`CONFIDENCE_THRESHOLD` in `inference.py`, chosen in the Week 5 notebook, Part 6), or the crop was missing or under 8 px. For the "I'm not sure, can you help?" flow, show `material` and `category_confidence` (e.g. "I think this is Paper, 46%") and let the user confirm. If they don't, the item goes to Residual.

`DEFAULT_BIN_MAP` in `p2_integration.py` is an example mapping; replace it with yours.

## 4. Limits to put in the report (don't oversell)

- Classifier test accuracy is **73.0%** (macro-F1 0.626) on ground-truth crops. Results on crops from the live detector are in `capstone_p2/week5/`.
- Some wrong predictions have **99%+ confidence**, and so can false detections (e.g. lamp reflections). The reject rule only catches the uncertain ones.
- Weakest classes: Styrofoam and Glass (very few examples). Most common confusion: Plastic ↔ Paper/Metal.
- Crops from P1 include 5% padding; the classifier was trained on tight boxes.
- Live demo tips from P1: matte surface, no lamp glare on the camera, and an empty table should give 0 boxes.
