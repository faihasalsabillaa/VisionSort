"""Tests for pipeline.py with stand-ins for P1's detector and P2's classifier (no models needed).
Run: python test_pipeline.py"""
import json
import tempfile
from pathlib import Path

from PIL import Image

from pipeline import (P2Classifier, VisionSort, bgr_to_pil, display_items, merge_duplicates, padded_crop,
                      pil_to_bgr, to_web)
from simulation import render_image


class FakeDetector:
    """Behaves like P1's Detector: returns the team format (schema v1.0) with BGR crops."""
    def __init__(self, boxes, confidences=None):
        self.boxes = boxes
        self.confidences = confidences or [0.9] * len(boxes)

    def detect(self, image_bgr, name=None):
        h, w = image_bgr.shape[:2]
        detections = [{"object_id": i, "bbox_xyxy": [x1, y1, x2, y2], "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                       "confidence": c, "crop": image_bgr[y1:y2, x1:x2].copy(),
                       "category": None, "category_confidence": None, "bin": None}
                      for i, ((x1, y1, x2, y2), c) in enumerate(zip(self.boxes, self.confidences))]
        return {"schema_version": "1.0", "image": name, "image_size": [w, h], "detections": detections}


def fake_classify(crop):
    """Behaves like P2's predict_waste. Red crops are "Plastic", blue ones "Paper", so a crop that
    arrives in the wrong colour order gets the wrong material and the test below fails."""
    assert isinstance(crop, Image.Image), "P2 needs a PIL image"
    r, g, b = crop.getpixel((0, 0))
    return {"category": "Plastic" if r > b else "Paper", "confidence": 0.8}


# A 300x200 photo: left half red, right half blue
photo = Image.new("RGB", (300, 200), (220, 30, 30))
photo.paste((30, 30, 220), (150, 0, 300, 200))

# Colour order: P1 gets BGR, and converting back gives the original colours
assert pil_to_bgr(photo)[0, 0].tolist() == [30, 30, 220]
assert bgr_to_pil(pil_to_bgr(photo)).getpixel((0, 0)) == (220, 30, 30)

# The whole pipeline: a red object top-left and a blue one bottom-right
vs = VisionSort(FakeDetector([(10, 10, 60, 60), (200, 120, 290, 190)]), fake_classify)
result = vs.run(photo, "test")
assert [(i.category, i.zone, i.bin_id) for i in result.items] == [
    ("plastic", "top-left", "recycle"), ("paper", "bottom-right", "paper")]
assert [d["bin"] for d in result.team["detections"]] == ["Plastic & Metal", "Paper & Card"]   # team format filled in
assert all("crop" not in d for d in result.team["detections"])                               # no image data in the JSON

# What the website receives: plain JSON with boxes, centres and bin colours
web = to_web(result)
json.dumps(web)
assert web["image_size"] == [300, 200]
assert web["objects"][0]["centre_px"] == [35.0, 35.0] and web["objects"][1]["bin_colour"] == "#4285f4"

# Saving writes the photo, the team JSON and the screen
with tempfile.TemporaryDirectory() as tmp:
    screen = vs.save(result, tmp)
    assert screen.exists() and (Path(tmp) / "test_photo.jpg").exists()
    assert json.loads((Path(tmp) / "test_team.json").read_text())["detections"][1]["bin"] == "Paper & Card"

# A photo where P1 finds nothing
empty = VisionSort(FakeDetector([]), fake_classify).run(photo, "empty")
assert empty.items == [] and to_web(empty)["objects"] == []

# Duplicate boxes: the less confident box on the same object goes, the rest are numbered 0, 1, ...
dets = [{"object_id": 0, "bbox_xyxy": [0, 0, 100, 100], "confidence": 0.6},
        {"object_id": 1, "bbox_xyxy": [5, 5, 100, 100], "confidence": 0.9},     # nearly the same box
        {"object_id": 2, "bbox_xyxy": [200, 0, 250, 50], "confidence": 0.8}]
kept = merge_duplicates(dets)
assert [(d["confidence"], d["object_id"]) for d in kept] == [(0.9, 0), (0.8, 1)]

# Rule B through the whole pipeline: P1 only 60% sure -> General Waste, and not drawn on screen
vs_b = VisionSort(FakeDetector([(10, 10, 60, 60), (200, 120, 290, 190)], [0.95, 0.6]), fake_classify)
result_b = vs_b.run(photo, "rule_b")
assert [i.bin_id for i in result_b.items] == ["recycle", "general"]
assert [i.detection_id for i in display_items(result_b)] == [0]
assert [o["display"] for o in to_web(result_b)["objects"]] == [True, False]

# The screen can be drawn in memory from a photo that was never saved (the live demo does this)
screen = render_image(result_b.frame, display_items(result_b), photo=photo)
assert screen.size == (1200, 600)

# Bigger crops (Week 5 experiment): 10% extra on each side, but never outside the photo
assert padded_crop(photo, (100, 50, 200, 150), 0.1).size == (120, 120)
assert padded_crop(photo, (0, 0, 100, 100), 0.1).size == (110, 110)          # clipped at the top-left corner
padded = VisionSort(FakeDetector([(10, 10, 60, 60), (200, 120, 290, 190)]), fake_classify, pad=0.1).run(photo, "pad")
assert [i.bin_id for i in padded.items] == ["recycle", "paper"]

# P2Classifier: all crops in one go, with exactly the same answers as P2's predict_waste
try:
    import torch
    import torchvision.transforms as T
except ImportError:
    torch = None
    print("NOTE: torch isn't installed, so the P2Classifier checks were skipped")
if torch is not None:
    import types
    torch.manual_seed(0)
    fake_p2 = types.SimpleNamespace(class_names=["Contaminated waste", "Glass", "Metal", "Paper", "Plastic", "Styrofoam"],
                                    device="cpu", calls=0,
                                    model=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 6)).eval(),
                                    inference_transform=T.Compose([T.Resize((8, 8)), T.ToTensor()]))

    def predict_waste(crop, reject=None):
        """Like P2's inference.py: one crop at a time (reject: an optional "unknown" rule)."""
        fake_p2.calls += 1
        with torch.no_grad():
            p = torch.softmax(fake_p2.model(fake_p2.inference_transform(crop.convert("RGB")).unsqueeze(0)), dim=1)[0]
        i = int(p.argmax())
        if reject and p[i] < reject:
            return {"category": "unknown", "confidence": float(p[i])}
        return {"category": fake_p2.class_names[i], "confidence": float(p[i])}

    import random
    random.seed(1)
    crops = [Image.new("RGB", (40, 30), tuple(random.randrange(256) for _ in range(3))) for _ in range(12)]
    expected = [predict_waste(c) for c in crops]
    fake_p2.predict_waste, fake_p2.calls = predict_waste, 0
    p2 = P2Classifier(fake_p2)
    for start in (0, 4, 8):                                  # three "photos" with 4 objects each
        got = p2.batch(crops[start:start + 4])
        assert [g["category"] for g in got] == [e["category"] for e in expected[start:start + 4]]
        assert all(abs(g["confidence"] - e["confidence"]) < 1e-5 for g, e in zip(got, expected[start:start + 4]))
    assert p2.fast and fake_p2.calls == 8                   # checked on the first 8 crops, then the fast way only

    fake_p2.predict_waste = lambda crop: predict_waste(crop, reject=0.8)        # P2 with a reject rule
    p2_reject = P2Classifier(fake_p2)
    assert [g["category"] for g in p2_reject.batch(crops[:4])] == ["unknown"] * 4    # same answers as P2...
    assert not p2_reject.fast                                                        # ...so it keeps using P2's
    assert all(g["category"] in fake_p2.class_names for g in P2Classifier(fake_p2, flip=True).batch(crops))
    assert P2Classifier(fake_p2).batch([]) == []

print("All pipeline tests passed")
