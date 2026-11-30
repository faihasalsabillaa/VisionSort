"""Week 2: test bin assignment with hand-picked categories and coordinates.
Run: python test_bin_assignment.py"""
import os
import sys

from contracts import Classification, Detection, Frame
from localisation import localise
from simulation import render

# Size of a real TACO photo (portrait), so the test uses realistic coordinates
WIDTH, HEIGHT = 1537, 2049

# Categories written exactly as P2's classifier outputs them.
# (category, confidence, box [x1, y1, x2, y2], expected zone, expected bin)
CASES = [
    ("Plastic",            0.90, [100, 100, 400, 600],     "top-left",      "recycle"),
    ("Metal",              0.85, [700, 150, 900, 450],     "top-centre",    "recycle"),
    ("Paper",              0.80, [1100, 100, 1500, 500],   "top-right",     "paper"),
    ("Glass",              0.75, [650, 800, 900, 1300],    "middle-centre", "glass"),
    ("Styrofoam",          0.90, [1100, 900, 1400, 1200],  "middle-right",  "styrofoam"),
    ("Contaminated waste", 0.95, [100, 1500, 300, 1600],   "bottom-left",   "general"),
    ("Metal",              0.30, [1100, 1600, 1400, 1900], "bottom-right",  "general"),  # too unsure
]

frame = Frame(
    frame_id="manual_test", width=WIDTH, height=HEIGHT, image_path=None,
    detections=[Detection(i, box, "manual", 1.0) for i, (_, _, box, _, _) in enumerate(CASES)],
    classifications=[Classification(i, cat, conf) for i, (cat, conf, _, _, _) in enumerate(CASES)],
)
items = localise(frame)

failures = 0
print(f"{'id':>3}  {'category':<22} {'conf':>5}  {'zone':<14} {'bin':<10} result")
for item, (_, _, _, expected_zone, expected_bin) in zip(items, CASES):
    ok = item.zone == expected_zone and item.bin_id == expected_bin
    failures += not ok
    result = "PASS" if ok else f"FAIL (expected {expected_zone}, {expected_bin})"
    print(f"{item.detection_id:>3}  {item.category:<22} {item.confidence:>5.2f}  {item.zone:<14} {item.bin_id:<10} {result}")

os.makedirs("output", exist_ok=True)
render(frame, items, "output/manual_test.png")
print(f"\n{len(CASES) - failures}/{len(CASES)} passed. Picture saved to output/manual_test.png")
if failures:
    sys.exit(1)
