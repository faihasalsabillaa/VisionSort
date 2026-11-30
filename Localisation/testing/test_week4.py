"""Week 4: evaluate P3 — bin assignments, centres and labels on screen, many objects and image edges.
Run: python test_week4.py   (test screens are saved to output/week4/)"""
import os
import sys

from PIL import Image, ImageDraw

from bins import BINS
from contracts import Classification, Detection, Frame
from localisation import localise
from simulation import FONT, LINES_PER_BIN, _fit, _label_xy, render

OUT = "output/week4"
results = {}          # section name -> list of (case, passed, detail); passed None = a measurement (NOTE)


def check(section, case, passed, detail=""):
    results.setdefault(section, []).append((case, passed, detail))


def make_frame(frame_id, width, height, objects):
    """objects: list of (box [x1, y1, x2, y2], category, confidence); category None = not classified."""
    return Frame(
        frame_id=frame_id, width=width, height=height, image_path=None,
        detections=[Detection(i, box, "waste", 0.9) for i, (box, _, _) in enumerate(objects)],
        classifications=[Classification(i, cat, conf) for i, (_, cat, conf) in enumerate(objects) if cat is not None],
    )


# ---------------------------------------------------------------- 1. Bin assignments
S1 = "1. Bin assignments (correct and incorrect inputs)"
BIN_CASES = [
    # (category, confidence, expected bin, what it tests)
    ("Plastic",            0.90, "recycle",   "P2 class"),
    ("Metal",              0.90, "recycle",   "P2 class"),
    ("Paper",              0.90, "paper",     "P2 class"),
    ("Glass",              0.90, "glass",     "P2 class"),
    ("Styrofoam",          0.90, "styrofoam", "P2 class"),
    ("Contaminated waste", 0.90, "general",   "P2 class"),
    ("PLASTIC",            0.90, "recycle",   "capital letters"),
    ("  glass ",           0.90, "glass",     "extra spaces"),
    ("Paper",              0.50, "paper",     "confidence exactly at the 0.5 limit"),
    ("Paper",              0.49, "general",   "confidence just below the limit"),
    ("Metal",              0.00, "general",   "zero confidence"),
    ("trash",              0.90, "general",   "P2's old name for Styrofoam"),
    ("battery",            0.90, "general",   "category no bin accepts"),
    ("",                   0.90, "general",   "empty category"),
    (None,                 None, "general",   "object P2 did not classify"),
]
frame = make_frame("bins", 900, 900, [([0, 0, 10, 10], cat, conf) for cat, conf, _, _ in BIN_CASES])
for item, (cat, conf, expected, what) in zip(localise(frame), BIN_CASES):
    case = f"{cat!r} @ {conf}  ({what})" if cat is not None else f"no classification  ({what})"
    check(S1, case, item.bin_id == expected, f"-> {item.bin_id}" + ("" if item.bin_id == expected else f", expected {expected}"))


# ---------------------------------------------------------------- 2. Centres and labels on screen
S2 = "2. Centres and labels displayed correctly"
os.makedirs(OUT, exist_ok=True)


def screen_checks(frame, out_name):
    """Render the frame, then read the picture back and check every object's dot and label."""
    path = f"{OUT}/{out_name}.png"
    items = localise(frame)
    render(frame, items, path)
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)
    scale, ox, oy, w, h = _fit(frame)
    dets = {d.id: d for d in frame.detections}
    label_boxes = []
    for item in items:
        colour = BINS[item.bin_id]["colour"]
        cx, cy = ox + item.centre_px[0] * scale, oy + item.centre_px[1] * scale

        # The dot: most pixels in a 5x5 square around the expected centre should be the bin's colour
        hits = sum(img.getpixel((round(cx) + dx, round(cy) + dy)) == colour
                   for dx in range(-2, 3) for dy in range(-2, 3))
        check(S2, f"{out_name} #{item.detection_id}: centre dot at the right place", hits >= 15, f"{hits}/25 pixels")

        # The label: inside the photo, and not covering its own object's dot
        bx1, by1, bx2, by2 = dets[item.detection_id].bbox_xyxy
        box = [ox + bx1 * scale, oy + by1 * scale, ox + bx2 * scale, oy + by2 * scale]
        text = f"#{item.detection_id} {item.category} {item.confidence:.2f}"
        x, y = _label_xy(draw, box, text, ox, oy, w, h)
        left, top, right, bottom = draw.textbbox((x, y), text, font=FONT)
        left, top, right, bottom = left - 3, top - 2, right + 3, bottom + 2       # the white box around it
        label_boxes.append((left, top, right, bottom))
        inside = left >= ox and right <= ox + w and top >= oy and bottom <= oy + h
        check(S2, f"{out_name} #{item.detection_id}: label inside the photo", inside)
        covers = left <= cx <= right and top <= cy <= bottom
        check(S2, f"{out_name} #{item.detection_id}: label does not cover the dot", not covers)
    return label_boxes


def overlapping_pairs(boxes):
    return sum(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
               for i, a in enumerate(boxes) for b in boxes[i + 1:])


# The same objects in four photo shapes: landscape, portrait, small, and a wide panorama
for name, W, H in [("landscape", 2049, 1537), ("portrait", 1537, 2049), ("small", 640, 480), ("panorama", 4000, 1000)]:
    screen_checks(make_frame(name, W, H, [
        ([W * 0.05, H * 0.05, W * 0.25, H * 0.30], "Plastic", 0.91),           # top-left area
        ([W * 0.45, H * 0.40, W * 0.55, H * 0.60], "Glass", 0.80),             # middle
        ([W * 0.80, H * 0.75, W * 1.00, H * 1.00], "Paper", 0.66),             # touching bottom-right corner
        ([W * 0.40, 0, W * 0.47, H * 0.03], "Metal", 0.95),                    # small object touching the top edge
        ([0, H * 0.45, W * 0.06, H * 0.55], "Styrofoam", 0.70),                # touching the left edge
    ]), f"display_{name}")


# ---------------------------------------------------------------- 3. Many objects, zone lines and image edges
S3 = "3. Multiple objects and objects near image boundaries"
W, H = 1500, 900          # grid lines at x = 500, 1000 and y = 300, 600
EDGE_CASES = [
    # (box, expected zone, what it tests)
    ([450, 100, 550, 200],   "top-centre",    "centre exactly on the left grid line (counts to the right)"),
    ([950, 350, 1050, 450],  "middle-right",  "centre exactly on the right grid line"),
    ([100, 250, 200, 350],   "middle-left",   "centre exactly on the top grid line (counts below)"),
    ([-50, -50, 50, 50],     "top-left",      "box sticking out past the top-left corner"),
    ([1400, 400, 1500, 500], "middle-right",  "box touching the right edge"),
    ([1400, 800, 1500, 900], "bottom-right",  "box in the bottom-right corner"),
    ([700, 850, 800, 950],   "bottom-centre", "box sticking out past the bottom edge"),
    ([1600, 100, 1700, 200], "top-right",     "box completely outside the photo (centre capped)"),
    ([0, 0, 1500, 900],      "middle-centre", "box covering the whole photo"),
    ([10, 10, 12, 12],       "top-left",      "tiny 2x2 box"),
]
edge_frame = make_frame("boundaries", W, H, [(box, "Plastic", 0.9) for box, _, _ in EDGE_CASES])
for item, (box, expected, what) in zip(localise(edge_frame), EDGE_CASES):
    check(S3, what, item.zone == expected, f"-> {item.zone}" + ("" if item.zone == expected else f", expected {expected}"))
render(edge_frame, localise(edge_frame), f"{OUT}/boundaries.png")

# One object in every zone, plus extras: more objects than fit in the Plastic & Metal bin, and two overlapping boxes
zones = [(r, c) for r in range(3) for c in range(3)]
crowd = [([c * 500 + 150, r * 300 + 100, c * 500 + 350, r * 300 + 200], cat, 0.9)
         for (r, c), cat in zip(zones, ["Plastic", "Paper", "Glass", "Metal", "Styrofoam",
                                        "Contaminated waste", "Plastic", "Paper", "Glass"])]
crowd += [([620, 380, 700, 460], "Plastic", 0.85), ([640, 400, 720, 480], "Metal", 0.75)]     # overlapping pair
crowd_frame = make_frame("multi_objects", W, H, crowd)
crowd_items = localise(crowd_frame)
check(S3, f"{len(crowd)} objects in one photo: all localised", len(crowd_items) == len(crowd), f"{len(crowd_items)} found")
expected_zones = [f"{['top', 'middle', 'bottom'][r]}-{['left', 'centre', 'right'][c]}" for r, c in zones]
check(S3, "one object in each of the 9 zones", [i.zone for i in crowd_items[:9]] == expected_zones)
check(S3, "two overlapping objects: both kept", {i.detection_id for i in crowd_items} >= {9, 10})
recycle = sum(i.bin_id == "recycle" for i in crowd_items)
check(S3, f"Plastic & Metal bin: {recycle} objects, room for {LINES_PER_BIN} lines",
      None, f"{LINES_PER_BIN - 1} named + '+{recycle - LINES_PER_BIN + 1} more'")
labels = screen_checks(crowd_frame, "multi_objects")
check(S3, f"labels overlapping each other ({len(labels)} labels)", None, f"{overlapping_pairs(labels)} overlapping pairs")


# ---------------------------------------------------------------- Report
total = passed = 0
for section, rows in results.items():
    tests = [p for _, p, _ in rows if p is not None]
    total, passed = total + len(tests), passed + sum(tests)
    print(f"\n{section}: {sum(tests)}/{len(tests)} passed")
    for case, p, detail in rows:
        if section != S2 or not p:          # section 2 has many rows: only show its failures
            status = "NOTE" if p is None else "PASS" if p else "FAIL"
            print(f"  {status}  {case:<62} {detail}")
print(f"\nTotal: {passed}/{total} passed. Test screens saved to {OUT}/")
if passed < total:
    sys.exit(1)
