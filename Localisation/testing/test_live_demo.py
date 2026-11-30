"""Tests for the tracker and material voting in live_demo.py (no camera needed).
Run: python test_live_demo.py"""
from PIL import Image

import tempfile
from pathlib import Path

from live_demo import RECHECK_EVERY, VOTES, Analyser, Tracker, save_crop, tracks_to_screen
from pipeline import VisionSort


def det(box, det_conf=0.9, material="Paper", confidence=0.8):
    return {"box": box, "det_conf": det_conf, "material": material, "confidence": confidence}


bottle = [100, 100, 200, 300]
moved = [105, 102, 205, 302]           # the same bottle, slightly shifted in the next frame
flash = [400, 50, 450, 90]             # a reflection that only shows up in one frame

# Appearing, staying and disappearing
tracker = Tracker(appear=2, show_conf=0.7, keep_conf=0.4, grace=2)
assert tracker.update([det(bottle)]) == []                       # frame 1: seen once, not shown yet
shown = tracker.update([det(moved), det(flash)])                 # frame 2: bottle seen twice -> appears
assert len(shown) == 1 and shown[0].box == moved                 # ...the flash (seen once) doesn't
assert len(tracker.update([det(bottle, det_conf=0.5)])) == 1     # P1 only 50% sure: stays (no flicker)
assert len(tracker.update([])) == 1                              # missed once: stays
assert len(tracker.update([])) == 1                              # missed twice: stays
assert tracker.update([]) == []                                  # missed three times: gone

# An object P1 is never at least 70% sure about never appears
unsure = Tracker()
for _ in range(5):
    assert unsure.update([det(bottle, det_conf=0.55)]) == []

# Voting: one bad frame doesn't flip the material
voting = Tracker()
for material, confidence in [("Paper", 0.6), ("Paper", 0.7), ("Plastic", 0.55), ("Paper", 0.65)]:
    shown = voting.update([det(bottle, material=material, confidence=confidence)])
material, confidence = shown[0].material()
assert material == "Paper" and abs(confidence - 0.65) < 1e-9     # average of the three Paper guesses

# The voted material goes through P3's normal rules: centre, zone and bin
frame, items = tracks_to_screen(shown, 640, 480)
assert (items[0].category, items[0].zone, items[0].bin_id) == ("paper", "middle-left", "paper")

# P2 is asked less often once it agrees with itself about an object (saves time)
steady = Tracker()
for frame_number in range(VOTES):
    assert steady.needs_material(bottle)                            # new or still collecting votes: ask P2
    steady.update([det(bottle)])
assert steady.tracks[0].settled() and not steady.needs_material(bottle)
for _ in range(RECHECK_EVERY - 1):                                  # P2 skipped: the track keeps its material
    shown = steady.update([det(bottle, material=None, confidence=None)])
    assert shown[0].material()[0] == "Paper"
assert steady.needs_material(bottle)                                # ...and is asked again now and then
steady.update([det(bottle, material=None, confidence=None), det(flash, material=None, confidence=None)])
assert len(steady.tracks) == 1                                      # P2 didn't see the flash: no track for it

undecided = Tracker()
for material in ["Paper", "Plastic"] * 3:                           # P2 keeps changing its mind: keep asking
    undecided.update([det(bottle, material=material)])
assert not undecided.tracks[0].settled() and undecided.needs_material(bottle)


# The whole live step: the same bottle in 20 frames asks P2 far fewer than 20 times
class OneBottle:
    def detect(self, image_bgr, name=None):
        x1, y1, x2, y2 = bottle
        return {"schema_version": "1.1", "image": name, "image_size": [640, 480],
                "detections": [{"object_id": 0, "bbox_xyxy": bottle, "center": [150, 200], "confidence": 0.9,
                                "crop": image_bgr[y1:y2, x1:x2].copy()}]}


asked = []
analyser = Analyser(VisionSort(OneBottle(), lambda crop: asked.append(1) or {"category": "Glass", "confidence": 0.9}),
                    Tracker())
camera = Image.new("RGB", (640, 480), (90, 90, 90))
for _ in range(20):
    frame, items = analyser.analyse(camera)
assert [(i.category, i.bin_id) for i in items] == [("glass", "glass")]
assert len(asked) == VOTES + (20 - VOTES) // RECHECK_EVERY, len(asked)

# Collect mode: the biggest object on screen is saved in the folder of the chosen material
with tempfile.TemporaryDirectory() as tmp:
    two = Tracker()
    for _ in range(2):
        shown = two.update([det(bottle), det([300, 300, 320, 320])])
    frame, _ = tracks_to_screen(shown, 640, 480)
    path = save_crop(camera, frame, "Contaminated waste", folder=Path(tmp))
    assert path.parent == Path(tmp) / "Contaminated waste" and Image.open(path).size == (100, 200)
    empty_frame, _ = tracks_to_screen([], 640, 480)
    centre = save_crop(camera, empty_frame, "Metal", folder=Path(tmp))   # P1 found nothing: the middle square
    assert centre.stem.endswith("_centre") and Image.open(centre).size == (288, 288)

print("All live demo tests passed")
