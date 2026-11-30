"""Tests for the tracker and material voting in live_demo.py (no camera needed).
Run: python test_live_demo.py"""
from live_demo import Tracker, tracks_to_screen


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

print("All live demo tests passed")
