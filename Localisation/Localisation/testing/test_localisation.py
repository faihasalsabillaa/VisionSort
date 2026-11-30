"""Quick checks: python test_localisation.py"""
from bins import bin_for
from contracts import Classification, Detection, _build, frame_from_p1
from localisation import localise
from localisation import bbox_centre, grid_cell, normalise, zone_name

assert bbox_centre([0, 0, 100, 50]) == (50, 25)
assert normalise((320, 240), 640, 480) == (0.5, 0.5)
assert normalise((700, -5), 640, 480) == (1.0, 0.0)          # boxes poking outside the image get clamped
assert grid_cell((0.0, 0.0)) == (0, 0)
assert grid_cell((1.0, 1.0)) == (2, 2)                        # right/bottom edge stays inside the grid
assert zone_name(*grid_cell((0.5, 0.1))) == "top-centre"
assert bin_for("cardboard", 0.9) == "paper"
assert bin_for("plastic", 0.3) == "general"                   # too uncertain
assert bin_for("banana", 0.99) == "general"                   # category no bin accepts
assert bin_for("styrofoam", 0.9) == "styrofoam"
assert bin_for("plastic", 0.9, detection_confidence=0.69) == "general"   # P1 not sure it's rubbish (rule B)
assert bin_for("plastic", 0.9, detection_confidence=0.7) == "recycle"

assert Classification(0, " Plastic ", 0.9).category == "plastic"   # capitals and spaces cleaned up
assert _build(Detection, {"id": 0, "bbox_xyxy": [0, 0, 1, 1], "det_class": "can",
                          "det_confidence": 0.9, "track_id": 7}, "test").id == 0   # extra field ignored
try:
    _build(Detection, {"id": 0, "box": [0, 0, 1, 1], "det_class": "can", "det_confidence": 0.9}, "detections[0]")
    assert False, "should have raised an error"
except ValueError as e:
    assert "bbox_xyxy" in str(e)                              # message names the missing field
# P1's team format (schema v1.0), with P2's category filled in for one object and not the other
p1_result = {
    "schema_version": "1.0", "image": "photo", "image_size": [1537, 2049],
    "detections": [
        {"object_id": 0, "bbox_xyxy": [100, 100, 400, 600], "center": [250, 350], "confidence": 0.9,
         "category": "Styrofoam", "category_confidence": 0.8, "bin": None},
        {"object_id": 1, "bbox_xyxy": [1100, 1600, 1400, 1900], "center": [1250, 1750], "confidence": 0.7,
         "category": None, "category_confidence": None, "bin": None},
    ],
}
items = localise(frame_from_p1(p1_result))
assert [(i.category, i.zone, i.bin_id) for i in items] == [
    ("styrofoam", "top-left", "styrofoam"), ("unknown", "bottom-right", "general")]
assert items[0].centre_px == tuple(p1_result["detections"][0]["center"])   # P3's centre matches P1's

print("All tests passed")
