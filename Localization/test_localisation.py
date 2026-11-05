"""Quick checks: python test_localisation.py"""
from bins import bin_for
from contracts import Classification, Detection, _build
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

assert Classification(0, " Plastic ", 0.9).category == "plastic"   # capitals and spaces cleaned up
assert _build(Detection, {"id": 0, "bbox_xyxy": [0, 0, 1, 1], "det_class": "can",
                          "det_confidence": 0.9, "track_id": 7}, "test").id == 0   # extra field ignored
try:
    _build(Detection, {"id": 0, "box": [0, 0, 1, 1], "det_class": "can", "det_confidence": 0.9}, "detections[0]")
    assert False, "should have raised an error"
except ValueError as e:
    assert "bbox_xyxy" in str(e)                              # message names the missing field
print("All tests passed")
