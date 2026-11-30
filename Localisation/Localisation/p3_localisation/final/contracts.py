"""The data format shared by P1 (detection), P2 (classification) and P3 (localisation).

One JSON file describes one image ("frame"):
  - P1 fills in `detections`      -> where each object is (bounding box)
  - P2 fills in `classifications` -> what waste type each object is
  - P3 joins them on the detection id and works out position + bin
"""
import json
from dataclasses import dataclass, asdict, fields


@dataclass
class Detection:
    """One object found by P1's YOLO detector."""
    id: int                    # unique within the frame; P2 refers back to it
    bbox_xyxy: list[float]     # [x1, y1, x2, y2] in pixels, origin = top-left corner
    det_class: str             # YOLO's own label, e.g. "bottle"
    det_confidence: float      # 0.0 - 1.0


@dataclass
class Classification:
    """P2's waste category for one detected object (the cropped box)."""
    detection_id: int          # matches Detection.id
    category: str              # e.g. "plastic", "paper", "glass", "metal", "cardboard", "trash"
    confidence: float          # 0.0 - 1.0

    def __post_init__(self):
        # P2 might send "Plastic" or " plastic "; bins.py expects "plastic"
        self.category = self.category.strip().lower()


@dataclass
class Frame:
    frame_id: str
    width: int
    height: int
    image_path: str | None
    detections: list[Detection]
    classifications: list[Classification]


@dataclass
class LocalisedItem:
    """P3's output: one object with its position and the bin it should go in."""
    detection_id: int
    category: str
    confidence: float
    centre_px: tuple[float, float]     # (x, y) in pixels
    centre_norm: tuple[float, float]   # (x, y) scaled to 0-1, independent of image size
    grid_cell: tuple[int, int]         # (row, col)
    zone: str                          # e.g. "top-left"
    bin_id: str


def _build(cls, entry: dict, where: str):
    """Turn one JSON entry into a dataclass, with a clear message if a field is missing."""
    expected = [f.name for f in fields(cls)]
    missing = [name for name in expected if name not in entry]
    if missing:
        raise ValueError(f"{where} is missing {missing}. "
                         f"It has {list(entry)}, but needs {expected}.")
    # Extra fields are ignored, so P1/P2 can add their own info without breaking P3.
    return cls(**{name: entry[name] for name in expected})


def load_frame(path: str) -> Frame:
    with open(path) as f:
        data = json.load(f)
    return Frame(
        frame_id=data["frame_id"],
        width=data["image"]["width"],
        height=data["image"]["height"],
        image_path=data["image"].get("path"),
        detections=[_build(Detection, d, f"detections[{i}]") for i, d in enumerate(data["detections"])],
        classifications=[_build(Classification, c, f"classifications[{i}]")
                         for i, c in enumerate(data["classifications"])],
    )


def frame_from_p1(result: dict, image_path: str | None = None) -> Frame:
    """Read P1's team output (schema v1.0) after P2 has filled in each detection's category."""
    for i, d in enumerate(result["detections"]):
        missing = [key for key in ("object_id", "bbox_xyxy", "confidence") if key not in d]
        if missing:
            raise ValueError(f"P1 detections[{i}] is missing {missing}. It has {list(d)}.")
    width, height = result["image_size"]
    dets = result["detections"]
    return Frame(
        frame_id=str(result["image"]),
        width=width,
        height=height,
        image_path=image_path,
        detections=[Detection(d["object_id"], d["bbox_xyxy"], "waste", d["confidence"]) for d in dets],
        # A detection P2 has not classified yet has category None: leave it out, so it shows as "unknown"
        classifications=[Classification(d["object_id"], d["category"], d["category_confidence"])
                         for d in dets if d.get("category") is not None],
    )


def save_items(items: list[LocalisedItem], frame_id: str, path: str) -> None:
    with open(path, "w") as f:
        json.dump({"frame_id": frame_id, "items": [asdict(i) for i in items]}, f, indent=2)
