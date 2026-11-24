"""The VisionSort pipeline for one photo: P1 finds the objects, P2 names each one's material,
P3 works out each centre, zone and bin, and draws the screen.
The notebooks and the website both use this file, so a fix only has to be made here."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from bins import BINS, MIN_DETECTION
from contracts import Frame, LocalisedItem, frame_from_p1
from localisation import localise
from simulation import render


def load_upright(path) -> Image.Image:
    """Open a photo and turn it upright (phone photos are often saved sideways with a rotation tag)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    """P1 works in OpenCV's BGR colour order; P2 and Pillow use RGB."""
    return Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1]))


def pil_to_bgr(photo: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.array(photo.convert("RGB"))[:, :, ::-1])


def iou(a, b) -> float:
    """Overlap of two [x1, y1, x2, y2] boxes: 0 = none, 1 = identical."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ios(a, b) -> float:
    """Overlap measured against the smaller box: 1 = one box lies completely inside the other."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0


def merge_duplicates(detections: list[dict]) -> list[dict]:
    """Keep the most confident box; drop boxes that overlap a kept one a lot (the same object counted twice).
    Week 5 Part B: removes about 10% of false detections for very few real objects."""
    kept = []
    for d in sorted(detections, key=lambda d: -d["confidence"]):
        if all(iou(d["bbox_xyxy"], k["bbox_xyxy"]) < 0.5 and ios(d["bbox_xyxy"], k["bbox_xyxy"]) < 0.7 for k in kept):
            kept.append(d)
    for i, d in enumerate(kept):                       # number the remaining objects 0, 1, 2, ...
        d["object_id"] = i
    return kept


@dataclass
class Result:
    frame_id: str
    photo: Image.Image
    team: dict                     # the team format (schema v1.0) with every field filled, crops left out
    frame: Frame
    items: list[LocalisedItem]


class VisionSort:
    def __init__(self, detector, classify, merge: bool = True):
        """detector: P1's p1_detector.Detector (anything with .detect(image_bgr, name=...)).
        classify: P2's inference.predict_waste (any function: PIL crop -> {"category", "confidence"}).
        merge: remove duplicate boxes on the same object before classifying."""
        self.detector = detector
        self.classify = classify
        self.merge = merge

    def run(self, photo: Image.Image, frame_id: str = "frame") -> Result:
        result = self.detector.detect(pil_to_bgr(photo), name=frame_id)          # P1: find and crop
        if self.merge:
            result["detections"] = merge_duplicates(result["detections"])
        for d in result["detections"]:                                           # P2: name the material
            prediction = self.classify(bgr_to_pil(d["crop"]))
            d["category"] = prediction["category"]
            d["category_confidence"] = prediction["confidence"]
        frame = frame_from_p1(result)                                            # P3: position and bin
        items = localise(frame)
        for d, item in zip(result["detections"], items):
            d["bin"] = BINS[item.bin_id]["label"]
        team = {**result, "detections": [{k: v for k, v in d.items() if k != "crop"} for d in result["detections"]]}
        return Result(frame_id, photo, team, frame, items)

    def save(self, result: Result, out_dir) -> Path:
        """Save the photo, the team JSON and P3's output screen. Returns the screen's path."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        photo_path = out_dir / f"{result.frame_id}_photo.jpg"
        result.photo.save(photo_path, quality=90)
        (out_dir / f"{result.frame_id}_team.json").write_text(json.dumps(result.team, indent=2))
        result.frame.image_path = str(photo_path)
        screen_path = out_dir / f"{result.frame_id}_screen.png"
        render(result.frame, result.items, str(screen_path))
        return screen_path


def display_items(result: Result, min_detection: float = MIN_DETECTION) -> list[LocalisedItem]:
    """The objects worth drawing on screen: those P1 is confident about. Detections below this still
    go to General Waste, but drawing them would put a box on every reflection and shadow."""
    confidence = {d.id: d.det_confidence for d in result.frame.detections}
    return [item for item in result.items if confidence[item.detection_id] >= min_detection]


def to_web(result: Result) -> dict:
    """The results as plain JSON for the website: everything it needs to draw boxes, centres and bins."""
    dets = {d.id: d for d in result.frame.detections}
    return {
        "frame_id": result.frame_id,
        "image_size": [result.frame.width, result.frame.height],
        "objects": [{
            "id": item.detection_id,
            "bbox_xyxy": dets[item.detection_id].bbox_xyxy,
            "detection_confidence": dets[item.detection_id].det_confidence,
            "category": item.category,
            "confidence": item.confidence,
            "centre_px": list(item.centre_px),
            "centre_norm": list(item.centre_norm),
            "zone": item.zone,
            "bin_id": item.bin_id,
            "bin_label": BINS[item.bin_id]["label"],
            "bin_colour": "#%02x%02x%02x" % BINS[item.bin_id]["colour"],
            "display": dets[item.detection_id].det_confidence >= MIN_DETECTION,   # draw this box on screen?
        } for item in result.items],
    }
