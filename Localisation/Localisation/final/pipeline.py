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


# Experiments for P2's accuracy (Week 5). Keep them off until the local notebook's Cell 19 shows they help.
CROP_PAD = 0.0      # extra space around each box that P2 sees: 0.1 = 10% on each side (some background helps?)
FLIP = False        # True: P2 also looks at a mirrored copy of each crop, and the two answers are averaged


def padded_crop(photo: Image.Image, box, pad: float) -> Image.Image:
    """The box cut out of the photo with `pad` extra on each side (as a share of the box), kept inside the photo."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return photo.crop((max(0, round(x1 - dx)), max(0, round(y1 - dy)),
                       min(photo.width, round(x2 + dx)), min(photo.height, round(y2 + dy)))).convert("RGB")


class P2Classifier:
    """P2's classifier, made faster: all the crops of a photo go through P2's model in one go (a batch),
    with P2's own preprocessing from inference.py. P2's file isn't changed.

    It gives exactly the same answers as P2's predict_waste. It checks this on the first crops, including at
    least one P2 isn't sure about (in case predict_waste has a reject rule), and uses predict_waste for those.
    If the two ever disagree, or inference.py doesn't have the parts needed, it simply keeps using predict_waste.

    flip=True also looks at a mirrored copy of each crop and averages the two answers. That is an experiment:
    its answers can differ from predict_waste's, so test it in Part B first (FLIP above)."""
    CHECKS = 5              # crops compared with predict_waste before the fast way is trusted

    def __init__(self, inference, flip: bool = False):
        self.inference, self.flip = inference, flip
        self.fast = all(hasattr(inference, name) for name in ("model", "inference_transform", "device", "class_names"))
        self.checked, self.checked_unsure = 0, False

    def __call__(self, crop: Image.Image) -> dict:
        return self.batch([crop])[0]

    def predict(self, crops: list[Image.Image]) -> list[dict]:
        """P2's model on all crops at once: the most likely material of each, with its probability."""
        import torch
        inf = self.inference
        x = torch.stack([inf.inference_transform(c.convert("RGB")) for c in crops]).to(inf.device)
        with torch.no_grad():
            probs = torch.softmax(inf.model(x), dim=1)
            if self.flip:                                    # the mirrored copies (flipped left-right)
                probs = (probs + torch.softmax(inf.model(torch.flip(x, dims=[3])), dim=1)) / 2
        best_p, best_i = probs.max(dim=1)
        return [{"category": inf.class_names[i], "confidence": p}
                for p, i in zip(best_p.cpu().tolist(), best_i.cpu().tolist())]

    def batch(self, crops: list[Image.Image]) -> list[dict]:
        if not crops:
            return []
        official = lambda: [self.inference.predict_waste(c) for c in crops]
        if not (self.fast or self.flip):
            return official()
        try:
            answers = self.predict(crops)
        except Exception:                                    # e.g. P2 changed inference.py
            self.fast = self.flip = False
            return official()
        if self.flip:
            return answers
        if self.checked < self.CHECKS or not self.checked_unsure:
            expected = official()
            for a, e in zip(answers, expected):
                if a["category"] != e["category"] or abs(a["confidence"] - float(e["confidence"])) > 1e-3:
                    self.fast = False                        # not the same as predict_waste: always use that
                    break
                self.checked += 1
                self.checked_unsure |= a["confidence"] < 0.8
            return expected
        return answers



def load_p2_weights(inference, path) -> dict:
    """Swap P2's model weights for fine-tuned ones (made by finetune_p2.py). P2's files aren't changed:
    predict_waste and P2Classifier simply use the new weights from then on."""
    import torch
    saved = torch.load(path, map_location=inference.device)
    if list(saved["class_names"]) != list(inference.class_names):
        raise ValueError(f"{path} was trained for the classes {saved['class_names']}, "
                         f"but P2's model has {list(inference.class_names)}")
    inference.model.load_state_dict(saved["state_dict"])
    inference.model.eval()
    return saved

@dataclass
class Result:
    frame_id: str
    photo: Image.Image
    team: dict                     # the team format (schema v1.0) with every field filled, crops left out
    frame: Frame
    items: list[LocalisedItem]


class VisionSort:
    def __init__(self, detector, classify, merge: bool = True, pad: float | None = None):
        """detector: P1's p1_detector.Detector (anything with .detect(image_bgr, name=...)).
        classify: P2's inference.predict_waste (any function: PIL crop -> {"category", "confidence"}),
        or a P2Classifier, which classifies all crops of a photo in one go.
        merge: remove duplicate boxes on the same object before classifying.
        pad: extra space around each box that P2 sees (0.1 = 10% on each side); None = CROP_PAD."""
        self.detector = detector
        self.classify = classify
        self.merge = merge
        self.pad = CROP_PAD if pad is None else pad

    def detect(self, photo: Image.Image, frame_id: str = "frame") -> dict:
        """P1: find and crop the objects (duplicates merged)."""
        result = self.detector.detect(pil_to_bgr(photo), name=frame_id)
        if self.merge:
            result["detections"] = merge_duplicates(result["detections"])
        return result

    def crops(self, photo: Image.Image, detections: list[dict]) -> list[Image.Image]:
        """The pictures P2 looks at: P1's own crops, or slightly bigger ones cut from the photo (pad)."""
        if self.pad <= 0:
            return [bgr_to_pil(d["crop"]) for d in detections]
        return [padded_crop(photo, d["bbox_xyxy"], self.pad) for d in detections]

    def classify_many(self, crops: list[Image.Image]) -> list[dict]:
        """P2: name the material of each crop, all in one go when the classifier can do that."""
        if hasattr(self.classify, "batch"):
            return self.classify.batch(crops)
        return [self.classify(crop) for crop in crops]

    def run(self, photo: Image.Image, frame_id: str = "frame") -> Result:
        result = self.detect(photo, frame_id)                                    # P1: find and crop
        answers = self.classify_many(self.crops(photo, result["detections"]))    # P2: name the material
        for d, prediction in zip(result["detections"], answers):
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
