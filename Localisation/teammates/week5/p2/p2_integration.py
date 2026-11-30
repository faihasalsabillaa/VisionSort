"""VisionSort: P1 detection -> P2 classification, ready for P3.

    from p2_integration import VisionSortPipeline

    pipe = VisionSortPipeline()                 # loads P1's detector + P2's classifier
    result = pipe.process_frame(frame_bgr)      # frame from cv2 / camera, or an image path
    for d in result["detections"]:
        d["center"], d["category"], d["category_confidence"], d["uncertain"]
    json_ready = pipe.to_json(result)           # same as P1's JSON, crops removed

Output is P1's schema with the P2 fields filled in:
    category              'plastic' | 'paper' | 'metal' | 'glass' | 'trash' | 'unknown'
                          ('unknown' = confidence below the reject threshold, or crop unusable)
    category_confidence   classifier confidence 0-1
    material              the six-class best guess (Plastic, Paper, Metal, Glass,
                          Styrofoam, Contaminated waste), kept even when 'unknown'
    uncertain             True exactly when category is 'unknown'
    top3                  three most likely materials with confidences
    bin                   left as P1 gave it (None) unless you pass bin_map

Folder layout (everything in one folder):
    inference.py, p2_integration.py        (P2)
    models/resnet18_visionsort_best.pt     (P2)
    p1_detector.py, best.pt                (P1, from capstone_p1/handoff/)

Command line:
    python p2_integration.py --selftest
    python p2_integration.py photo.jpg --out result.json --annotate photo_out.jpg
    python p2_integration.py --camera 0 --det-conf 0.7
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
for _p in (BASE_DIR, BASE_DIR / "p1_handoff"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import inference  # P2 classifier (loads the model on import)
from p1_detector import Detector  # P1 detector

# The classifier was trained on crops of at least 8 px per side.
MIN_CROP_SIZE = 8

# Example mapping from P2 categories to bin names. P3 owns the real one; pass
# your own as VisionSortPipeline(bin_map=...). Anything missing -> DEFAULT_BIN.
DEFAULT_BIN_MAP = {
    "plastic": "Plastic bin",
    "paper": "Paper bin",
    "metal": "Metal bin",
    "glass": "Glass bin",
    "trash": "Residual bin",
    "unknown": "Residual bin",
}
DEFAULT_BIN = "Residual bin"

# Overlay colours (BGR) per P3 category.
COLORS = {
    "plastic": (219, 119, 31),
    "paper": (14, 127, 255),
    "metal": (127, 127, 127),
    "glass": (207, 190, 23),
    "trash": (75, 86, 140),
    "unknown": (60, 60, 220),
}


def classify(crop_bgr):
    """P1's expected hook: classify(crop_bgr) -> (category, confidence)."""
    r = inference.classify_detection(crop_bgr, 0, bgr=True)
    return r["category"], r["confidence"]


def _unknown(reason):
    return {
        "category": inference.UNKNOWN,
        "confidence": 0.0,
        "material": None,
        "uncertain": True,
        "top3": [],
        "error": reason,
    }


def _get_crop(det):
    """BGR crop for one detection: in-memory crop first, then crop_path."""
    crop = det.get("crop")
    if crop is None and det.get("crop_path"):
        crop = cv2.imread(str(det["crop_path"]))
    return crop


class VisionSortPipeline:
    def __init__(self, weights=None, det_conf=None, bin_map=None):
        """weights: P1's best.pt (default: best.pt next to this file, or the
        P1_WEIGHTS environment variable). det_conf: detector confidence
        threshold (default: whatever p1_detector uses). bin_map: optional dict
        category -> bin name; fills d['bin'] when given."""
        weights = weights or os.environ.get("P1_WEIGHTS") or BASE_DIR / "best.pt"
        if not Path(weights).exists():
            raise FileNotFoundError(
                f"Detector weights not found: {weights}. Copy best.pt from "
                "capstone_p1/handoff/ next to this file or set P1_WEIGHTS."
            )
        kwargs = {} if det_conf is None else {"conf": det_conf}
        self.detector = Detector(weights, **kwargs)
        self.bin_map = bin_map

    def process_frame(self, image, det_conf=None, save_dir=None, name=None):
        """Detect, classify every detection, and return P1's result dict.

        image: BGR NumPy array (camera frame) or an image path.
        det_conf: override the detector threshold for this call only.
        """
        kwargs = {}
        if det_conf is not None:
            kwargs["conf"] = det_conf
        if save_dir is not None:
            kwargs["save_dir"] = save_dir
        if name is not None:
            kwargs["name"] = name
        result = self.detector.detect(image, **kwargs)

        dets = result["detections"]
        outcomes = [None] * len(dets)

        usable, usable_idx = [], []
        for i, d in enumerate(dets):
            crop = _get_crop(d)
            if crop is None or crop.size == 0:
                outcomes[i] = _unknown("no crop available")
            elif min(crop.shape[:2]) < MIN_CROP_SIZE:
                outcomes[i] = _unknown(f"crop smaller than {MIN_CROP_SIZE}px")
            else:
                usable.append(crop)
                usable_idx.append(i)

        if usable:
            batch = inference.classify_batch(usable, detection_ids=usable_idx, bgr=True)
            for i, r in zip(usable_idx, batch):
                outcomes[i] = r

        for d, r in zip(dets, outcomes):
            d["category"] = r["category"]
            d["category_confidence"] = r["confidence"]
            d["material"] = r["material"]
            d["uncertain"] = r["uncertain"]
            d["top3"] = r["top3"]
            if "error" in r:
                d["classification_error"] = r["error"]
            if self.bin_map is not None:
                d["bin"] = self.bin_map.get(r["category"], DEFAULT_BIN)

        result["classifier"] = {
            "model": "resnet18",
            "reject_threshold": inference.CONFIDENCE_THRESHOLD,
        }
        return result

    def to_json(self, result):
        """JSON-serialisable copy of a result (crops removed)."""
        return self.detector.to_json(result)

    @staticmethod
    def draw(image_bgr, result):
        """Return a copy of the frame with boxes, labels and centre points."""
        out = image_bgr.copy()
        for d in result["detections"]:
            x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
            cx, cy = map(int, d["center"])
            cat = d.get("category") or "unknown"
            color = COLORS.get(cat, COLORS["unknown"])
            if cat == "unknown":
                guess = d.get("material")
                label = f"#{d['object_id']} unknown"
                if guess:
                    label += f" ({guess}? {d['category_confidence']:.2f})"
            else:
                label = f"#{d['object_id']} {d['material']} {d['category_confidence']:.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.circle(out, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(out, label, (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out


def _print_result(result):
    dets = result["detections"]
    print(f"{result['image']}: {len(dets)} detection(s), "
          f"detector {result.get('inference_ms', '?')} ms")
    for d in dets:
        print(f"  #{d['object_id']} centre={d['center']} det_conf={d['confidence']} "
              f"-> {d['category']} ({d['category_confidence']}) "
              f"[{d['material']}]{' UNCERTAIN' if d['uncertain'] else ''}")


def _run_camera(pipe, index, det_conf, every):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    print("Camera running. Press q to quit.")
    n, last = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % every == 0:
            last = pipe.process_frame(frame, det_conf=det_conf)
        n += 1
        shown = pipe.draw(frame, last) if last else frame
        cv2.imshow("VisionSort", shown)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="VisionSort P1 -> P2 pipeline")
    ap.add_argument("images", nargs="*", help="image file(s) to process")
    ap.add_argument("--weights", help="P1 best.pt (default: next to this file)")
    ap.add_argument("--det-conf", type=float, help="detector confidence threshold")
    ap.add_argument("--out", help="write the JSON result here (single image)")
    ap.add_argument("--annotate", help="write the annotated image here (single image)")
    ap.add_argument("--camera", type=int, help="camera index for live mode")
    ap.add_argument("--every", type=int, default=1, help="live mode: process every Nth frame")
    ap.add_argument("--selftest", action="store_true", help="check everything loads and runs")
    args = ap.parse_args()

    pipe = VisionSortPipeline(args.weights, det_conf=args.det_conf, bin_map=DEFAULT_BIN_MAP)

    if args.selftest:
        blank = np.full((480, 640, 3), 127, np.uint8)
        res = pipe.process_frame(blank)
        print(f"device: {inference.device} | classes: {inference.class_names}")
        print(f"blank frame -> {len(res['detections'])} detection(s) (should be 0)")
        json.dumps(pipe.to_json(res))
        print("Self-test finished OK")
        return

    if args.camera is not None:
        _run_camera(pipe, args.camera, args.det_conf, max(1, args.every))
        return

    if not args.images:
        ap.print_help()
        return

    for path in args.images:
        res = pipe.process_frame(path)
        _print_result(res)
        if len(args.images) == 1:
            if args.out:
                Path(args.out).write_text(json.dumps(pipe.to_json(res), indent=2))
                print("JSON written to", args.out)
            if args.annotate:
                cv2.imwrite(args.annotate, pipe.draw(cv2.imread(path), res))
                print("Annotated image written to", args.annotate)


if __name__ == "__main__":
    main()
