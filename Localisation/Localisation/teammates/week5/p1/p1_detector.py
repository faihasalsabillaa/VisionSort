import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SCHEMA_VERSION = "1.1"


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _ios(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    s.append(length - tile)
    return s


class Detector:
    def __init__(self, weights="best.pt", conf=0.5, pad=0.05, max_area=0.7,
                 imgsz=960, tiled=False, tile=640, overlap=0.2):
        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf
        self.pad = pad
        self.max_area = max_area
        self.tiled = tiled
        self.tile = tile
        self.overlap = overlap

    def _full(self, img, conf):
        r = self.model.predict(img, conf=conf, imgsz=self.imgsz, verbose=False)[0]
        return list(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()))

    def _tiled(self, img, conf):
        h, w = img.shape[:2]
        stride = max(1, int(self.tile * (1 - self.overlap)))
        crops, offsets = [], []
        for y in _starts(h, self.tile, stride):
            for x in _starts(w, self.tile, stride):
                crops.append(np.ascontiguousarray(img[y:y + self.tile, x:x + self.tile]))
                offsets.append((x, y))
        preds = self._full(img, conf)
        for r, (ox, oy) in zip(self.model.predict(crops, conf=conf, imgsz=640, verbose=False), offsets):
            for c, b in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                preds.append((c, [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy]))
        kept = []
        for c, b in sorted(preds, key=lambda p: -p[0]):
            if all(_iou(b, k) < 0.5 and _ios(b, k) < 0.7 for _, k in kept):
                kept.append((c, b))
        return kept

    def detect(self, image, conf=None, save_dir=None, name=None):
        conf = self.conf if conf is None else conf
        if isinstance(image, (str, Path)):
            name = name or Path(image).stem
            img = cv2.imread(str(image))
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {image}")
        else:
            name = name or "frame"
            img = image
        h, w = img.shape[:2]

        t0 = time.perf_counter()
        preds = self._tiled(img, conf) if self.tiled else self._full(img, conf)
        ms = (time.perf_counter() - t0) * 1000

        preds = [(c, b) for c, b in preds if (b[2] - b[0]) * (b[3] - b[1]) <= self.max_area * w * h]
        preds.sort(key=lambda p: -p[0])

        if save_dir is not None:
            (Path(save_dir) / "crops").mkdir(parents=True, exist_ok=True)

        dets = []
        for i, (c, (x1, y1, x2, y2)) in enumerate(preds):
            pw, ph = (x2 - x1) * self.pad, (y2 - y1) * self.pad
            cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
            cx2, cy2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
            crop = img[cy1:cy2, cx1:cx2].copy()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            det = {
                "object_id": i,
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "center": [round(cx, 1), round(cy, 1)],
                "center_norm": [round(cx / w, 4), round(cy / h, 4)],
                "confidence": round(float(c), 3),
                "crop": crop,
                "crop_path": None,
                "category": None,
                "category_confidence": None,
                "bin": None,
            }
            if save_dir is not None:
                cp = Path(save_dir) / "crops" / f"{name}_{i}.jpg"
                cv2.imwrite(str(cp), crop)
                det["crop_path"] = str(cp)
            dets.append(det)

        return {
            "schema_version": SCHEMA_VERSION,
            "image": name,
            "image_size": [w, h],
            "inference_ms": round(ms, 1),
            "conf_threshold": conf,
            "max_area": self.max_area,
            "imgsz": self.imgsz,
            "tiled": self.tiled,
            "tile": self.tile if self.tiled else None,
            "detections": dets,
        }

    @staticmethod
    def to_json(result):
        out = dict(result)
        out["detections"] = [{k: v for k, v in d.items() if k != "crop"} for d in result["detections"]]
        return out
