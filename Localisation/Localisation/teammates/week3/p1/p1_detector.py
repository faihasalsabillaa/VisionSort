import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SCHEMA_VERSION = "1.0"


class Detector:
    def __init__(self, weights="best.pt", conf=0.5, pad=0.05, max_area=0.4):
        self.model = YOLO(str(weights))
        self.conf = conf
        self.pad = pad
        self.max_area = max_area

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
        r = self.model.predict(img, conf=conf, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000

        if save_dir is not None:
            (Path(save_dir) / "crops").mkdir(parents=True, exist_ok=True)

        dets = []
        order = np.argsort(-r.boxes.conf.cpu().numpy()) if len(r.boxes) else []
        for k in order:
            x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
            if (x2 - x1) * (y2 - y1) > self.max_area * w * h:
                continue
            i = len(dets)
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
                "confidence": round(float(r.boxes.conf[k]), 3),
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
            "detections": dets,
        }

    @staticmethod
    def to_json(result):
        out = dict(result)
        out["detections"] = [{k: v for k, v in d.items() if k != "crop"} for d in result["detections"]]
        return out
