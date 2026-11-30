"""VisionSort P2 - waste material classifier (ResNet-18).

Usage from P1 / P3 code:

    import inference
    result = inference.classify_detection(crop, detection_id=0)
    # {'detection_id': 0, 'category': 'plastic', 'confidence': 0.91,
    #  'material': 'Plastic', 'uncertain': False, 'top3': [...]}
    # Below the confidence threshold, category is "unknown" (-> Residual bin).

`crop` can be a file path, a PIL image, or a NumPy array. NumPy arrays are
assumed to be BGR (what OpenCV and YOLO's `orig_img` give you). Pass
bgr=False if your array is already RGB.

Self-test (run this on every teammate's machine, CPU is fine):

    python inference.py                     # loads model, runs a dummy image
    python inference.py crop1.jpg crop2.jpg # also predicts on your own crops

The checkpoint is looked up at models/resnet18_visionsort_best.pt next to
this file. To keep it elsewhere, set VISIONSORT_CHECKPOINT=/path/to/file.pt
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------- configuration
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = Path(
    os.environ.get(
        "VISIONSORT_CHECKPOINT",
        BASE_DIR / "models" / "resnet18_visionsort_best.pt",
    )
)

# Reject rule: a prediction below this confidence gets category "unknown"
# (P3 sends it to the Residual bin). The best guess is still returned in
# 'material' so the website can ask the user to confirm it.
# PLACEHOLDER: set it from the threshold analysis on detector crops.
# Note: some wrong predictions and some false detections score 90%+, so the
# rule catches only part of them.
CONFIDENCE_THRESHOLD = 0.8
UNKNOWN = "unknown"


def _final_category(material, confidence):
    """P3 bin for a prediction, or 'unknown' if confidence is too low."""
    if confidence < CONFIDENCE_THRESHOLD:
        return UNKNOWN
    return P3_CATEGORY_MAPPING[material]

# Six predicted materials -> bins used by P3's simulation.
P3_CATEGORY_MAPPING = {
    "Paper": "paper",
    "Plastic": "plastic",
    "Metal": "metal",
    "Glass": "glass",
    "Styrofoam": "trash",
    "Contaminated waste": "trash",
}

# ---------------------------------------------------------------- model loading
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found at {CHECKPOINT_PATH}. Put "
        "resnet18_visionsort_best.pt in a 'models' folder next to inference.py, "
        "or set the VISIONSORT_CHECKPOINT environment variable."
    )


def _load_checkpoint(path):
    # weights_only=True is safer; fall back for checkpoints holding other objects.
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


checkpoint = _load_checkpoint(CHECKPOINT_PATH)
class_names = checkpoint["class_names"]

_missing = set(class_names) - set(P3_CATEGORY_MAPPING)
if _missing:
    raise ValueError(
        f"Classes {sorted(_missing)} have no entry in P3_CATEGORY_MAPPING."
    )

model = torchvision.models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(checkpoint["model_state"])
model = model.to(device)
model.eval()

inference_transform = transforms.Compose(
    [
        transforms.Resize((checkpoint["img_size"], checkpoint["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=checkpoint["mean"], std=checkpoint["std"]),
    ]
)


# ---------------------------------------------------------------- helpers
def _to_pil(image, bgr=True):
    """Turn a path, PIL image or NumPy array into an RGB PIL image."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.size == 0:
            raise ValueError("Empty crop (zero width or height).")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
            if bgr:
                arr = arr[:, :, ::-1]
        image = Image.fromarray(np.ascontiguousarray(arr))
    elif not isinstance(image, Image.Image):
        raise TypeError(f"Unsupported image type: {type(image).__name__}")

    if image.width == 0 or image.height == 0:
        raise ValueError("Empty crop (zero width or height).")
    return image.convert("RGB")


def _probabilities(images, bgr=True):
    """Class probabilities for a list of images, shape (N, num_classes)."""
    batch = torch.stack([inference_transform(_to_pil(im, bgr)) for im in images])
    with torch.no_grad():
        logits = model(batch.to(device))
    return torch.softmax(logits, dim=1).cpu()


def _describe(probs):
    """Turn one probability vector into a result dictionary."""
    top_p, top_i = torch.topk(probs, k=min(3, len(class_names)))
    top3 = [
        {"category": class_names[i], "confidence": round(float(p), 4)}
        for p, i in zip(top_p, top_i)
    ]
    return top3[0]["category"], top3[0]["confidence"], top3


# ---------------------------------------------------------------- public API
def predict_waste(image, bgr=True):
    """Predict the material of one crop.

    Returns {'category': <one of the six classes>, 'confidence': float,
    'top3': [...]}.
    """
    category, confidence, top3 = _describe(_probabilities([image], bgr)[0])
    return {"category": category, "confidence": confidence, "top3": top3}


def classify_detection(crop, detection_id, bgr=True):
    """Classify one detected object for P3.

    'category' is the P3 bin (paper/plastic/metal/glass/trash), or "unknown"
    when confidence is below CONFIDENCE_THRESHOLD. 'material' is the original
    six-class best guess (kept even when category is "unknown"), and
    'uncertain' is True exactly when category is "unknown". If the crop cannot
    be read, category is "unknown", material is None and 'error' says why.
    """
    try:
        material, confidence, top3 = _describe(_probabilities([crop], bgr)[0])
    except Exception as exc:  # unreadable or empty crop
        return {
            "detection_id": int(detection_id),
            "category": UNKNOWN,
            "confidence": 0.0,
            "material": None,
            "uncertain": True,
            "top3": [],
            "error": str(exc),
        }
    return {
        "detection_id": int(detection_id),
        "category": _final_category(material, confidence),
        "confidence": confidence,
        "material": material,
        "uncertain": confidence < CONFIDENCE_THRESHOLD,
        "top3": top3,
    }


def classify_batch(crops, detection_ids=None, bgr=True):
    """Classify all crops from one frame; falls back to one-by-one on a bad crop."""
    if detection_ids is None:
        detection_ids = range(len(crops))
    try:
        all_probs = _probabilities(crops, bgr)
    except Exception:
        return [classify_detection(c, i, bgr) for c, i in zip(crops, detection_ids)]

    results = []
    for probs, det_id in zip(all_probs, detection_ids):
        material, confidence, top3 = _describe(probs)
        results.append(
            {
                "detection_id": int(det_id),
                "category": _final_category(material, confidence),
                "confidence": confidence,
                "material": material,
                "uncertain": confidence < CONFIDENCE_THRESHOLD,
                "top3": top3,
            }
        )
    return results


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Threshold: {CONFIDENCE_THRESHOLD}\n")

    paths = sys.argv[1:]
    if paths:
        for p in paths:
            r = classify_detection(p, 0)
            print(f"{Path(p).name}: {r}")
    else:
        dummy = Image.fromarray(np.random.randint(0, 255, (120, 90, 3), dtype=np.uint8))
        print("Dummy image:", classify_detection(dummy, 0))
        print("Empty crop :", classify_detection(np.zeros((0, 0, 3), np.uint8), 1))

    print("\nSelf-test finished OK")
