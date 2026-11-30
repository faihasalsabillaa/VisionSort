"""Virtual bins: which waste categories each bin accepts, and how it looks on screen."""

# Matches P2's ResNet-18 classes: Plastic, Paper, Metal, Glass, Styrofoam, Contaminated waste
# (contracts.py lowercases them). "cardboard" and "trash" are TrashNet names used by the sample data.
BINS = {
    "paper":     {"label": "Paper & Card",    "colour": (66, 133, 244),  "accepts": ["paper", "cardboard"]},
    "recycle":   {"label": "Plastic & Metal", "colour": (240, 170, 0),   "accepts": ["plastic", "metal"]},
    "glass":     {"label": "Glass",           "colour": (52, 168, 83),   "accepts": ["glass"]},
    "styrofoam": {"label": "Styrofoam",       "colour": (171, 71, 188),  "accepts": ["styrofoam"]},
    "general":   {"label": "General Waste",   "colour": (120, 120, 120), "accepts": ["contaminated waste", "trash"]},
}

FALLBACK_BIN = "general"     # unknown category, or not sure enough
MIN_CONFIDENCE = 0.5         # P2 less sure than this about the material -> General Waste
MIN_DETECTION = 0.7          # P1 less sure than this that it's rubbish at all -> General Waste
                             # (Week 5 Part B: false detections have median YOLO confidence 0.65, real rubbish 0.85)


def bin_for(category: str, confidence: float, min_confidence: float = MIN_CONFIDENCE,
            detection_confidence: float | None = None, min_detection: float = MIN_DETECTION) -> str:
    # Putting an uncertain item in recycling would contaminate it, so it goes to general:
    # either P2 isn't sure what material it is, or P1 isn't sure it's rubbish at all.
    if confidence < min_confidence:
        return FALLBACK_BIN
    if detection_confidence is not None and detection_confidence < min_detection:
        return FALLBACK_BIN
    for bin_id, info in BINS.items():
        if category in info["accepts"]:
            return bin_id
    return FALLBACK_BIN
