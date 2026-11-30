"""Virtual bins: which waste categories each bin accepts, and how it looks on screen."""


BINS = {
    "paper":     {"label": "Paper & Card",    "colour": (66, 133, 244),  "accepts": ["paper", "cardboard"]},
    "recycle":   {"label": "Plastic & Metal", "colour": (240, 170, 0),   "accepts": ["plastic", "metal"]},
    "glass":     {"label": "Glass",           "colour": (52, 168, 83),   "accepts": ["glass"]},
    "styrofoam": {"label": "Styrofoam",       "colour": (171, 71, 188),  "accepts": ["styrofoam"]},
    "general":   {"label": "General Waste",   "colour": (120, 120, 120), "accepts": ["contaminated waste", "trash"]},
}

FALLBACK_BIN = "general"     
MIN_CONFIDENCE = 0.5         
MIN_DETECTION = 0.7          
                             


def bin_for(category: str, confidence: float, min_confidence: float = MIN_CONFIDENCE,
            detection_confidence: float | None = None, min_detection: float = MIN_DETECTION) -> str:
 
    if confidence < min_confidence:
        return FALLBACK_BIN
    if detection_confidence is not None and detection_confidence < min_detection:
        return FALLBACK_BIN
    for bin_id, info in BINS.items():
        if category in info["accepts"]:
            return bin_id
    return FALLBACK_BIN
