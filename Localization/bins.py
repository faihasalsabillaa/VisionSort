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

FALLBACK_BIN = "general"     # unknown category or classifier not sure enough
MIN_CONFIDENCE = 0.5


def bin_for(category: str, confidence: float, min_confidence: float = MIN_CONFIDENCE) -> str:
    # Putting an uncertain item in recycling would contaminate it, so it goes to general.
    if confidence < min_confidence:
        return FALLBACK_BIN
    for bin_id, info in BINS.items():
        if category in info["accepts"]:
            return bin_id
    return FALLBACK_BIN
