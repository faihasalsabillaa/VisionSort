"""Virtual bins: which waste categories each bin accepts, and how it looks on screen."""

# Accepts both TrashNet's 6 material names and TACO's 60 category names (lowercase,
# because contracts.py lowercases categories). Anything not listed goes to general.
# This is a draft: check it against P2's final labels and your local recycling rules.
BINS = {
    "paper": {
        "label": "Paper & Card", "colour": (66, 133, 244),
        "accepts": ["paper", "cardboard",
                    "normal paper", "magazine paper", "wrapping paper", "paper bag",
                    "corrugated carton", "egg carton", "other carton", "toilet tube", "pizza box"],
    },
    "recycle": {
        "label": "Plastic & Metal", "colour": (240, 170, 0),
        "accepts": ["plastic", "metal",
                    "clear plastic bottle", "other plastic bottle", "plastic bottle cap",
                    "disposable plastic cup", "other plastic cup", "plastic lid", "spread tub",
                    "tupperware", "disposable food container", "other plastic container",
                    "drink can", "food can", "aerosol", "metal bottle cap", "metal lid",
                    "pop tab", "aluminium foil", "scrap metal", "drink carton"],
    },
    "glass": {
        "label": "Glass", "colour": (52, 168, 83),
        "accepts": ["glass", "glass bottle", "glass jar"],
    },
    "general": {
        "label": "General Waste", "colour": (120, 120, 120),
        "accepts": ["trash"],
    },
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
