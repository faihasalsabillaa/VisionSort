"""Turn bounding boxes into image positions, and join P1 + P2 results."""
from bins import bin_for
from contracts import Frame, LocalisedItem

GRID_ROWS, GRID_COLS = 3, 3
ROW_NAMES = ["top", "middle", "bottom"]
COL_NAMES = ["left", "centre", "right"]


def bbox_centre(bbox_xyxy: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return (x1 + x2) / 2, (y1 + y2) / 2


def normalise(point: tuple[float, float], width: int, height: int) -> tuple[float, float]:
    """Pixels -> 0..1, so the same numbers work for any image resolution."""
    x, y = point
    clamp = lambda v: max(0.0, min(1.0, v))
    return clamp(x / width), clamp(y / height)


def grid_cell(norm_point: tuple[float, float], rows: int = GRID_ROWS, cols: int = GRID_COLS) -> tuple[int, int]:
    nx, ny = norm_point
    # min(...) stops a point exactly on the right/bottom edge (1.0) landing in a cell that doesn't exist
    col = min(int(nx * cols), cols - 1)
    row = min(int(ny * rows), rows - 1)
    return row, col


def zone_name(row: int, col: int) -> str:
    return f"{ROW_NAMES[row]}-{COL_NAMES[col]}"


def localise(frame: Frame) -> list[LocalisedItem]:
    classes_by_id = {c.detection_id: c for c in frame.classifications}
    items = []
    for det in frame.detections:
        cls = classes_by_id.get(det.id)
        category = cls.category if cls else "unknown"
        confidence = cls.confidence if cls else 0.0

        centre = bbox_centre(det.bbox_xyxy)
        norm = normalise(centre, frame.width, frame.height)
        row, col = grid_cell(norm)

        items.append(LocalisedItem(
            detection_id=det.id,
            category=category,
            confidence=confidence,
            centre_px=centre,
            centre_norm=(round(norm[0], 3), round(norm[1], 3)),
            grid_cell=(row, col),
            zone=zone_name(row, col),
            bin_id=bin_for(category, confidence, detection_confidence=det.det_confidence),
        ))
    return items
