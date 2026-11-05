"""Draw the output screen: the camera image on the left, the virtual bins on the right."""
import os
from collections import Counter
from PIL import Image, ImageDraw, ImageFont, ImageOps

from bins import BINS
from contracts import Frame, LocalisedItem
from localisation import GRID_COLS, GRID_ROWS

CANVAS_W, CANVAS_H = 1100, 600
SCENE_X, SCENE_Y, SCENE_W, SCENE_H = 20, 60, 640, 480
PANEL_X, PANEL_W = 700, 380
BIN_H, BIN_GAP = 88, 8     # 5 bins x (88 + 8) = 480, same height as the scene
LINE_H = 18
LINES_PER_BIN = (BIN_H - 30) // LINE_H

FONT = ImageFont.load_default(size=14)
TITLE_FONT = ImageFont.load_default(size=20)


def _fit(frame: Frame) -> tuple[float, int, int, int, int]:
    """Scale and position that fit the photo inside the scene area without stretching it."""
    scale = min(SCENE_W / frame.width, SCENE_H / frame.height)
    w, h = round(frame.width * scale), round(frame.height * scale)
    return scale, SCENE_X + (SCENE_W - w) // 2, SCENE_Y + (SCENE_H - h) // 2, w, h


def _scene_image(frame: Frame, w: int, h: int) -> Image.Image:
    if frame.image_path and os.path.exists(frame.image_path):
        # exif_transpose turns phone photos upright, which is how the boxes were measured
        with Image.open(frame.image_path) as im:
            return ImageOps.exif_transpose(im).convert("RGB").resize((w, h))
    img = Image.new("RGB", (w, h), (215, 215, 215))
    ImageDraw.Draw(img).text((10, 10), "no image - placeholder", fill=(90, 90, 90), font=FONT)
    return img


def _bin_box(index: int) -> tuple[int, int, int, int]:
    y1 = SCENE_Y + index * (BIN_H + BIN_GAP)
    return PANEL_X, y1, PANEL_X + PANEL_W, y1 + BIN_H


def render(frame: Frame, items: list[LocalisedItem], out_path: str) -> None:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([SCENE_X, SCENE_Y, SCENE_X + SCENE_W, SCENE_Y + SCENE_H], fill=(240, 240, 240))

    # The photo may be any size or shape, so scale it down to fit and scale every coordinate the same way.
    scale, ox, oy, w, h = _fit(frame)
    canvas.paste(_scene_image(frame, w, h), (ox, oy))
    draw.text((SCENE_X, 20), f"Frame {frame.frame_id}", fill="black", font=TITLE_FONT)
    draw.text((PANEL_X, 20), "Virtual bins", fill="black", font=TITLE_FONT)

    # 3x3 grid lines showing the zones
    for c in range(1, GRID_COLS):
        x = ox + c * w / GRID_COLS
        draw.line([(x, oy), (x, oy + h)], fill=(255, 255, 255), width=1)
    for r in range(1, GRID_ROWS):
        y = oy + r * h / GRID_ROWS
        draw.line([(ox, y), (ox + w, y)], fill=(255, 255, 255), width=1)

    bin_index = {bin_id: i for i, bin_id in enumerate(BINS)}
    bin_totals = Counter(item.bin_id for item in items)
    bin_lines = {bin_id: 0 for bin_id in BINS}
    dets = {d.id: d for d in frame.detections}

    for bin_id, info in BINS.items():
        x1, y1, x2, y2 = _bin_box(bin_index[bin_id])
        draw.rectangle([x1, y1, x2, y2], outline=info["colour"], width=3)
        draw.rectangle([x1, y1, x2, y1 + 24], fill=info["colour"])
        draw.text((x1 + 8, y1 + 4), info["label"], fill="white", font=FONT)

    for item in items:
        colour = BINS[item.bin_id]["colour"]
        bx1, by1, bx2, by2 = dets[item.detection_id].bbox_xyxy
        box = [ox + bx1 * scale, oy + by1 * scale, ox + bx2 * scale, oy + by2 * scale]
        cx, cy = ox + item.centre_px[0] * scale, oy + item.centre_px[1] * scale

        draw.rectangle(box, outline=colour, width=3)
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=colour, outline="black")
        draw.text((box[0] + 3, max(box[1] - 17, SCENE_Y)), f"#{item.detection_id} {item.category} {item.confidence:.2f}",
                  fill="black", font=FONT)

        # List the item inside its bin, and draw a line from the object to that bin.
        # If a bin has more items than fit, the last line becomes "+N more".
        x1, y1, _, _ = _bin_box(bin_index[item.bin_id])
        n = bin_lines[item.bin_id]
        bin_lines[item.bin_id] += 1
        overflow = bin_totals[item.bin_id] > LINES_PER_BIN
        slot = min(n, LINES_PER_BIN - 1)
        line_y = y1 + 30 + slot * LINE_H
        if not overflow or n < LINES_PER_BIN - 1:
            draw.text((x1 + 10, line_y), f"#{item.detection_id} {item.category} ({item.confidence:.2f}) - {item.zone}",
                      fill="black", font=FONT)
        draw.line([(cx, cy), (x1, line_y + 8)], fill=colour, width=1)

    for bin_id, total in bin_totals.items():
        if total > LINES_PER_BIN:
            x1, y1, _, _ = _bin_box(bin_index[bin_id])
            hidden = total - (LINES_PER_BIN - 1)
            draw.text((x1 + 10, y1 + 30 + (LINES_PER_BIN - 1) * LINE_H), f"+{hidden} more", fill="black", font=FONT)

    canvas.save(out_path)
