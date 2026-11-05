"""Draw the output screen: the camera image on the left, the virtual bins on the right."""
import os
from PIL import Image, ImageDraw, ImageFont

from bins import BINS
from contracts import Frame, LocalisedItem
from localisation import GRID_COLS, GRID_ROWS

CANVAS_W, CANVAS_H = 1100, 600
SCENE_X, SCENE_Y, SCENE_W, SCENE_H = 20, 60, 640, 480
PANEL_X, PANEL_W = 700, 380
BIN_H, BIN_GAP = 112, 10

FONT = ImageFont.load_default(size=14)
TITLE_FONT = ImageFont.load_default(size=20)


def _scene_image(frame: Frame) -> Image.Image:
    if frame.image_path and os.path.exists(frame.image_path):
        return Image.open(frame.image_path).convert("RGB").resize((SCENE_W, SCENE_H))
    img = Image.new("RGB", (SCENE_W, SCENE_H), (215, 215, 215))
    ImageDraw.Draw(img).text((10, 10), "no image - placeholder background", fill=(90, 90, 90), font=FONT)
    return img


def _bin_box(index: int) -> tuple[int, int, int, int]:
    y1 = SCENE_Y + index * (BIN_H + BIN_GAP)
    return PANEL_X, y1, PANEL_X + PANEL_W, y1 + BIN_H


def render(frame: Frame, items: list[LocalisedItem], out_path: str) -> None:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    canvas.paste(_scene_image(frame), (SCENE_X, SCENE_Y))
    draw = ImageDraw.Draw(canvas)
    draw.text((SCENE_X, 20), f"Frame {frame.frame_id}", fill="black", font=TITLE_FONT)
    draw.text((PANEL_X, 20), "Virtual bins", fill="black", font=TITLE_FONT)

    # The image may be any size; the scene on screen is always 640x480, so scale coordinates.
    sx, sy = SCENE_W / frame.width, SCENE_H / frame.height

    # 3x3 grid lines showing the zones
    for c in range(1, GRID_COLS):
        x = SCENE_X + c * SCENE_W / GRID_COLS
        draw.line([(x, SCENE_Y), (x, SCENE_Y + SCENE_H)], fill=(255, 255, 255), width=1)
    for r in range(1, GRID_ROWS):
        y = SCENE_Y + r * SCENE_H / GRID_ROWS
        draw.line([(SCENE_X, y), (SCENE_X + SCENE_W, y)], fill=(255, 255, 255), width=1)

    bin_index = {bin_id: i for i, bin_id in enumerate(BINS)}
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
        box = [SCENE_X + bx1 * sx, SCENE_Y + by1 * sy, SCENE_X + bx2 * sx, SCENE_Y + by2 * sy]
        cx, cy = SCENE_X + item.centre_px[0] * sx, SCENE_Y + item.centre_px[1] * sy

        draw.rectangle(box, outline=colour, width=3)
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=colour, outline="black")
        draw.text((box[0] + 3, box[1] - 17), f"#{item.detection_id} {item.category} {item.confidence:.2f}",
                  fill="black", font=FONT)

        # list the item inside its bin, and draw a line from the object to that bin
        x1, y1, _, _ = _bin_box(bin_index[item.bin_id])
        line_y = y1 + 30 + bin_lines[item.bin_id] * 18
        bin_lines[item.bin_id] += 1
        draw.text((x1 + 10, line_y), f"#{item.detection_id} {item.category} ({item.confidence:.2f}) - {item.zone}",
                  fill="black", font=FONT)
        draw.line([(cx, cy), (x1, line_y + 8)], fill=colour, width=1)

    canvas.save(out_path)
