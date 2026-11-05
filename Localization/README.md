# P3 – Localisation & Simulation

Takes P1's bounding boxes and P2's waste categories, works out where each object is in the image, and shows which virtual bin it goes into.

## Run

Needs Python 3.10+ and Pillow (`pip install pillow`).

```
python test_localisation.py
python run_demo.py                          # uses sample_data/frame_001.json
python run_demo.py path/to/your_frame.json
```

Output goes to `output/`: a picture of the screen (`<frame_id>.png`) and P3's results as JSON (`<frame_id>_p3.json`).

## How the three parts connect

```
camera image ──► P1 YOLO ──► boxes + ids ──┬──► crop each box ──► P2 classifier ──► category per id
                                           │                                          │
                                           └──────────────► P3 joins on id ◄──────────┘
                                                            centre → zone → bin → screen
```

## Data format (one JSON per image)

```json
{
  "frame_id": "frame_001",
  "image": {"width": 640, "height": 480, "path": "images/frame_001.jpg"},
  "detections": [
    {"id": 0, "bbox_xyxy": [40, 50, 130, 210], "det_class": "bottle", "det_confidence": 0.91}
  ],
  "classifications": [
    {"detection_id": 0, "category": "plastic", "confidence": 0.92}
  ]
}
```

- **P1** fills `image` and `detections`. `bbox_xyxy` = `[x1, y1, x2, y2]` in pixels, measured from the top-left corner (this is what Ultralytics YOLO gives as `result.boxes.xyxy`). Each `id` must be unique within the frame.
- **P2** fills `classifications`. `detection_id` must match a detection `id`. `category` must be one of: `paper`, `cardboard`, `plastic`, `metal`, `glass`, `trash`.
- A detection with no classification, or with confidence below 0.5, goes to General Waste.
