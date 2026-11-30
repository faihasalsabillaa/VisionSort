# VisionSort — P3: Localisation & Simulation

VisionSort sorts waste from a photo in three steps:

```
 photo ──► P1: find objects ──► P2: name the material ──► P3: position + bin ──► output screen
           (YOLO26)              (ResNet-18)               (this folder)           + team JSON
```

**P3** takes P1's bounding boxes and P2's materials, works out where each object is in the photo (its centre and a zone in a 3×3 grid), decides which virtual bin it belongs in, and draws the output screen.

---

## Folder layout

```
Localisation\
├── WORKFLOW.md              how testing\ and final\ work together
├── testing\                 workshop: try changes and run the tests here
│   ├── bins.py, contracts.py, localisation.py, simulation.py, run_demo.py
│   ├── pipeline.py, live_demo.py
│   ├── test_localisation.py, test_bin_assignment.py, test_week4.py, test_pipeline.py, test_live_demo.py
│   ├── copy_to_final.py     runs every test; copies the code to final\ only if all pass
│   ├── sample_data\, experiments\, old_notebooks\, output\
├── final\                   tested product: this goes to Google Drive (capstone_p3) and GitHub
│   ├── bins.py, contracts.py, localisation.py, simulation.py, run_demo.py
│   ├── pipeline.py                          one shared pipeline: P1 -> P2 -> P3 for one photo
│   ├── live_demo.py                         live webcam demo
│   ├── sample_data\frame_001.json
│   ├── local\VisionSort_local.ipynb         pipeline + Part B evaluation on your computer (VS Code)
│   ├── colab\VisionSort_week3_final.ipynb   Week 3 pipeline in Google Colab
│   ├── colab\VisionSort_week4_final.ipynb   Week 4 pipeline + Part B in Colab, explained step by step
│   ├── evidence\                            screenshots and results for the report (per week)
│   └── README.md, PROGRESS.md
├── teammates\               saved copies of P1's and P2's files, one folder per week (not uploaded to GitHub)
│   ├── get_teammates.py     copies their 5 files from Google Drive and says what changed
│   └── week3\, week4\, ...
├── local_output\<version>\ results of the local notebook (screens, team JSON, partB\)
└── own_photos\              your own photos for the local notebook
```

## What each file does

| File | Role | Main parts |
|---|---|---|
| `contracts.py` | **Data shapes**, and reading data in | `Detection`, `Classification`, `Frame`, `LocalisedItem`; `load_frame()` (P3's JSON format); `frame_from_p1()` (P1's team format); clear errors for missing fields |
| `localisation.py` | **The maths**: box → centre → 0–1 position → zone; joins each detection with its classification | `bbox_centre()`, `normalise()`, `grid_cell()`, `zone_name()`, `localise()` |
| `bins.py` | **Sorting rules**: which bin accepts which material | `BINS`, `bin_for()`, `MIN_CONFIDENCE = 0.5` |
| `simulation.py` | **The output screen** | `render()`; `_fit()` (scales the photo without stretching); `_label_xy()` (label placement) |
| `run_demo.py` | Runs P3 alone on a JSON file (no models needed) | |
| `pipeline.py` | **The whole pipeline for one photo**, used by the notebooks, the live demo and the website | `VisionSort.run()`, `.save()`; `merge_duplicates()`; `display_items()` (which boxes to draw); `to_web()` (JSON for the website) |
| `live_demo.py` | **Live webcam demo** | `Analyser` (runs the AI in the background); `Steadier` (only shows boxes seen in 3 frames in a row) |

The notebooks connect everything:

```
VisionSort_local.ipynb / VisionSort_week3_final.ipynb
   ├── p1_detector.py   (P1, capstone_p1/handoff)   detect + crop
   ├── inference.py     (P2, capstone_p2)           classify each crop
   ├── contracts.py ──► localisation.py ──► bins.py
   └── simulation.py                                draw the screen
```

For each photo: P1 detects and crops each object → each crop is converted from BGR to RGB → P2 classifies it → `frame_from_p1()` reads the result → `localise()` finds each centre, zone and bin → the bin is written into the team JSON → `render()` draws the screen.

## Bins

| P2 material | Bin |
|---|---|
| Paper | Paper & Card |
| Plastic, Metal | Plastic & Metal |
| Glass | Glass |
| Styrofoam | Styrofoam |
| Contaminated waste | General Waste |

An object goes to **General Waste** if P2's confidence is below 0.5, if **P1's confidence is below 0.7** (rule B, Week 5: catches most false detections), if its category is unknown, or if P2 did not classify it. Capitals and extra spaces in category names don't matter.

---

## How to run

**P3 on its own** (needs Python 3.10+ and Pillow: `py -m pip install pillow`), in `testing\`:

```
py test_localisation.py        maths, bins, data reading                  -> All tests passed
py test_bin_assignment.py      7 hand-made objects                        -> 7/7 passed
py test_week4.py               Week 4 evaluation (121 checks)             -> Total: 121/121 passed
py test_pipeline.py            the shared pipeline, with stand-in models  -> All pipeline tests passed
py test_live_demo.py           the live demo's steadiness filter          -> All live demo tests passed
py run_demo.py                 sample data -> output\frame_001.png
py copy_to_final.py            all tests, then copy the code to final\
```

**Live webcam demo** (in `final\`): `py live_demo.py`. It uses the saved copy of P1's and P2's files in `teammates\week5`. In the window: `s` saves a screenshot to `local_output\live\`, `q` quits. Options: `--camera 1` (another camera), `--team week5`, `--imgsz 480` (faster), `--steady 2` (boxes appear sooner), `--conf 0.8` (fewer boxes). The bottom-left corner shows the video speed and how often the AI finishes a frame.

**Full pipeline on your computer (VS Code):** `final\local\VisionSort_local.ipynb`
1. Install Google Drive for desktop. `capstone_p1` and `capstone_p2` need shortcuts in My Drive.
2. Install the libraries once: `py -m pip install ultralytics kagglehub opencv-python ipykernel`
3. In VS Code, install the Jupyter extension, open the notebook, select your Python as the kernel, and click **Run All** (not F5).

The notebook uses a saved copy of P1's and P2's files (`TEAM_VERSION` in Cell 1, e.g. `"week4"`). Results are saved to `Localisation\local_output\<version>\`. Put your own photos in `Localisation\own_photos\`.

**When P1 and P2 send new work:** in `Localisation\teammates\`, run `py get_teammates.py week5`. It copies their 5 files from Google Drive, never overwrites an older copy, and says which files changed since the previous copy. Then set `TEAM_VERSION = "week5"`, click **Restart** and **Run All**.

**Part B (evaluation, Cells 8–14 locally / Steps 11–17 in Colab):** runs the pipeline on all 225 test photos and compares each object's bin with the correct bin from TACO's labels. The first run takes a few minutes and saves its results to `partB\predictions.json`; later runs load that file (`RECOMPUTE = True` runs the models again). Results: `summary.json`, `objects.csv` and `errors\` in `partB\`.

**Full pipeline in Google Colab:** upload `final\colab\VisionSort_week4_final.ipynb` to Colab and use **Runtime → Run all**. `capstone_p1`, `capstone_p2` and `capstone_p3` (with the 4 code files) must be in My Drive. Results go to `capstone_p3/week4_output/`. The Colab notebooks read P1's and P2's latest files straight from Drive.

### Settings
| Setting | Where | Default | Effect |
|---|---|---|---|
| `MIN_CONFIDENCE` | `bins.py` | 0.5 | P2 below this → General Waste |
| `MIN_DETECTION` | `bins.py` | 0.7 | P1 below this → General Waste (rule B), and the box isn't drawn on screen |
| `TILED` | local notebook, Cell 9 | `False` | Use P1's tiled detection for Part B (tested in Week 5: too many false detections) |
| `MAX_AREA` | notebook, Cell 3 (local) / Cell 5 (Colab) | 0.7 | P1 drops boxes covering more of the photo than this. P1's own default is 0.4 |
| `N_PHOTOS`, `SHOW_FIRST` | notebook | 10, [411, 821] | How many TACO test photos to run, and which to show first |
| `TEAM_VERSION` | local notebook, Cell 1 | `"week5"` | Which saved copy of P1's and P2's files to use; `None` = their latest files on Google Drive |
| `SETTINGS` | Part B | 3 settings | The detector settings compared in Part B (confidence must be ≥ 0.25) |
| `RECOMPUTE` | Part B | `False` | `True` runs the models on all test photos again instead of loading the saved results |

---

## Data formats

### P3's format (one JSON per image)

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

`bbox_xyxy` is `[x1, y1, x2, y2]` in pixels, measured from the top-left corner (Ultralytics YOLO's `result.boxes.xyxy`). Read with `load_frame(path)`.

### The team format (P1's schema v1.0)

Produced by P1's `p1_detector.py`. P2 fills in `category` and `category_confidence`, and P3 fills in `bin`:

```json
{
  "schema_version": "1.0", "image": "taco_1134", "image_size": [3264, 2448],
  "detections": [
    {"object_id": 0, "bbox_xyxy": [1180, 800, 1466, 1160], "center": [1323, 980], "confidence": 0.93,
     "category": "Plastic", "category_confidence": 1.0, "bin": "Plastic & Metal"}
  ]
}
```

Read with `frame_from_p1(result, image_path)`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `MISSING` for P1/P2 files in the local notebook | Folders shared with you appear in My Drive only as `.lnk` shortcuts. The notebook finds their real contents in `G:\.shortcut-targets-by-id` automatically. If it still fails, check that Google Drive for desktop is running and signed in |
| `NameError: name 'null' is not defined` | A notebook was run as a Python script (F5). Open it as a notebook and use **Run All** |
| `NameError` for `load_upright` or `show_result` | An older notebook is open. Use the notebooks in `final\local` or `final\colab` |
| Pylance warnings: `p1_detector` / `inference` could not be resolved | Harmless: those folders are added when the notebook runs |
| iPhone photo won't open | HEIC isn't supported: export it as JPEG |
| The notebook doesn't change after replacing the file | VS Code keeps the open notebook in memory: close the tab first, then replace the file, then reopen |
| Part B numbers identical to an earlier week | Check which versions are loaded: `p1_detector.SCHEMA_VERSION` and `detector.imgsz` (v1.1 has 960). Then rerun Cell 9 with `RECOMPUTE = True` |
| Live demo: `Can't open camera` | Close other apps using the camera, allow desktop apps in Windows camera privacy settings, or try `--camera 1` |
| `get_teammates.py`: "Nothing was copied" | The message says why: Google Drive not running, wrong folder name, shared folders not loaded yet, or a file moved by P1/P2 |
