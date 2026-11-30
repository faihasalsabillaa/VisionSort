"""Live VisionSort demo with a webcam: P1 detects, P2 classifies, P3 sorts and draws the output screen.
Run in the testing (or final) folder:  py live_demo.py
                                       py live_demo.py --camera 1 --team week5
Keys in the window: q = quit, s = save a screenshot."""
import argparse
import sys
import threading
import time
from pathlib import Path

from contracts import Frame
from pipeline import VisionSort, bgr_to_pil, display_items, iou
from simulation import render_image

LOCALISATION_DIR = Path(__file__).resolve().parent.parent
# Live, only boxes P1 is at least 70% sure about are drawn (lower ones go to General Waste under rule B anyway),
# so detecting at 0.7 gives the same screen while P2 has far fewer crops to classify.
DETECT_CONF = 0.7
LIVE_IMGSZ = 640        # webcam frames are usually 640x480: enlarging them to P1's default 960 only costs time
STEADY_FRAMES = 3       # a box is only drawn once it has been seen in this many analysed frames in a row


class Steadier:
    """Hides boxes that flicker. Reflections and noise come and go between frames, while real rubbish
    stays put, so an object is only shown once it has appeared in `frames` frames in a row."""

    def __init__(self, frames: int = STEADY_FRAMES, min_overlap: float = 0.3):
        self.frames = frames
        self.min_overlap = min_overlap
        self.tracks = []                    # (box, frames in a row) from the previous frame

    def update(self, boxes: list[list[float]]) -> list[int]:
        """boxes: the [x1, y1, x2, y2] boxes seen in this frame. Returns the indices of the steady ones."""
        new_tracks, steady = [], []
        for i, box in enumerate(boxes):
            best = max(self.tracks, key=lambda t: iou(box, t[0]), default=None)
            streak = best[1] + 1 if best and iou(box, best[0]) >= self.min_overlap else 1
            new_tracks.append((box, streak))
            if streak >= self.frames:
                steady.append(i)
        self.tracks = new_tracks
        return steady


class Analyser(threading.Thread):
    """Runs P1 -> P2 -> P3 in the background on the newest camera frame. The video stays smooth while the
    slower analysis catches up, and the window always shows the most recent results."""

    def __init__(self, visionsort: VisionSort, steadier: Steadier):
        super().__init__(daemon=True)
        self.visionsort = visionsort
        self.steadier = steadier
        self.lock = threading.Lock()        # the main loop and this thread share the variables below
        self.photo = None                   # newest camera frame, waiting to be analysed
        self.result, self.shown, self.rate = None, [], 0.0
        self.running = True

    def submit(self, photo):
        with self.lock:
            self.photo = photo              # older frames that weren't analysed yet are simply skipped

    def latest(self):
        with self.lock:
            return self.result, self.shown, self.rate

    def run(self):
        last = time.time()
        while self.running:
            with self.lock:
                photo, self.photo = self.photo, None
            if photo is None:
                time.sleep(0.005)
                continue
            result = self.visionsort.run(photo, "live")                     # P1 -> P2 -> P3
            confident = display_items(result)                              # only boxes P1 is sure about
            boxes = {d.id: d.bbox_xyxy for d in result.frame.detections}
            shown = [confident[k] for k in self.steadier.update([boxes[i.detection_id] for i in confident])]
            now = time.time()
            with self.lock:
                self.result, self.shown, self.rate = result, shown, 1 / max(now - last, 1e-6)
            last = now


def load_team(version: str):
    """P1's detector and P2's classifier from the saved copy in Localisation/teammates/<version>."""
    team = LOCALISATION_DIR / "teammates" / version
    for folder in (team / "p1", team / "p2"):
        if not folder.exists():
            sys.exit(f"{folder} not found. Run get_teammates.py first, or choose another --team.")
        sys.path.insert(0, str(folder))
    sys.dont_write_bytecode = True
    import inference                        # P2 (loads the ResNet-18)
    import p1_detector                      # P1
    return p1_detector.Detector(team / "p1" / "best.pt"), inference.predict_waste


def main():
    parser = argparse.ArgumentParser(description="Live VisionSort demo with a webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam number (0 = the built-in one)")
    parser.add_argument("--team", default="week5", help="saved version of P1's and P2's files")
    parser.add_argument("--conf", type=float, default=DETECT_CONF, help="P1's detection threshold")
    parser.add_argument("--imgsz", type=int, default=LIVE_IMGSZ, help="size P1's detector works at (smaller = faster)")
    parser.add_argument("--steady", type=int, default=STEADY_FRAMES, help="frames in a row before a box is shown")
    args = parser.parse_args()

    import cv2                              # only needed for the camera and the window
    import numpy as np

    print("Loading P1's detector and P2's classifier ...")
    detector, classify = load_team(args.team)
    detector.conf = args.conf
    if hasattr(detector, "imgsz"):          # P1's v1.1 detector
        detector.imgsz = args.imgsz
    analyser = Analyser(VisionSort(detector, classify), Steadier(args.steady))
    analyser.start()

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY      # opens faster on Windows
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        sys.exit(f"Can't open camera {args.camera}. Close other apps using it, or try --camera 1.")
    shots = LOCALISATION_DIR / "local_output" / "live"
    print("Running. In the window: q = quit, s = save a screenshot.")

    last = time.time()
    while True:
        ok, frame_bgr = camera.read()
        if not ok:
            print("The camera stopped sending frames.")
            break
        photo = bgr_to_pil(frame_bgr)
        analyser.submit(photo)                                             # the background thread analyses it
        result, shown, rate = analyser.latest()                            # the newest finished analysis
        frame = result.frame if result else Frame("live", photo.width, photo.height, None, [], [])

        # The current camera image, with the boxes from the newest analysis on top
        screen = cv2.cvtColor(np.array(render_image(frame, shown, photo=photo)), cv2.COLOR_RGB2BGR)
        now = time.time()
        cv2.putText(screen, f"video {1 / max(now - last, 1e-6):.0f} fps | analysis {rate:.1f}/s", (20, 585),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1)
        last = now
        cv2.imshow("VisionSort live", screen)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            shots.mkdir(parents=True, exist_ok=True)
            path = shots / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), screen)
            print("Saved", path)

    analyser.running = False
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
