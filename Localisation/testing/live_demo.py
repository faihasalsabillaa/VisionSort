r"""Live VisionSort demo with a webcam: P1 detects, P2 classifies, P3 sorts and draws the output screen.
Run in the testing (or final) folder:  py live_demo.py
                                       py live_demo.py --camera 1 --team week5
On a computer without the teammates folder, point it at any folder that holds P1's and P2's files, e.g.
P2's handoff folder (it has inference.py, models/, and copies of P1's p1_detector.py and best.pt):
                                       py live_demo.py --models "G:\My Drive\capstone_p2\handoff"
Keys in the window: q = quit, s = save a screenshot."""
import argparse
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from PIL import ImageDraw

from contracts import Classification, Detection, Frame
from localisation import localise
from pipeline import FLIP, P2Classifier, VisionSort, bgr_to_pil, iou, load_p2_weights
from simulation import render_image

LOCALISATION_DIR = Path(__file__).resolve().parent.parent
LIVE_IMGSZ = 640        # webcam frames are usually 640x480: enlarging them to P1's default 960 only costs time
KEEP_CONF = 0.4         # P1's detection threshold: an object already on screen stays while P1 is at least this sure
SHOW_CONF = 0.7         # ...but a new object only appears once P1 has been at least this sure (rule B's threshold)
APPEAR_FRAMES = 2       # analysed frames an object must be seen in before it appears
GRACE_FRAMES = 2        # analysed frames an object may be missed before it disappears
VOTES = 6               # P2's guesses (from the most recent frames) that vote on an object's material
RECHECK_EVERY = 5       # once P2 agrees with itself about an object, ask P2 again only every this many frames
SETTLED_SHARE = 0.75    # ...where "agrees" = all VOTES guesses in, and the winner has 75% of the support

# Collect mode (--collect): keys 1-6 save the biggest object on screen as a labelled photo for P2's retraining
COLLECT_DIR = LOCALISATION_DIR / "collected"
COLLECT_KEYS = {"1": "Plastic", "2": "Paper", "3": "Metal", "4": "Glass", "5": "Styrofoam", "6": "Contaminated waste"}
COLLECT_CONF = 0.25     # collect mode shows weaker detections too (shiny metal often gets low confidence)


@dataclass
class Track:
    """One object followed from frame to frame."""
    id: int
    box: list[float]
    best_conf: float                        # P1's highest confidence for this object so far
    hits: int = 1                           # analysed frames it was seen in
    misses: int = 0                         # analysed frames in a row it was not seen in
    shown: bool = False
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTES))   # (material, P2's confidence)
    since_check: int = 0                    # analysed frames since P2 last looked at this object

    def material(self) -> tuple[str, float]:
        """P2's guesses over the last frames, each weighted by its confidence: the material with the most
        support wins, with the average confidence of the guesses for it. One bad frame can't flip the label."""
        support = defaultdict(float)
        for material, confidence in self.votes:
            support[material] += confidence
        winner = max(support, key=support.get)
        confidences = [c for m, c in self.votes if m == winner]
        return winner, sum(confidences) / len(confidences)

    def settled(self) -> bool:
        """P2 has given its full say and mostly agrees with itself: no need to ask every frame."""
        if len(self.votes) < VOTES:
            return False
        support = defaultdict(float)
        for material, confidence in self.votes:
            support[material] += confidence
        return max(support.values()) >= SETTLED_SHARE * sum(support.values())


class Tracker:
    """Follows objects between analysed frames, so they don't flicker and their material is voted on.
    An object appears once it has been seen in `appear` frames and P1 was at least `show_conf` sure once;
    it then stays while P1 is at least `keep_conf` sure, and survives up to `grace` missed frames.
    A one-frame reflection never appears."""

    def __init__(self, appear: int = APPEAR_FRAMES, show_conf: float = SHOW_CONF, keep_conf: float = KEEP_CONF,
                 grace: int = GRACE_FRAMES, min_overlap: float = 0.3, recheck: int = RECHECK_EVERY):
        self.appear, self.show_conf, self.keep_conf = appear, show_conf, keep_conf
        self.grace, self.min_overlap, self.recheck = grace, min_overlap, recheck
        self.tracks: list[Track] = []
        self.next_id = 0

    def match(self, box) -> Track | None:
        """The existing track that overlaps this box most (at least min_overlap), if any."""
        best = max(self.tracks, key=lambda t: iou(box, t.box), default=None)
        return best if best is not None and iou(box, best.box) >= self.min_overlap else None

    def needs_material(self, box) -> bool:
        """Should P2 look at this box in this frame? Yes for new or undecided objects; for settled ones
        only every `recheck` frames. This saves most of P2's work while the same items stay in view."""
        track = self.match(box)
        return track is None or not track.settled() or track.since_check + 1 >= self.recheck

    def update(self, detections: list[dict]) -> list[Track]:
        """detections: dicts with box, det_conf, material and confidence from one analysed frame.
        material is None when P2 didn't look at that box this frame (see needs_material).
        Returns the tracks to show."""
        detections = [d for d in detections if d["det_conf"] >= self.keep_conf]
        # Pair detections with existing tracks, best overlap first
        pairs = sorted(((iou(d["box"], t.box), di, ti) for di, d in enumerate(detections)
                        for ti, t in enumerate(self.tracks)), reverse=True)
        used_d, used_t = set(), set()
        for overlap, di, ti in pairs:
            if overlap < self.min_overlap:
                break
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            track, d = self.tracks[ti], detections[di]
            track.box, track.hits, track.misses = d["box"], track.hits + 1, 0
            track.best_conf = max(track.best_conf, d["det_conf"])
            if d["material"] is None:
                track.since_check += 1
            else:
                track.votes.append((d["material"], d["confidence"]))
                track.since_check = 0
        for ti, track in enumerate(self.tracks):
            if ti not in used_t:
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.grace]
        for di, d in enumerate(detections):
            if di not in used_d and d["material"] is not None:     # something new
                track = Track(self.next_id, d["box"], d["det_conf"])
                track.votes.append((d["material"], d["confidence"]))
                self.tracks.append(track)
                self.next_id += 1
        for track in self.tracks:
            if not track.shown and track.hits >= self.appear and track.best_conf >= self.show_conf:
                track.shown = True
        return [t for t in self.tracks if t.shown]


def guide_box(width: int, height: int) -> list[float]:
    """Collect mode: the square in the middle of the camera image that is saved when P1 finds nothing."""
    side = 0.6 * min(width, height)
    return [(width - side) / 2, (height - side) / 2, (width + side) / 2, (height + side) / 2]


def save_crop(photo, frame, material: str, folder=COLLECT_DIR):
    """Collect mode: save the biggest object on screen, cut out of the camera image, into
    folder/<material>/ (one folder per class, the layout P2 needs for retraining).
    If P1 finds nothing (it often misses shiny metal), the middle square (guide_box) is saved instead,
    with "_centre" in the file name. Returns the saved path."""
    if frame is not None and frame.detections:
        area = lambda d: (d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1])
        box, kind = max(frame.detections, key=area).bbox_xyxy, ""
    else:
        box, kind = guide_box(photo.width, photo.height), "_centre"
    x1, y1, x2, y2 = (round(v) for v in box)
    out = folder / material
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{material.replace(' ', '_')}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000:06d}{kind}.jpg"
    photo.crop((max(0, x1), max(0, y1), min(photo.width, x2), min(photo.height, y2))).save(path, quality=95)
    return path


def tracks_to_screen(tracks: list[Track], width: int, height: int):
    """The shown tracks as a Frame plus P3's items (centre, zone and bin from the voted material)."""
    frame = Frame("live", width, height, None,
                  [Detection(t.id, t.box, "waste", t.best_conf) for t in tracks],
                  [Classification(t.id, *t.material()) for t in tracks])
    return frame, localise(frame)


class Analyser(threading.Thread):
    """Runs P1 -> P2 in the background on the newest camera frame and updates the tracker. The video stays
    smooth while the slower analysis catches up, and the window always shows the most recent results."""

    def __init__(self, visionsort: VisionSort, tracker: Tracker):
        super().__init__(daemon=True)
        self.visionsort = visionsort
        self.tracker = tracker
        self.lock = threading.Lock()        # the main loop and this thread share the variables below
        self.photo = None                   # newest camera frame, waiting to be analysed
        self.frame, self.items, self.rate = None, [], 0.0
        self.running = True

    def submit(self, photo):
        with self.lock:
            self.photo = photo              # older frames that weren't analysed yet are simply skipped

    def latest(self):
        with self.lock:
            return self.frame, self.items, self.rate

    def analyse(self, photo):
        """One camera frame: P1 finds the objects, P2 names only those that need it, the tracker follows
        them, and P3 works out centre, zone and bin. Returns (frame, items) to draw."""
        vs, tracker = self.visionsort, self.tracker
        detections = [d for d in vs.detect(photo, "live")["detections"] if d["confidence"] >= tracker.keep_conf]
        ask = [d for d in detections if tracker.needs_material(d["bbox_xyxy"])]
        answers = dict(zip(map(id, ask), vs.classify_many(vs.crops(photo, ask))))
        shown = tracker.update([{"box": d["bbox_xyxy"], "det_conf": d["confidence"],
                                 "material": answers[id(d)]["category"] if id(d) in answers else None,
                                 "confidence": answers[id(d)]["confidence"] if id(d) in answers else None}
                                for d in detections])
        return tracks_to_screen(shown, photo.width, photo.height)

    def run(self):
        last = time.time()
        while self.running:
            with self.lock:
                photo, self.photo = self.photo, None
            if photo is None:
                time.sleep(0.005)
                continue
            frame, items = self.analyse(photo)
            now = time.time()
            with self.lock:
                self.frame, self.items, self.rate = frame, items, 1 / max(now - last, 1e-6)
            last = now


def team_folders(version: str, models: str | None = None) -> tuple[Path, Path]:
    """Where P1's and P2's files are: one folder holding all of them (--models), or else the saved copy
    in Localisation/teammates/<version>/p1 and p2."""
    if models:
        return Path(models), Path(models)
    team = LOCALISATION_DIR / "teammates" / version
    return team / "p1", team / "p2"


def load_team(version: str, models: str | None = None, p2_weights: str | None = None):
    """P1's detector and P2's classifier (see team_folders). p2_weights: a fine-tuned version of P2's model
    made by finetune_p2.py, used instead of P2's own weights (P2's files stay unchanged)."""
    p1_dir, p2_dir = team_folders(version, models)
    needed = [p1_dir / "p1_detector.py", p1_dir / "best.pt", p2_dir / "inference.py",
              p2_dir / "models" / "resnet18_visionsort_best.pt"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        sys.exit("Can't find P1's and P2's files:\n  " + "\n  ".join(missing) +
                 '\nUse --models "folder with their files" (e.g. P2\'s handoff folder), or run get_teammates.py.')
    for folder in {p1_dir, p2_dir}:
        sys.path.insert(0, str(folder))
    sys.dont_write_bytecode = True
    import inference                        # P2 (loads the ResNet-18)
    import p1_detector                      # P1
    if p2_weights:
        if not Path(p2_weights).exists():
            sys.exit(f"Can't find the fine-tuned model {p2_weights}. Make it with: py finetune_p2.py")
        load_p2_weights(inference, p2_weights)
        print("Using the fine-tuned P2 model:", p2_weights)
    return p1_detector.Detector(p1_dir / "best.pt"), P2Classifier(inference, flip=FLIP)   # P2, in batches


def main():
    parser = argparse.ArgumentParser(description="Live VisionSort demo with a webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam number (0 = the built-in one)")
    parser.add_argument("--team", default="week5", help="saved version of P1's and P2's files (teammates folder)")
    parser.add_argument("--models", help="one folder with P1's and P2's files instead, e.g. P2's handoff folder")
    parser.add_argument("--conf", type=float, default=KEEP_CONF, help="P1's detection threshold (objects on screen stay above it)")
    parser.add_argument("--imgsz", type=int, default=LIVE_IMGSZ, help="size P1's detector works at (smaller = faster)")
    parser.add_argument("--appear", type=int, default=APPEAR_FRAMES, help="frames an object must be seen in before it appears")
    parser.add_argument("--grace", type=int, default=GRACE_FRAMES, help="frames an object may be missed before it disappears")
    parser.add_argument("--collect", action="store_true", help="collect mode: keys 1-6 save labelled photos for P2")
    parser.add_argument("--p2-weights", help="a fine-tuned P2 model from finetune_p2.py, e.g. ..\\finetuned\\p2_finetuned.pt")
    args = parser.parse_args()

    import cv2                              # only needed for the camera and the window
    import numpy as np

    print("Loading P1's detector and P2's classifier ...")
    detector, classify = load_team(args.team, args.models, args.p2_weights)
    if args.collect:                        # show weak detections at once: only boxes are needed, not sorting
        args.conf, args.appear = min(args.conf, COLLECT_CONF), 1
    detector.conf = args.conf
    if hasattr(detector, "imgsz"):          # P1's v1.1 detector
        detector.imgsz = args.imgsz
    analyser = Analyser(VisionSort(detector, classify),
                        Tracker(appear=args.appear, show_conf=args.conf if args.collect else SHOW_CONF,
                                keep_conf=args.conf, grace=args.grace))
    analyser.start()

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY      # opens faster on Windows
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        sys.exit(f"Can't open camera {args.camera}. Close other apps using it, or try --camera 1.")
    shots = LOCALISATION_DIR / "local_output" / "live"
    counts = {m: len(list((COLLECT_DIR / m).glob("*.jpg"))) for m in COLLECT_KEYS.values()}
    if args.collect:
        print("Collect mode: hold ONE item in view, then press 1 Plastic, 2 Paper, 3 Metal, 4 Glass,"
              " 5 Styrofoam, 6 Contaminated waste. Turn the item a little between presses.\n"
              "No box around the item? Hold it inside the green square: that square is saved instead.")
    print("Running. In the window: q = quit, s = save a screenshot.")

    last = time.time()
    while True:
        ok, frame_bgr = camera.read()
        if not ok:
            print("The camera stopped sending frames.")
            break
        photo = bgr_to_pil(frame_bgr)
        analyser.submit(photo)                                             # the background thread analyses it
        frame, items, rate = analyser.latest()                             # the newest finished analysis
        frame = frame or Frame("live", photo.width, photo.height, None, [], [])

        # The current camera image, with the tracked objects from the newest analysis on top
        shown_photo = photo
        if args.collect:                    # the green square that is saved when P1 finds nothing
            shown_photo = photo.copy()
            ImageDraw.Draw(shown_photo).rectangle(guide_box(photo.width, photo.height), outline=(59, 162, 114), width=3)
        screen = cv2.cvtColor(np.array(render_image(frame, items, photo=shown_photo)), cv2.COLOR_RGB2BGR)
        now = time.time()
        cv2.putText(screen, f"video {1 / max(now - last, 1e-6):.0f} fps | analysis {rate:.1f}/s", (20, 585),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1)
        last = now
        if args.collect:
            text = "  ".join(f"{k} {m.split()[0]}: {counts[m]}" for k, m in COLLECT_KEYS.items())
            cv2.putText(screen, text, (20, 562), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 110, 80), 1)
        cv2.imshow("VisionSort live", screen)

        key = cv2.waitKey(1) & 0xFF
        if args.collect and chr(key) in COLLECT_KEYS:
            material = COLLECT_KEYS[chr(key)]
            path = save_crop(photo, frame, material)
            counts[material] += 1
            print("Saved", path, "(no box: saved the green square)" if path.stem.endswith("_centre") else "")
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
