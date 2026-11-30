r"""VisionSort website (Streamlit): Home, live Scan, Upload and Stats, in the style of the Figma design.
It uses the same code as the rest of the project: pipeline.py (P1 -> P2 -> P3 for one photo) and
live_demo.py (the tracker and the background analyser for the webcam).

Install once:   py -m pip install streamlit
Run (in the testing or final folder):
                py -m streamlit run app.py
On a computer without the teammates folder, point it at P2's handoff folder:
                py -m streamlit run app.py -- --models "G:\My Drive\capstone_p2\handoff"
With a fine-tuned P2 model (finetune_p2.py):
                py -m streamlit run app.py -- --p2-weights ..\finetuned\p2_finetuned.pt
The website opens in your browser at http://localhost:8501."""
import argparse
import html
import sys
import time
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from bins import BINS, MIN_CONFIDENCE, MIN_DETECTION
from live_demo import KEEP_CONF, LIVE_IMGSZ, LOCALISATION_DIR, Analyser, Tracker, load_team
from pipeline import VisionSort, bgr_to_pil, display_items

HERE = Path(__file__).resolve().parent
UPLOAD_CONF = 0.25      # uploads: catch wide, then rule B filters (the best setup in Week 5 Part B)
LIVE_WIDTH = 800        # the live video is shrunk to this width before it's sent to the browser (smoother)

# Week 5 Part B results for the Stats page. Fill these in from partB/summary.json, e.g. "84%".
# None shows "—".
TEST_RESULTS = {
    "Items found": None,
    "Put in the right bin": None,
    "False detections": None,
    "Contaminations": None,
}


def hex_colour(bin_id):
    return "#%02x%02x%02x" % BINS[bin_id]["colour"]


# ---------------------------------------------------------------- settings and models

def command_line():
    """Options after `--` on the command line: --models and --team (the same as live_demo.py)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=None)
    parser.add_argument("--team", default="week5")
    parser.add_argument("--p2-weights", default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


@st.cache_resource(show_spinner="Loading P1's detector and P2's classifier ...")
def get_models(team: str, models: str | None, p2_weights: str | None = None):
    """P1's detector and P2's classifier, loaded once and shared by every page.
    Returns (detector, classify, None) or (None, None, error message)."""
    try:
        detector, classify = load_team(team, models, p2_weights)
    except SystemExit as e:            # load_team lists the missing files and stops
        return None, None, str(e)
    detector.vs_default_imgsz = getattr(detector, "imgsz", None)    # uploads use P1's own size, live uses 640
    return detector, classify, None


def models_or_warning():
    args = command_line()
    detector, classify, error = get_models(args.team, args.models, args.p2_weights)
    if error:
        st.error(error)
        st.info('Start the website with the folder that has P1\'s and P2\'s files:\n\n'
                '`py -m streamlit run app.py -- --models "G:\\My Drive\\capstone_p2\\handoff"`')
    return detector, classify


# ---------------------------------------------------------------- what the session remembers

def records() -> dict:
    """Every sorted item in this browser session: key -> {"bin", "confidence", "not_sure"}.
    The Stats page counts these."""
    return st.session_state.setdefault("records", {})


def add_record(key, item):
    if key not in records():
        records()[key] = {"bin": item.bin_id, "confidence": item.confidence,
                          "not_sure": item.confidence < MIN_CONFIDENCE}


# ---------------------------------------------------------------- drawing

def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_items(photo: Image.Image, frame, items, max_width: int | None = None) -> Image.Image:
    """The photo with a rounded box, a centre dot and a label for each item, in its bin's colour.
    max_width shrinks the picture first: less to draw and much less to send to the browser."""
    shrink = min(1.0, max_width / photo.width) if max_width else 1.0
    image = photo.convert("RGB")
    image = image.resize((round(photo.width * shrink), round(photo.height * shrink))) if shrink < 1 else image.copy()
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    scale = max(image.width, image.height) / 900
    width, font = max(2, round(3 * scale)), _font(max(12, round(16 * scale)))
    boxes = {d.id: [v * shrink for v in d.bbox_xyxy] for d in frame.detections} if frame else {}
    for item in items:
        x1, y1, x2, y2 = boxes[item.detection_id]
        colour = BINS[item.bin_id]["colour"]
        draw.rounded_rectangle((x1, y1, x2, y2), radius=round(10 * scale), fill=colour + (36,),
                               outline=colour + (255,), width=width)
        cx, cy, r = item.centre_px[0] * shrink, item.centre_px[1] * shrink, max(4, round(5 * scale))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255), outline=colour + (255,), width=width)
        label = f"{item.category.capitalize()} · {item.confidence:.0%}"
        tx1, ty1, tx2, ty2 = draw.textbbox((0, 0), label, font=font)
        pad = round(7 * scale)
        w, h = tx2 - tx1 + 2 * pad, ty2 - ty1 + 2 * pad
        lx, ly = x1, y1 - h - round(6 * scale)
        if ly < 0:
            ly = y1 + round(6 * scale)
        draw.rounded_rectangle((lx, ly, lx + w, ly + h), radius=h // 2, fill=colour + (255,))
        text_colour = (16, 35, 27) if item.bin_id == "recycle" else (255, 255, 255)
        draw.text((lx + pad - tx1, ly + pad - ty1), label, font=font, fill=text_colour + (255,))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


# ---------------------------------------------------------------- HTML pieces

CSS = """
<style>
.block-container { padding-top: 4.5rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.02em; color: #10231B; }
.vs-eyebrow { display:inline-flex; align-items:center; gap:8px; background:#E6F4EC; color:#1F6F50;
  border-radius:999px; padding:6px 14px; font-size:14px; font-weight:500; }
.vs-eyebrow i { width:8px; height:8px; border-radius:50%; background:#3BA272; display:inline-block; }
.vs-display { font-size:56px; line-height:1.08; font-weight:700; letter-spacing:-0.03em; margin:22px 0 18px; color:#10231B; }
.vs-display span { color:#1F6F50; }
.vs-lead { font-size:18px; line-height:1.55; color:#5B6B63; max-width:520px; }
.vs-muted { color:#5B6B63; }
.vs-facts { display:flex; gap:28px; margin-top:8px; color:#5B6B63; }
.vs-facts b { color:#10231B; font-size:18px; margin-right:4px; }
.vs-card { background:#FFFFFF; border:1px solid #DCE7E0; border-radius:20px; padding:24px;
  box-shadow:0 4px 16px rgba(18,55,42,0.06); }
.vs-step-n { width:36px; height:36px; border-radius:10px; background:#E6F4EC; color:#1F6F50;
  display:flex; align-items:center; justify-content:center; font-weight:600; margin-bottom:12px; }
.vs-step h4 { margin:0 0 6px; font-size:18px; color:#10231B; }
.vs-step p { margin:0; color:#5B6B63; font-size:15px; line-height:1.5; }
.vs-label { font-size:12px; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; color:#1F6F50; }
.vs-cam { position:relative; height:330px; border-radius:16px; overflow:hidden;
  background:linear-gradient(#0F2A20 55%, #13392B 55%); }
.vs-cam .zone { position:absolute; background:rgba(255,255,255,0.10); }
.vs-cam .box { position:absolute; border:2.5px solid; border-radius:12px; }
.vs-cam .pill { position:absolute; top:-30px; left:-2px; padding:4px 10px; border-radius:999px;
  font-size:12px; font-weight:500; white-space:nowrap; }
.vs-cam .dot { position:absolute; left:50%; top:50%; width:10px; height:10px; margin:-5px; border-radius:50%;
  background:#fff; border:2.5px solid; box-sizing:border-box; }
.vs-legend { display:flex; justify-content:space-between; margin-top:12px; font-size:12px; color:#5B6B63; }
.vs-legend i { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.vs-bin { display:flex; align-items:center; gap:14px; padding:12px 16px; border:1px solid #DCE7E0;
  border-radius:14px; background:#fff; margin-bottom:10px; }
.vs-bin.active { background:#E6F4EC; border:1.5px solid #3BA272; }
.vs-bin .sw { width:6px; height:38px; border-radius:3px; }
.vs-bin .txt { flex:1; }
.vs-bin .name { font-weight:600; font-size:16px; color:#10231B; }
.vs-bin .items { font-size:12px; color:#5B6B63; }
.vs-bin .count { min-width:28px; text-align:center; padding:3px 10px; border-radius:999px;
  background:#F4FAF6; color:#5B6B63; font-size:14px; font-weight:500; }
.vs-bin.active .count { background:#1F6F50; color:#fff; }
.vs-row { display:flex; align-items:center; gap:12px; padding:12px 14px; border-radius:12px;
  background:#F4FAF6; margin-bottom:8px; }
.vs-row i { width:10px; height:10px; border-radius:50%; display:inline-block; }
.vs-row .txt { flex:1; }
.vs-row .t1 { font-weight:500; font-size:14px; color:#10231B; }
.vs-row .t2 { font-size:12px; color:#5B6B63; }
.vs-row .c { font-size:12px; color:#1F6F50; font-weight:500; }
.vs-stat .l { font-size:14px; color:#5B6B63; font-weight:500; }
.vs-stat .v { font-size:36px; font-weight:700; color:#10231B; letter-spacing:-0.02em; }
.vs-stat .n { font-size:12px; color:#3BA272; font-weight:500; }
.vs-bar { margin-bottom:16px; }
.vs-bar .top { display:flex; justify-content:space-between; font-size:14px; font-weight:500; margin-bottom:6px; }
.vs-bar .track { height:10px; border-radius:999px; background:#F4FAF6; overflow:hidden; }
.vs-bar .fill { height:10px; border-radius:999px; }
.vs-result { display:flex; justify-content:space-between; padding:10px 0; border-top:1px solid #DCE7E0; }
.vs-result b { color:#1F6F50; font-weight:500; }
.vs-empty { height:420px; border-radius:16px; background:#0F2A20; color:#9DB8AC; display:flex;
  align-items:center; justify-content:center; font-size:15px; }
.stButton button { border-radius:999px; padding:0.55rem 1.2rem; }
</style>
"""


def html_block(content: str, target=None):
    """Show raw HTML (one line, so Markdown doesn't turn indented lines into code)."""
    (target or st).markdown(content.replace("\n", ""), unsafe_allow_html=True)


def bins_panel_html(items, title="Bins") -> str:
    """The five bins with what's in them. The bin of the newest item is highlighted."""
    in_bin = {b: [] for b in BINS}
    for item in items:
        in_bin[item.bin_id].append(f"{item.category.capitalize()} · {item.zone}")
    newest = items[-1].bin_id if items else None
    rows = []
    for bin_id, info in BINS.items():
        names = in_bin[bin_id]
        text = html.escape(", ".join(names) if names else "Nothing yet")
        rows.append(f'<div class="vs-bin{" active" if bin_id == newest else ""}">'
                    f'<div class="sw" style="background:{hex_colour(bin_id)}"></div>'
                    f'<div class="txt"><div class="name">{info["label"]}</div><div class="items">{text}</div></div>'
                    f'<div class="count">{len(names)}</div></div>')
    return (f'<div class="vs-card"><div style="display:flex;justify-content:space-between;align-items:center;'
            f'margin-bottom:14px"><span style="font-size:22px;font-weight:600">{title}</span>'
            f'<span class="vs-muted" style="font-size:12px">Newest item lights up</span></div>{"".join(rows)}</div>')


# ---------------------------------------------------------------- pages

def home_page():
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        html_block('<div class="vs-eyebrow"><i></i>AI waste sorting, live from your camera</div>'
                   '<div class="vs-display">Sort smarter.<br><span>Recycle right.</span></div>'
                   '<p class="vs-lead">Point your camera at your rubbish. VisionSort finds each item, recognises '
                   'the material and tells you exactly which bin it belongs in.</p>')
        b1, b2 = st.columns(2, width=380)
        if b1.button("Start scanning", type="primary", icon=":material/photo_camera:", width="content"):
            st.switch_page(PAGES["scan"])
        if b2.button("Upload a photo", icon=":material/upload:", width="content"):
            st.switch_page(PAGES["upload"])
        html_block('<div class="vs-facts"><span><b>6</b>materials</span><span><b>5</b>bins</span>'
                   '<span><b>Live</b>on any webcam</span></div>')
    with right:
        demo = [(12, 30, 20, 50, "recycle", "Plastic · 92%"), (42, 42, 26, 32, "paper", "Paper · 88%"),
                (77, 30, 14, 50, "glass", "Glass · 81%")]          # left, top, width, height in %
        boxes = "".join(
            f'<div class="box" style="left:{x}%;top:{y}%;width:{w}%;height:{h}%;border-color:{hex_colour(b)};'
            f'background:{hex_colour(b)}24"><div class="pill" style="background:{hex_colour(b)};'
            f'color:{"#10231B" if b == "recycle" else "#fff"}">{label}</div>'
            f'<div class="dot" style="border-color:{hex_colour(b)}"></div></div>'
            for x, y, w, h, b, label in demo)
        zones = ('<div class="zone" style="left:33.3%;top:0;width:1px;height:100%"></div>'
                 '<div class="zone" style="left:66.6%;top:0;width:1px;height:100%"></div>'
                 '<div class="zone" style="top:33.3%;left:0;height:1px;width:100%"></div>'
                 '<div class="zone" style="top:66.6%;left:0;height:1px;width:100%"></div>')
        legend = "".join(f'<span><i style="background:{hex_colour(b)}"></i>{i["label"]}</span>' for b, i in BINS.items())
        html_block(f'<div class="vs-card" style="padding:14px"><div class="vs-cam">{zones}{boxes}</div>'
                   f'<div class="vs-legend">{legend}</div></div>')

    st.write("")
    html_block('<div class="vs-label" style="margin:24px 0 12px">How it works</div>')
    steps = [("1", "Find", "The camera spots every piece of rubbish in view, even several at once."),
             ("2", "Recognise", "Each item is identified as paper, plastic, metal, glass, styrofoam or general waste."),
             ("3", "Sort", "VisionSort shows where the item is and lights up the bin it belongs in.")]
    for column, (n, title, body) in zip(st.columns(3), steps):
        with column:
            html_block(f'<div class="vs-card vs-step"><div class="vs-step-n">{n}</div><h4>{title}</h4><p>{body}</p></div>')


def stop_camera():
    live = st.session_state.pop("live", None)
    if live:
        live["analyser"].running = False
        live["camera"].release()


def scan_page():
    import cv2                                          # only needed for the webcam

    st.title("Live scan")
    st.markdown('<p class="vs-muted">Hold items in front of the camera, one or several at a time.</p>',
                unsafe_allow_html=True)
    left, right = st.columns([2.3, 1], gap="large")
    with left:
        c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        on = c1.toggle("Camera on", key="camera_on")
        camera_index = c2.number_input("Camera number", 0, 5, 0, key="camera_index",
                                       help="0 = the built-in webcam. Try 1 for a USB camera.")
        if c3.button("Save screenshot", icon=":material/photo:"):
            if "last_screen" not in st.session_state:
                st.toast("Nothing to save yet: turn the camera on first.")
            else:
                folder = LOCALISATION_DIR / "local_output" / "live"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"website_{time.strftime('%Y%m%d_%H%M%S')}.png"
                st.session_state["last_screen"].save(path)
                st.toast(f"Saved {path.name} in local_output/live")
        view, status = st.empty(), st.empty()
    with right:
        panel = st.empty()
        html_block(bins_panel_html(st.session_state.get("last_items", [])), panel)

    if not on:
        stop_camera()
        if "last_screen" in st.session_state:
            view.image(st.session_state["last_screen"], width="stretch")
            status.caption("Paused. Turn the camera on to continue.")
        else:
            html_block('<div class="vs-empty">Turn the camera on to start scanning</div>', view)
        return

    detector, classify = models_or_warning()
    if detector is None:
        return
    live = st.session_state.get("live")
    if live is None or live["index"] != camera_index:  # start (or switch) the camera
        stop_camera()
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        camera = cv2.VideoCapture(int(camera_index), backend)
        if not camera.isOpened():
            st.error(f"Can't open camera {camera_index}. Close other apps using it, or try another number.")
            return
        detector.conf = KEEP_CONF
        if hasattr(detector, "imgsz"):
            detector.imgsz = LIVE_IMGSZ
        analyser = Analyser(VisionSort(detector, classify), Tracker(keep_conf=KEEP_CONF))
        analyser.start()
        run = st.session_state.get("live_runs", 0) + 1
        st.session_state["live_runs"] = run
        live = st.session_state["live"] = {"camera": camera, "analyser": analyser, "index": camera_index, "run": run}

    # Show the camera with the newest results. Streamlit stops this loop by itself whenever the page reruns
    # (a click on any button), and the camera stays open in session_state for the next run.
    shown_key = None
    while True:
        ok, frame_bgr = live["camera"].read()
        if not ok:
            st.error("The camera stopped sending frames.")
            stop_camera()
            return
        photo = bgr_to_pil(frame_bgr)
        live["analyser"].submit(photo)
        frame, items, rate = live["analyser"].latest()
        screen = draw_items(photo, frame, items if frame else [], max_width=LIVE_WIDTH)
        view.image(screen, width="stretch", output_format="JPEG")       # JPEG: about 10x smaller than PNG
        st.session_state["last_screen"] = screen
        key = tuple((i.detection_id, i.bin_id) for i in items)
        if key != shown_key:                             # redraw the bins only when something changed
            html_block(bins_panel_html(items), panel)
            for item in items:
                add_record(("live", live["run"], item.detection_id), item)
            st.session_state["last_items"] = items
            shown_key = key
        status.caption(f"● Live · {len(items)} item(s) in view · grid zones from P3 · AI {rate:.1f} frames/s")
        time.sleep(0.03)


def upload_page():
    st.title("Upload a photo")
    st.markdown('<p class="vs-muted">No camera? Drop in a photo and VisionSort sorts everything in it.</p>',
                unsafe_allow_html=True)
    file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if file is None:
        return
    detector, classify = models_or_warning()
    if detector is None:
        return

    cache = st.session_state.setdefault("uploads", {})
    if file.file_id not in cache:                       # run the models once per uploaded file
        photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        detector.conf = UPLOAD_CONF
        if hasattr(detector, "imgsz"):
            detector.imgsz = detector.vs_default_imgsz
        with st.spinner("Finding and sorting the items ..."):
            result = VisionSort(detector, classify).run(photo, "upload")
        cache[file.file_id] = result
    result = cache[file.file_id]
    items = display_items(result)                       # rule B: only boxes P1 is at least 70% sure about

    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.image(draw_items(result.photo, result.frame, items), width="stretch")
    with right:
        st.subheader(f"{len(items)} item(s) found")
        if not items:
            st.info("No rubbish found. Try a closer photo with a plain background.")
        for item in items:
            key = (file.file_id, item.detection_id)
            add_record(key, item)
            record = records()[key]
            not_sure = item.confidence < MIN_CONFIDENCE
            confidence = f"{item.confidence:.0%}" + (" · not sure" if not_sure else "")
            html_block(f'<div class="vs-row"><i style="background:{hex_colour(record["bin"])}"></i>'
                       f'<div class="txt"><div class="t1">{html.escape(item.category.capitalize())} → '
                       f'{BINS[record["bin"]]["label"]}</div><div class="t2">Zone: {item.zone}</div></div>'
                       f'<div class="c">{confidence}</div></div>')
            if not_sure:                                # the "Not sure" card: let the person decide
                labels = {info["label"]: b for b, info in BINS.items()}
                options = list(labels)
                choice = st.selectbox(f"Not sure about item {item.detection_id + 1}. Which bin should it go in?",
                                      options, index=options.index(BINS[record["bin"]]["label"]),
                                      key=f"choice_{file.file_id}_{item.detection_id}")
                if choice and labels[choice] != record["bin"]:
                    record["bin"] = labels[choice]
                    st.rerun()


def stats_page():
    st.title("Your impact")
    st.markdown('<p class="vs-muted">Everything sorted in this session, and how well VisionSort works.</p>',
                unsafe_allow_html=True)
    rows = list(records().values())
    counts = Counter(r["bin"] for r in rows)
    recycled = sum(n for b, n in counts.items() if b != "general")
    average = sum(r["confidence"] for r in rows) / len(rows) if rows else 0
    tiles = [("Items sorted", len(rows), "this session"),
             ("Recycled", recycled, f"{recycled / len(rows):.0%} of all items" if rows else "nothing yet"),
             ("Not sure", sum(r["not_sure"] for r in rows), "AI below 50% sure"),
             ("Average confidence", f"{average:.0%}" if rows else "—", "across all items")]
    for column, (label, value, note) in zip(st.columns(4), tiles):
        with column:
            html_block(f'<div class="vs-card vs-stat"><div class="l">{label}</div><div class="v">{value}</div>'
                       f'<div class="n">{note}</div></div>')
    st.write("")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        top = max(counts.values(), default=0) or 1
        bars = "".join(f'<div class="vs-bar"><div class="top"><span>{info["label"]}</span>'
                       f'<span class="vs-muted">{counts[b]}</span></div><div class="track"><div class="fill" '
                       f'style="width:{100 * counts[b] / top:.0f}%;background:{hex_colour(b)}"></div></div></div>'
                       for b, info in BINS.items())
        html_block(f'<div class="vs-card"><h3 style="margin:0 0 18px;font-size:18px">Items per bin</h3>{bars}</div>')
    with right:
        results = "".join(f'<div class="vs-result"><span>{name}</span><b>{value or "—"}</b></div>'
                          for name, value in TEST_RESULTS.items())
        html_block(f'<div class="vs-card"><h3 style="margin:0 0 6px;font-size:18px">How well VisionSort works</h3>'
                   f'<p class="vs-muted" style="font-size:15px">Tested on 225 photos the AI had never seen.</p>'
                   f'{results}</div>')
    if rows and st.button("Reset session", icon=":material/restart_alt:"):
        records().clear()
        st.rerun()


# ---------------------------------------------------------------- the app

st.set_page_config(page_title="VisionSort", page_icon=str(HERE / "assets" / "icon.svg"), layout="wide")
st.logo(str(HERE / "assets" / "logo.svg"), size="large")
html_block(CSS)
PAGES = {
    "home": st.Page(home_page, title="Home", icon=":material/home:", default=True),
    "scan": st.Page(scan_page, title="Scan", icon=":material/photo_camera:", url_path="scan"),
    "upload": st.Page(upload_page, title="Upload", icon=":material/upload:", url_path="upload"),
    "stats": st.Page(stats_page, title="Stats", icon=":material/bar_chart:", url_path="stats"),
}
page = st.navigation(list(PAGES.values()), position="top")
if page is not PAGES["scan"]:
    stop_camera()                                       # leaving the Scan page frees the webcam
page.run()
