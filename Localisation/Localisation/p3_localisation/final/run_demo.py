"""Run P3 on one frame: python run_demo.py [input.json]"""
import os
import sys

from bins import BINS
from contracts import load_frame, save_items
from localisation import localise
from simulation import render

input_path = sys.argv[1] if len(sys.argv) > 1 else "sample_data/frame_001.json"
frame = load_frame(input_path)
items = localise(frame)

print(f"{'id':>3}  {'category':<10} {'conf':>5}  {'centre (px)':<14} {'centre (0-1)':<14} {'zone':<14} bin")
for i in items:
    px = f"({i.centre_px[0]:.0f}, {i.centre_px[1]:.0f})"
    norm = f"({i.centre_norm[0]:.2f}, {i.centre_norm[1]:.2f})"
    print(f"{i.detection_id:>3}  {i.category:<10} {i.confidence:>5.2f}  {px:<14} {norm:<14} {i.zone:<14} {BINS[i.bin_id]['label']}")

os.makedirs("output", exist_ok=True)
render(frame, items, f"output/{frame.frame_id}.png")
save_items(items, frame.frame_id, f"output/{frame.frame_id}_p3.json")
print(f"\nSaved output/{frame.frame_id}.png and output/{frame.frame_id}_p3.json")
