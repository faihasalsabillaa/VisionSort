"""Run every test in this folder. Only if all of them pass, copy the code into ../final.
Run from the testing folder: py copy_to_final.py"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "final"
TESTS = ["test_localisation.py", "test_bin_assignment.py", "test_week4.py", "test_pipeline.py", "test_live_demo.py",
         "test_finetune.py"]
CODE = ["bins.py", "contracts.py", "localisation.py", "simulation.py", "run_demo.py", "pipeline.py", "live_demo.py",
        "app.py", "finetune_p2.py", ".streamlit/config.toml", "assets/logo.svg", "assets/icon.svg"]

for test in TESTS:
    print(f"Running {test} ...")
    result = subprocess.run([sys.executable, test], cwd=HERE, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-1500:], result.stderr[-1500:])
        sys.exit(f"\n{test} FAILED, so nothing was copied. Fix it here in testing/ first.")
    print("  passed")

copied, missing = [], []
for name in CODE:
    if not (HERE / name).exists():       # e.g. a website file that only exists in final/
        missing.append(name)
        continue
    new = (HERE / name).read_bytes()
    old = (FINAL / name).read_bytes() if (FINAL / name).exists() else None
    if new != old:                       # only copy files that actually changed
        (FINAL / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / name, FINAL / name)
        copied.append(name)

print("\nAll tests passed.")
print("Copied to final/:", ", ".join(copied) if copied else "nothing (final/ was already up to date)")
if missing:
    print("NOT copied, because testing/ doesn't have them:", ", ".join(missing))
