"""Copy P1's and P2's latest files from Google Drive into teammates/<version>/,
and say which files changed since the previous copy.
Run in the teammates folder:  py get_teammates.py week4"""
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

DRIVE = Path(r"G:\My Drive")
HERE = Path(__file__).resolve().parent

# Where each copy goes inside teammates/<version>/ -> where to look for it on Drive, best place first.
# P2 moved their deliverables into capstone_p2/handoff/ in Week 5; older weeks used the folder itself.
FILES = {
    "p1/p1_detector.py": [("capstone_p1", "handoff/p1_detector.py")],
    "p1/best.pt": [("capstone_p1", "handoff/best.pt")],
    "p1/split_ids.json": [("capstone_p1", "split_ids.json")],
    "p2/inference.py": [("capstone_p2", "handoff/inference.py"), ("capstone_p2", "inference.py")],
    # inference.py loads its model from a models folder next to itself, so keep that layout
    "p2/models/resnet18_visionsort_best.pt": [("capstone_p2", "handoff/models/resnet18_visionsort_best.pt"),
                                              ("capstone_p2", "models/resnet18_visionsort_best.pt")],
}
# Copied when they exist, for reference (not needed to run the pipeline)
OPTIONAL = {
    "p1/CHANGELOG.txt": [("capstone_p1", "handoff/CHANGELOG.txt")],
    "p2/p2_integration.py": [("capstone_p2", "handoff/p2_integration.py")],
    "p2/README.md": [("capstone_p2", "handoff/README.md")],
}


def find_drive_folder(name):
    # Folders shared with you show up in My Drive only as shortcut files (capstone_p1.lnk);
    # their real contents are in the hidden .shortcut-targets-by-id folder at the top of G:
    if (DRIVE / name).is_dir():
        return DRIVE / name
    for target in (DRIVE.parent / ".shortcut-targets-by-id").glob(f"*/{name}"):
        if target.is_dir():
            return target
    return DRIVE / name


def find_source(candidates):
    # The first place that has the file, or the best place (for the error message) if none has it
    paths = [find_drive_folder(folder) / inside for folder, inside in candidates]
    return next((p for p in paths if p.exists()), paths[0])


def why_not_found():
    # Work out the most likely reason, from the outside in: the drive, My Drive, the shared folders, the files
    targets = DRIVE.parent / ".shortcut-targets-by-id"
    if not DRIVE.parent.exists():
        return (f"There is no {DRIVE.parent} drive, so Google Drive for desktop doesn't seem to be running.\n"
                "Start Google Drive from the Start menu, wait until it has synced, and try again.")
    if not DRIVE.exists():
        return (f"{DRIVE.parent} exists, but has no '{DRIVE.name}' folder. The name depends on your language:\n"
                f"check it in File Explorer and change DRIVE at the top of this script.")
    if not targets.exists() or not any(targets.iterdir()):
        return ("Google Drive is running, but hasn't loaded the shared capstone folders yet.\n"
                "In File Explorer, open the capstone_p1 and capstone_p2 shortcuts in My Drive once, then try again.")
    return "The shared folders were found, but not these files: P1 or P2 may have moved or renamed them. Check with them."


def file_hash(path):
    # A fingerprint of the file's contents: two files with the same hash are identical
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latest_copy():
    # The most recent earlier copy, by the date in each folder's copied_from_drive.json
    copies = [(json.loads(r.read_text())["copied_at"], r.parent) for r in HERE.glob("*/copied_from_drive.json")]
    return max(copies)[1] if copies else None


if len(sys.argv) != 2:
    sys.exit("Say which version to save, e.g.:  py get_teammates.py week4")
version = sys.argv[1]
dest = HERE / version
if dest.exists():
    sys.exit(f"{dest} already exists. Older copies are never overwritten: pick a new name, e.g. {version}b")

plan = [(find_source(candidates), name) for name, candidates in FILES.items()]
missing = [str(src) for src, _ in plan if not src.exists()]
if missing:
    sys.exit("Nothing was copied. " + why_not_found() + "\n\nNot found:\n  " + "\n  ".join(missing))
plan += [(src, name) for src, name in ((find_source(c), n) for n, c in OPTIONAL.items()) if src.exists()]

previous = latest_copy()
record = {"version": version, "copied_at": datetime.now().isoformat(timespec="seconds"),
          "compared_with": previous.name if previous else None, "files": {}}
changed = []
for src, name in plan:
    target = dest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    fingerprint = file_hash(target)
    if previous is None:
        status = "first copy"
    elif not (previous / name).exists():
        status = f"NEW (not in {previous.name})"
        changed.append(name)
    elif file_hash(previous / name) == fingerprint:
        status = f"same as {previous.name}"
    else:
        status = f"CHANGED since {previous.name}"
        changed.append(name)
    info = src.stat()
    last_changed = datetime.fromtimestamp(info.st_mtime).isoformat(timespec="minutes")
    record["files"][name] = {"from": str(src), "size_mb": round(info.st_size / 1e6, 2),
                             "last_changed_on_drive": last_changed, "sha256": fingerprint, "status": status}
    shared_folder = next(part for part in src.parts if part.startswith("capstone_"))
    from_short = "/".join(src.parts[src.parts.index(shared_folder):])
    print(f"copied  {name:<40} {info.st_size / 1e6:>6.1f} MB   {status:<22} from {from_short} ({last_changed})")

(dest / "copied_from_drive.json").write_text(json.dumps(record, indent=2))
print()
if previous is None:
    print(f"Saved P1's and P2's files as '{version}'.")
elif changed:
    print(f"Saved as '{version}'. {len(changed)} of {len(plan)} files changed or new since {previous.name}: {', '.join(changed)}")
else:
    print(f"Saved as '{version}'. Nothing changed since {previous.name}: P1's and P2's files are identical.")
print("Check the dates above: if P1 or P2 updated something today but the date is older, Google Drive")
print("hasn't synced it yet. Then delete this folder, let Drive sync, and run the script again.")
print(f'To use them, set TEAM_VERSION = "{version}" in the local notebook.')
