r"""Fine-tune P2's classifier on photos from our own demo setup (collected with: py live_demo.py --collect).

It starts from P2's trained ResNet-18, so it keeps what P2's model already learned, and trains it a little
further on Localisation\collected\<material>\*.jpg. P2's files are never changed: the result is saved as a
separate file, finetuned\p2_finetuned.pt. At the end it compares P2's original model with the fine-tuned one
on photos that were NOT used for training.

Run in the testing (or final) folder:   py finetune_p2.py
Options:  --epochs 8   --team week5   --models "folder with P2's files"   --test "folder of held-out photos"
          --light normal   (only small lighting changes during training; the default "strong" also fakes dark,
                            bright, warm, cold, blurry, grainy and shadowed versions of every photo)
Then try it:   py live_demo.py --p2-weights ..\finetuned\p2_finetuned.pt

Photos for checking: by default the LAST 20% of each material's photos (by the time in their file names) are
kept aside. Photograph a few items you never trained on at the end, or put them in their own folder (same
layout, one folder per material) and pass it with --test. Photos of the same item in training and checking
make the result look better than it really is."""
import argparse
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from live_demo import LOCALISATION_DIR, team_folders

DATA_DIR = LOCALISATION_DIR / "collected"
OUT_PATH = LOCALISATION_DIR / "finetuned" / "p2_finetuned.pt"
CHECK_SHARE = 0.2       # share of each material's photos (the most recent ones) kept aside for checking


def load_p2(version: str = "week5", models: str | None = None):
    """P2's inference module (it loads their ResNet-18), from the teammates folder or --models."""
    _, p2_dir = team_folders(version, models)
    if not (p2_dir / "inference.py").exists():
        sys.exit(f"Can't find P2's inference.py in {p2_dir}. Use --models \"folder with P2's files\".")
    sys.path.insert(0, str(p2_dir))
    sys.dont_write_bytecode = True
    import inference
    missing = [n for n in ("model", "inference_transform", "device", "class_names") if not hasattr(inference, n)]
    if missing:
        sys.exit(f"P2's inference.py doesn't have {', '.join(missing)}, so it can't be fine-tuned from here.")
    return inference


def find_photos(folder: Path, class_names: list[str]) -> dict[str, list[Path]]:
    """Photos per class, oldest first (collect mode puts the time in each file name).
    Folder names must match P2's classes (capitals don't matter)."""
    by_lower = {name.lower(): name for name in class_names}
    photos = {}
    for sub in sorted(p for p in Path(folder).iterdir() if p.is_dir()) if Path(folder).exists() else []:
        name = by_lower.get(sub.name.lower())
        files = sorted(f for f in sub.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if name is None:
            print(f"  skipped folder '{sub.name}': not one of P2's classes {class_names}")
        elif files:
            photos[name] = files
    return photos


def split(photos: dict[str, list[Path]], share: float = CHECK_SHARE):
    """Training and checking photos: the most recent `share` of each class is kept aside for checking."""
    train, check = [], []
    for name, files in photos.items():
        n_check = max(1, round(len(files) * share)) if len(files) >= 5 else 0
        train += [(f, name) for f in files[:len(files) - n_check]]
        check += [(f, name) for f in files[len(files) - n_check:]]
    return train, check


# ---------------------------------------------------------------- fake lighting for training

def add_noise(image: Image.Image) -> Image.Image:
    """Grainy picture, like a webcam in a dark room."""
    pixels = np.asarray(image, dtype=np.float32)
    pixels += np.random.normal(0, random.uniform(4, 14), pixels.shape)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def add_shadow(image: Image.Image) -> Image.Image:
    """One side darker than the other, like light coming from a window or a lamp beside the table."""
    pixels = np.asarray(image, dtype=np.float32)
    h, w = pixels.shape[:2]
    darkest = random.uniform(0.35, 0.8)
    ramp = np.linspace(darkest, 1.0, w if random.random() < 0.5 else h)
    if random.random() < 0.5:
        ramp = ramp[::-1]
    shade = ramp[None, :, None] if len(ramp) == w else ramp[:, None, None]
    return Image.fromarray(np.clip(pixels * shade, 0, 255).astype(np.uint8))


def training_augment(light: str = "strong"):
    """Random changes to each training photo, so the model learns that the material stays the same
    whatever the lighting. "normal" = small changes only; "strong" = also very dark/bright rooms,
    warm (yellow lamp) and cold (daylight/LED) light, blur, camera noise and shadows."""
    import torchvision.transforms as T
    if light == "normal":
        return T.Compose([T.RandomHorizontalFlip(), T.ColorJitter(0.25, 0.25, 0.2), T.RandomRotation(12)])
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomRotation(12),
        T.ColorJitter(brightness=(0.35, 1.6), contrast=(0.5, 1.5), saturation=(0.5, 1.5), hue=0.06),
        T.RandomApply([T.Lambda(add_shadow)], p=0.3),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        T.RandomApply([T.Lambda(add_noise)], p=0.3),
    ])


# ---------------------------------------------------------------- training and checking

def accuracy(model, inference, samples) -> tuple[float, dict]:
    """Share of photos the model gets right, overall and per class."""
    import torch
    model.eval()
    right, per_class = 0, {}
    with torch.no_grad():
        for start in range(0, len(samples), 32):
            chunk = samples[start:start + 32]
            x = torch.stack([inference.inference_transform(Image.open(f).convert("RGB")) for f, _ in chunk])
            guesses = model(x.to(inference.device)).argmax(dim=1).cpu().tolist()
            for (_, name), g in zip(chunk, guesses):
                ok = inference.class_names[g] == name
                right += ok
                hits, total = per_class.get(name, (0, 0))
                per_class[name] = (hits + ok, total + 1)
    return (right / len(samples) if samples else 0.0), per_class


def finetune(inference, train, check, epochs: int = 8, lr: float = 1e-4, batch_size: int = 16, seed: int = 0,
             light: str = "strong"):
    """Train a copy of P2's model further on `train`. Returns the copy from the epoch that did best on `check`
    (or the last epoch when there are no checking photos)."""
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    augment = training_augment(light)                       # random lighting etc., then P2's own preprocessing
    to_input = lambda f: inference.inference_transform(augment(Image.open(f).convert("RGB")))
    index = {name: i for i, name in enumerate(inference.class_names)}

    model = copy.deepcopy(inference.model).to(inference.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best, best_acc = copy.deepcopy(model.state_dict()), -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        order = train[:]
        random.shuffle(order)
        total = 0.0
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            x = torch.stack([to_input(f) for f, _ in chunk]).to(inference.device)
            y = torch.tensor([index[name] for _, name in chunk], device=inference.device)
            optimiser.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(chunk)
        acc, _ = accuracy(model, inference, check) if check else (0.0, {})
        print(f"  epoch {epoch}/{epochs}: training loss {total / len(order):.3f}"
              + (f" | right on checking photos {acc:.0%}" if check else ""))
        if not check or acc > best_acc:
            best, best_acc = copy.deepcopy(model.state_dict()), acc
    model.load_state_dict(best)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Fine-tune P2's classifier on our collected photos")
    parser.add_argument("--team", default="week5", help="saved version of P2's files (teammates folder)")
    parser.add_argument("--models", help="a folder with P2's files instead, e.g. P2's handoff folder")
    parser.add_argument("--data", default=str(DATA_DIR), help="collected photos, one folder per material")
    parser.add_argument("--test", help="held-out photos for checking (same layout); default: last 20%% of --data")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate (small: only nudge P2's model)")
    parser.add_argument("--light", choices=["strong", "normal"], default="strong",
                        help="how much fake lighting change to add to the training photos")
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()

    import torch

    print("Loading P2's classifier ...")
    inference = load_p2(args.team, args.models)
    photos = find_photos(Path(args.data), inference.class_names)
    if not photos:
        sys.exit(f"No photos found in {args.data}. Collect some first: py live_demo.py --collect")
    if args.test:
        train = [(f, n) for n, files in photos.items() for f in files]
        check = [(f, n) for n, files in find_photos(Path(args.test), inference.class_names).items() for f in files]
    else:
        train, check = split(photos)
    print("Photos per material:", {n: len(f) for n, f in photos.items()})
    print(f"Training on {len(train)} photos, checking on {len(check)} | lighting changes: {args.light}")
    if len(train) < 30:
        print("NOTE: very few photos. Aim for at least 30-50 per material from many different items.")

    before, before_classes = accuracy(inference.model, inference, check) if check else (None, {})
    start = time.time()
    model = finetune(inference, train, check, epochs=args.epochs, lr=args.lr, light=args.light)
    after, after_classes = accuracy(model, inference, check) if check else (None, {})
    print(f"Done in {time.time() - start:.0f} s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "class_names": list(inference.class_names),
                "photos": {n: len(f) for n, f in photos.items()}, "epochs": args.epochs, "light": args.light,
                "right_before": before, "right_after": after}, out)
    print("Saved", out)

    if check:
        print(f"\nRight on the {len(check)} checking photos:  P2's model {before:.0%}  ->  fine-tuned {after:.0%}")
        for name in sorted(after_classes):
            b, a = before_classes.get(name, (0, 0)), after_classes[name]
            print(f"  {name:<20} {b[0]}/{b[1]}  ->  {a[0]}/{a[1]}")
        if after <= before:
            print("The fine-tuned model is NOT better on these photos: keep using P2's model.")
    print("\nTry it live:   py live_demo.py --p2-weights", out)
    print("Check it isn't worse on general rubbish: set P2_WEIGHTS in the local notebook (Cell 3) and Run All.")


if __name__ == "__main__":
    main()
