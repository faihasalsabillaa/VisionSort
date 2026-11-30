"""Tests for finetune_p2.py with a tiny stand-in for P2's classifier (no real models or photos needed).
Run: python test_finetune.py   (needs torch, which the live demo needs anyway)"""
import sys
import tempfile
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError:
    print("NOTE: torch isn't installed, so the fine-tuning tests were skipped")
    sys.exit(0)

from PIL import Image

FAKE_INFERENCE = '''
"""Stand-in for P2's inference.py: a tiny colour classifier with the same parts (model, transform, ...)."""
import torch
import torchvision.transforms as T
class_names = ["Contaminated waste", "Glass", "Metal", "Paper", "Plastic", "Styrofoam"]
device = "cpu"
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 6)).eval()
inference_transform = T.Compose([T.Resize((16, 16)), T.ToTensor()])
def predict_waste(crop):
    with torch.no_grad():
        p = torch.softmax(model(inference_transform(crop.convert("RGB")).unsqueeze(0)), dim=1)[0]
    i = int(p.argmax())
    return {"category": class_names[i], "confidence": float(p[i])}
'''

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "p2").mkdir()
    (tmp / "p2" / "inference.py").write_text(FAKE_INFERENCE)

    # Collected photos: reddish "Plastic" and bluish "Paper", plus a folder that isn't one of P2's classes
    colours = {"Plastic": (200, 40, 40), "paper": (40, 40, 200)}           # capitals in folder names don't matter
    for folder, (r, g, b) in colours.items():
        (tmp / "collected" / folder).mkdir(parents=True)
        for i in range(20):
            shade = (i * 3) % 30
            Image.new("RGB", (40, 50), (r - shade, g + shade, b)).save(
                tmp / "collected" / folder / f"x_20261127_1000{i:02d}_000000.jpg")
    (tmp / "collected" / "Cardboard").mkdir()

    from finetune_p2 import accuracy, find_photos, finetune, load_p2, main, split
    from pipeline import P2Classifier, load_p2_weights

    inference = load_p2(models=str(tmp / "p2"))
    photos = find_photos(tmp / "collected", inference.class_names)
    assert sorted(photos) == ["Paper", "Plastic"] and all(len(f) == 20 for f in photos.values())

    train, check = split(photos)
    assert len(train) == 32 and len(check) == 8                              # the last 20% of each class
    assert {f.name for f, _ in check} == {f"x_20261127_10001{i}_000000.jpg" for i in range(6, 10)}

    before, _ = accuracy(inference.model, inference, check)
    model = finetune(inference, train, check, epochs=40, lr=0.05)
    after, per_class = accuracy(model, inference, check)
    assert after == 1.0 and after > before, (before, after)                  # it learned the two colours
    assert per_class == {"Paper": (4, 4), "Plastic": (4, 4)}

    # The whole script: saves a separate file and never touches P2's model
    original = {k: v.clone() for k, v in inference.model.state_dict().items()}
    sys.argv = ["finetune_p2.py", "--models", str(tmp / "p2"), "--data", str(tmp / "collected"),
                "--epochs", "40", "--lr", "0.05", "--out", str(tmp / "finetuned" / "p2_finetuned.pt")]
    main()
    assert all(torch.equal(original[k], v) for k, v in inference.model.state_dict().items())
    saved = torch.load(tmp / "finetuned" / "p2_finetuned.pt")
    assert saved["right_after"] == 1.0 and saved["photos"] == {"Paper": 20, "Plastic": 20}

    # The live demo and the website load it with --p2-weights: P2's predict_waste then uses the new weights
    load_p2_weights(inference, tmp / "finetuned" / "p2_finetuned.pt")
    assert inference.predict_waste(Image.new("RGB", (40, 50), (200, 40, 40)))["category"] == "Plastic"
    assert P2Classifier(inference)(Image.new("RGB", (40, 50), (40, 40, 200)))["category"] == "Paper"

print("All fine-tuning tests passed")
