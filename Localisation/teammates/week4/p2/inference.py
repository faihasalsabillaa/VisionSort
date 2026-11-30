
import torch
import torch.nn as nn
import torchvision

from torchvision import transforms
from PIL import Image
from pathlib import Path


# Model configuration
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "models" / "resnet18_visionsort_best.pt"

P3_CATEGORY_MAPPING = {
    "Paper": "paper",
    "Plastic": "plastic",
    "Metal": "metal",
    "Glass": "glass",
    "Styrofoam": "trash",
    "Contaminated waste": "trash"
}

# Load model once when the module is imported
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]

model = torchvision.models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(checkpoint["model_state"])
model = model.to(device)
model.eval()

inference_transform = transforms.Compose([
    transforms.Resize((checkpoint["img_size"], checkpoint["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=checkpoint["mean"],
        std=checkpoint["std"]
    )
])


def predict_waste(image):
    """Predict the material category of a cropped waste image."""

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("RGB")
    image_tensor = inference_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_idx = torch.max(probabilities, dim=1)

    return {
        "category": class_names[predicted_idx.item()],
        "confidence": round(confidence.item(), 4)
    }


def classify_detection(crop, detection_id):
    """Return a P3-compatible classification result."""

    prediction = predict_waste(crop)
    original_category = prediction["category"]

    return {
        "detection_id": int(detection_id),
        "category": P3_CATEGORY_MAPPING[original_category],
        "confidence": prediction["confidence"]
    }
