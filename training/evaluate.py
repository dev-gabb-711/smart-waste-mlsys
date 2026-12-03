
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v2

from preprocessing import get_transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Project paths
ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_PATH = ROOT / "artifacts" / "model_v1.pt"
MANIFEST_PATH = ROOT / "docs" / "split_manifest.json"

# Dataset location (outside repository)
DATASET_ROOT = ROOT.parent / "trashnet-raw" / "dataset-resized"


def resolve_image_path(original_path):

    original_path = Path(original_path)

    # Use original path if it exists
    if original_path.exists():
        return original_path

    # Reconstruct path using the folder structure
    parts = original_path.parts

    for i, part in enumerate(parts):
        if part.lower() == "dataset-resized":
            relative_path = Path(*parts[i + 1:])
            return DATASET_ROOT / relative_path

    raise ValueError(f"Invalid dataset path: {original_path}")


def main():

    device = torch.device("cpu")

    # Load locked test split
    with open(MANIFEST_PATH, "r") as file:
        manifest = json.load(file)

    test_samples = manifest["test"]

    print("Test images:", len(test_samples))

    # Load trained checkpoint
    checkpoint = torch.load(
        ARTIFACT_PATH,
        map_location=device,
        weights_only=True
    )

    classes = checkpoint["classes"]

    # Create MobileNetV2 model
    model = mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(classes)
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    transform = get_transforms(train=False)

    y_true = []
    y_pred = []

    # Run inference on test images
    with torch.inference_mode():

        for sample in test_samples:

            image_path = resolve_image_path(sample["path"])
            actual_label = sample["label"]

            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)

            output = model(image_tensor)
            predicted_index = output.argmax(dim=1).item()

            predicted_label = classes[predicted_index]

            y_true.append(actual_label)
            y_pred.append(predicted_label)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_true, y_pred,
        labels=classes
    )

    # Display results
    print("\n========== MODEL EVALUATION ==========")
    print("Model Version:", checkpoint["version"])
    print("Device: CPU")
    print("Test Images:", len(test_samples))

    print(f"\nAccuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall:    {recall:.4f}")
    print(f"Macro F1-Score:  {f1:.4f}")

    print("\nClass Order:", classes)
    print("\nConfusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()
