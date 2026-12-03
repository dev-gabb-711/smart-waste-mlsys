
import sys
import json
import random
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Make project-root modules importable.
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import (
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    get_transforms
)

DATASET_ROOT = PROJECT_ROOT.parent / "trashnet-raw" / "dataset-resized"

# Folder containing the six category folders.
FEEDBACK_ROOT = PROJECT_ROOT / "feedback_data"

MANIFEST_PATH = PROJECT_ROOT / "docs" / "split_manifest.json"

MODEL_V1_PATH = PROJECT_ROOT / "artifacts" / "model_v1.pt"
MODEL_V2_PATH = PROJECT_ROOT / "artifacts" / "model_v2.pt"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_v2_metadata.json"


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.0001

# Number of original training images to replay per class.
REPLAY_PER_CLASS = 20

RANDOM_SEED = 42
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# IMAGE DATASET
# ============================================================

class WasteDataset(Dataset):

    def __init__(self, entries, transform=None):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):

        item = self.entries[idx]

        image = Image.open(item["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, item["label"]


# ============================================================
# IMAGE PATH RESOLUTION
# ============================================================

def resolve_dataset_path(raw_path):

    path = Path(raw_path)

    # Use the path directly if it already exists.
    if path.is_absolute() and path.exists():
        return path

    # Try relative to project root.
    candidate = PROJECT_ROOT / path

    if candidate.exists():
        return candidate

    # Reconstruct paths originating from another computer.
    category = path.parent.name
    filename = path.name

    candidate = DATASET_ROOT / category / filename

    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        f"Dataset image not found: {raw_path}\n"
        f"Attempted local path: {candidate}"
    )


# ============================================================
# LOAD ORIGINAL TRAIN / TEST MANIFEST
# ============================================================

def load_manifest():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    def process_entries(split_name):

        entries = []

        for record in manifest[split_name]:

            raw_path = record["path"]
            raw_label = record["label"]

            if raw_label not in CLASS_TO_IDX:
                raise ValueError(
                    f"Unknown class '{raw_label}' "
                    f"in {split_name} split."
                )

            entries.append({
                "path": resolve_dataset_path(raw_path),
                "label": CLASS_TO_IDX[raw_label]
            })

        return entries

    train_entries = process_entries("train")
    test_entries = process_entries("test")

    if not train_entries or not test_entries:
        raise ValueError("Train or test split is empty.")

    print(f"Original training images: {len(train_entries)}")
    print(f"Held-out test images: {len(test_entries)}")

    return train_entries, test_entries


# ============================================================
# LOAD NEW FEEDBACK IMAGES
# ============================================================

def load_feedback():

    if not FEEDBACK_ROOT.exists():
        raise FileNotFoundError(
            f"Feedback folder not found: {FEEDBACK_ROOT}"
        )

    entries = []

    supported_extensions = {
        ".jpg", ".jpeg", ".png", ".webp"
    }

    print("\nLoading feedback images...")

    for class_name, class_idx in CLASS_TO_IDX.items():

        class_folder = FEEDBACK_ROOT / class_name

        if not class_folder.exists():
            print(f"Skipping missing folder: {class_name}")
            continue

        images = sorted(
            path for path in class_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in supported_extensions
        )

        for image_path in images:

            entries.append({
                "path": image_path,
                "label": class_idx
            })

        print(f"{class_name}: {len(images)} images")

    # Metal and trash are intentionally ignored because
    # model_v1 only supports four classes.

    if not entries:
        raise ValueError(
            "No supported feedback images were found. "
            "Check your new_feedback folder."
        )

    return entries


# ============================================================
# SELECT FIXED REPLAY SUBSET
# ============================================================

def select_replay_subset(train_entries):

    rng = random.Random(RANDOM_SEED)

    replay_entries = []

    print("\nSelecting replay images...")

    for class_name, class_idx in CLASS_TO_IDX.items():

        class_entries = [
            entry for entry in train_entries
            if entry["label"] == class_idx
        ]

        class_entries.sort(
            key=lambda entry: str(entry["path"])
        )

        count = min(
            REPLAY_PER_CLASS,
            len(class_entries)
        )

        selected = rng.sample(class_entries, count)

        replay_entries.extend(selected)

        print(f"{class_name}: {count} replay images")

    return replay_entries


# ============================================================
# LOAD BASELINE MODEL
# ============================================================

def load_baseline_model():

    if not MODEL_V1_PATH.exists():
        raise FileNotFoundError(MODEL_V1_PATH)

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(CLASS_TO_IDX)
    )

    checkpoint = torch.load(
        MODEL_V1_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Support common checkpoint formats.
    if isinstance(checkpoint, nn.Module):
        state_dict = checkpoint.state_dict()

    elif isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        raise ValueError("Unsupported model checkpoint format.")

    # Handle checkpoints saved using DataParallel.
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    # Strict loading ensures the original four-class
    # architecture and weights are compatible.
    model.load_state_dict(state_dict, strict=True)

    return model.to(DEVICE)


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(model, train_loader):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nStarting fine-tuning...\n")

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    num_classes = len(CLASS_TO_IDX)

    confusion_matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.int64
    )

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            for actual, predicted in zip(labels, predictions):

                confusion_matrix[
                    actual.item(),
                    predicted.item()
                ] += 1

    accuracy = correct / total if total else 0

    class_metrics = {}

    for class_name, class_idx in CLASS_TO_IDX.items():

        tp = confusion_matrix[class_idx, class_idx].item()

        fp = (
            confusion_matrix[:, class_idx].sum().item() - tp
        )

        fn = (
            confusion_matrix[class_idx, :].sum().item() - tp
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        class_metrics[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "confusion_matrix": confusion_matrix.tolist(),
        "class_metrics": class_metrics
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("===================================")
    print("       MODEL UPDATE PROCESS")
    print("===================================")

    print(f"Device: {DEVICE}")
    print(f"Supported classes: {list(CLASS_TO_IDX.keys())}")

    # 1. Load original train and test splits.
    train_entries, test_entries = load_manifest()

    # 2. Load new feedback images.
    feedback_entries = load_feedback()

    print(f"\nTotal feedback images: {len(feedback_entries)}")

    # 3. Ensure feedback images do not overlap with test data.
    test_paths = {
        str(entry["path"].resolve())
        for entry in test_entries
    }

    feedback_paths = {
        str(entry["path"].resolve())
        for entry in feedback_entries
    }

    overlap = test_paths.intersection(feedback_paths)

    if overlap:
        raise ValueError(
            f"Feedback contains {len(overlap)} test images. "
            "Remove these before fine-tuning."
        )

    # 4. Select replay images exclusively from train split.
    replay_entries = select_replay_subset(train_entries)

    print(f"\nReplay images: {len(replay_entries)}")

    # 5. Combine feedback and replay.
    update_entries = feedback_entries + replay_entries

    random.Random(RANDOM_SEED).shuffle(update_entries)

    print(f"Total fine-tuning images: {len(update_entries)}")

    # 6. Create datasets using existing preprocessing.
    update_dataset = WasteDataset(
        update_entries,
        transform=get_transforms(train=True)
    )

    test_dataset = WasteDataset(
        test_entries,
        transform=get_transforms(train=False)
    )

    train_loader = DataLoader(
        update_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # 7. Load a separate copy of model_v1.
    model = load_baseline_model()

    # 8. Fine-tune the model.
    train_model(model, train_loader)

    # 9. Evaluate using the held-out test split.
    print("\n===================================")
    print("       MODEL EVALUATION")
    print("===================================")

    metrics = evaluate_model(model, test_loader)

    print(
        f"\nTest accuracy: {metrics['accuracy'] * 100:.2f}%"
    )

    for class_name, values in metrics["class_metrics"].items():

        print(
            f"{class_name}: "
            f"Precision={values['precision']:.4f}, "
            f"Recall={values['recall']:.4f}, "
            f"F1={values['f1_score']:.4f}"
        )

    # 10. Save updated model.
    torch.save(
        model.state_dict(),
        MODEL_V2_PATH
    )

    # 11. Save metadata.
    metadata = {

        "model_version": "v2",
        "base_model": "model_v1.pt",

        "created_at": datetime.now().isoformat(),

        "device": str(DEVICE),

        "classes": list(CLASS_TO_IDX.keys()),
        "class_to_idx": CLASS_TO_IDX,

        "training": {
            "feedback_samples": len(feedback_entries),
            "replay_samples": len(replay_entries),
            "total_samples": len(update_entries),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "replay_per_class": REPLAY_PER_CLASS,
            "random_seed": RANDOM_SEED
        },

        "evaluation": metrics
    }

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n===================================")
    print("       UPDATE COMPLETED")
    print("===================================")

    print(f"Updated model: {MODEL_V2_PATH}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
