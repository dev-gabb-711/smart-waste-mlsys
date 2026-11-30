import json
import random
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from sklearn.metrics import accuracy_score, f1_score, classification_report
from preprocessing import CLASSES, ManifestWasteDataset, get_transforms

DATA_DIR = Path("../trashnet-raw/dataset-resized")
MANIFEST_PATH = Path("docs/split_manifest.json")
ARTIFACT_DIR = Path("artifacts")


def build_or_load_manifest(seed: int = 42):
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())

    random.seed(seed)
    splits = {"train": [], "val": [], "test": []}
    for cls in CLASSES:
        files = sorted((DATA_DIR / cls).glob("*.*"))
        files = [f for f in files if f.suffix.lower() in {".jpg", ".jpeg", ".png"} and not f.name.startswith(".")]
        random.shuffle(files)
        n = len(files)
        n_train, n_val = int(0.70 * n), int(0.15 * n)
        for f in files[:n_train]:
            splits["train"].append({"path": str(f.resolve()), "label": cls})
        for f in files[n_train:n_train + n_val]:
            splits["val"].append({"path": str(f.resolve()), "label": cls})
        for f in files[n_train + n_val:]:
            splits["test"].append({"path": str(f.resolve()), "label": cls})

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(splits, indent=2))
    print(f"Locked split: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return splits


def evaluate(model, loader, device, detailed: bool = False):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            preds.extend(out.argmax(dim=1).cpu().tolist())
            targets.extend(y.tolist())
    acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro")
    if detailed:
        print("\nPer-Class Test Report:")
        print(classification_report(targets, preds, target_names=CLASSES, digits=4))
    return round(acc, 4), round(macro_f1, 4)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training baseline MobileNetV2 on device: {device}")
    splits = build_or_load_manifest()

    train_loader = DataLoader(ManifestWasteDataset(splits["train"], get_transforms(True)), batch_size=32, shuffle=True)
    val_loader = DataLoader(ManifestWasteDataset(splits["val"], get_transforms(False)), batch_size=32)
    test_loader = DataLoader(ManifestWasteDataset(splits["test"], get_transforms(False)), batch_size=32)

    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model = model.to(device)

    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        val_acc, val_f1 = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/5 | Val Acc: {val_acc} | Val Macro-F1: {val_f1}")

    test_acc, test_f1 = evaluate(model, test_loader, device, detailed=True)
    print(f"Baseline Test Acc: {test_acc} | Test Macro-F1: {test_f1}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "version": "v1.0.0",
        "classes": CLASSES,
        "state_dict": model.state_dict(),
    }, ARTIFACT_DIR / "model_v1.pt")

    meta = {
        "version": "v1.0.0",
        "classes": CLASSES,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "artifact_file": "model_v1.pt",
    }
    (ARTIFACT_DIR / "model_v1.json").write_text(json.dumps(meta, indent=2))
    print("Saved artifacts/model_v1.pt and artifacts/model_v1.json")


if __name__ == "__main__":
    main()