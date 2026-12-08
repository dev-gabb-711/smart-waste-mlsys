"""
Incremental retraining (v1.0.0 -> v2.0.0).

Mixes new images from feedback_data/<class>/ with a fixed replay subset drawn
ONLY from the train split (val and test are never used for training), fine-tunes
the classifier of model_v1, then writes:

    artifacts/model_v2.pt    same checkpoint keys as train_baseline.py
    artifacts/model_v2.json  metadata (same fields as model_v1.json, plus extras)
    artifacts/registry.json  "active_version" set to "v2.0.0" (v1 record kept)

Run from anywhere:   python training/train_update.py
Optional:            --force   activate v2 even if macro-F1 dropped vs v1

The TrashNet folder is found by preprocessing.DATASET_ROOT (searches parent
folders for trashnet-raw/dataset-resized; override with TRASHNET_DIR).
"""

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path, PureWindowsPath

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import mobilenet_v2

# ============================================================
# PROJECT PATHS (all absolute, independent of the working dir)
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import CLASSES, CLASS_TO_IDX, DATASET_ROOT, get_transforms  # noqa: E402

FEEDBACK_ROOT = PROJECT_ROOT / "feedback_data"
MANIFEST_PATH = PROJECT_ROOT / "docs" / "split_manifest.json"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_V1_PATH = ARTIFACT_DIR / "model_v1.pt"
MODEL_V2_PATH = ARTIFACT_DIR / "model_v2.pt"
METADATA_PATH = ARTIFACT_DIR / "model_v2.json"
REGISTRY_PATH = ARTIFACT_DIR / "registry.json"

# ============================================================
# CONFIGURATION
# ============================================================

VERSION = "v2.0.0"
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
REPLAY_PER_CLASS = 20          # train-split images replayed per class
MAX_MACRO_F1_DROP = 0.01       # refuse to activate v2 if macro-F1 falls more than this
RANDOM_SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# DATASET (opens the already-resolved path as is)
# ============================================================

class ResolvedPathDataset(Dataset):
    """
    Unlike preprocessing.ManifestWasteDataset, this does not rebuild paths from
    a hardcoded DATASET_ROOT, so it works for both TrashNet images and
    feedback_data images on any laptop.
    """

    def __init__(self, entries, transform=None):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]
        img = Image.open(item["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, CLASS_TO_IDX[item["label"]]


# ============================================================
# MANIFEST LOADING (portable paths)
# ============================================================

def resolve_image_path(record):
    """
    Rebuild the path from the two parts that are machine independent, the
    class label and the file name, under this machine's DATASET_ROOT.
    PureWindowsPath understands both "\\" and "/" separators on any OS.
    """
    raw = record["path"]
    label = record["label"]
    filename = PureWindowsPath(raw).name

    local = DATASET_ROOT / label / filename
    if local.exists():
        return local

    # Fallback: the stored path happens to be valid on this machine.
    direct = Path(raw)
    if direct.exists():
        return direct

    raise FileNotFoundError(
        f"Image not found: {raw}\n"
        f"Looked for: {local}\n"
        f"Set the TRASHNET_DIR environment variable to your "
        f"trashnet-raw/dataset-resized folder if it is somewhere else."
    )


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = json.loads(MANIFEST_PATH.read_text())

    def build(split_name):
        entries = []
        for record in manifest[split_name]:
            if record["label"] not in CLASSES:
                raise ValueError(
                    f"Unknown class '{record['label']}' in {split_name} split."
                )
            entries.append({
                "path": str(resolve_image_path(record)),
                "label": record["label"],
            })
        return entries

    # The val split is deliberately never read.
    train_entries = build("train")
    test_entries = build("test")

    if not train_entries or not test_entries:
        raise ValueError("Train or test split is empty.")

    print(f"Original train images: {len(train_entries)} | held-out test images: {len(test_entries)}")
    return train_entries, test_entries


# ============================================================
# FEEDBACK + REPLAY
# ============================================================

def load_feedback():
    from cloud_api.storage import list_feedback_records, resolve_image_path as resolve_fb_path

    entries = []
    print("\nLoading feedback images...")

    records = list_feedback_records()
    jsonl_count = 0
    for rec in records:
        label = (rec.get("corrected_label") or "").strip().lower()
        if label not in CLASSES:
            continue
        img_path = resolve_fb_path(rec)
        if img_path.exists():
            entries.append({"path": str(img_path), "label": label})
            jsonl_count += 1
    print(f"  records.jsonl: {jsonl_count} images")

    for cls in CLASSES:
        folder = FEEDBACK_ROOT / cls
        if not folder.exists():
            continue
        images = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and not p.name.startswith(".")
        )
        entries.extend({"path": str(p), "label": cls} for p in images)
        print(f"  {cls}/: {len(images)} images")

    if not entries:
        raise ValueError(
            f"No supported images found in {FEEDBACK_ROOT}/records.jsonl or class subfolders."
        )
    return entries


def file_hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_no_test_leakage(test_entries, feedback_entries):
    """Reject feedback that is a test image, by path or by identical content."""
    test_paths = {str(Path(e["path"]).resolve()) for e in test_entries}
    test_hashes = {file_hash(e["path"]) for e in test_entries}

    bad = [
        e["path"] for e in feedback_entries
        if str(Path(e["path"]).resolve()) in test_paths
        or file_hash(e["path"]) in test_hashes
    ]
    if bad:
        raise ValueError(
            f"{len(bad)} feedback image(s) are also in the test set "
            f"(same file or identical content). Remove them, e.g.:\n  "
            + "\n  ".join(bad[:5])
        )


def select_replay_subset(train_entries):
    """Fixed, reproducible sample per class, from the train split only."""
    rng = random.Random(RANDOM_SEED)
    replay = []
    print("\nSelecting replay images (train split only)...")

    for cls in CLASSES:
        pool = sorted(
            (e for e in train_entries if e["label"] == cls),
            key=lambda e: e["path"],
        )
        count = min(REPLAY_PER_CLASS, len(pool))
        replay.extend(rng.sample(pool, count))
        print(f"  {cls}: {count}")
    return replay


# ============================================================
# MODEL
# ============================================================

def load_baseline_model():
    if not MODEL_V1_PATH.exists():
        raise FileNotFoundError(MODEL_V1_PATH)

    checkpoint = torch.load(MODEL_V1_PATH, map_location=DEVICE)

    if list(checkpoint["classes"]) != list(CLASSES):
        raise ValueError(
            f"Class mismatch: model_v1 has {checkpoint['classes']}, "
            f"preprocessing.CLASSES is {CLASSES}."
        )

    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(DEVICE)


def train(model, loader):
    # Same recipe as the baseline: backbone frozen, classifier trained.
    for p in model.features.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("\nFine-tuning classifier...")
    for epoch in range(EPOCHS):
        model.train()
        model.features.eval()  # keep BatchNorm statistics fixed on the small set

        loss_sum, correct, total = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            total += y.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()

        print(
            f"  Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {loss_sum / len(loader):.4f} | Acc: {100 * correct / total:.2f}%"
        )


def evaluate(model, loader, detailed=False):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEVICE))
            preds.extend(out.argmax(dim=1).cpu().tolist())
            targets.extend(y.tolist())

    acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro")
    if detailed:
        print(classification_report(targets, preds, target_names=CLASSES, digits=4))
    return round(acc, 4), round(macro_f1, 4)


# ============================================================
# SAVING
# ============================================================

def write_json_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


REGISTRY_FIELDS = ("version", "classes", "test_accuracy", "test_macro_f1", "artifact_file")


def update_registry(meta):
    """
    registry.json used to hold only the v1 metadata at the top level. Keep that
    record under "versions", add v2, set "active_version", and mirror the v2
    values into the old top-level fields so a reader that still looks at
    "artifact_file" also ends up on model_v2.pt.
    """
    registry = {}
    if REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text())

    versions = registry.setdefault("versions", {})

    old_version = registry.get("version")
    if old_version and old_version not in versions:
        versions[old_version] = {
            k: registry[k]
            for k in REGISTRY_FIELDS + ("split_counts",)
            if k in registry
        }

    versions[VERSION] = {k: meta[k] for k in REGISTRY_FIELDS}
    versions[VERSION]["metadata_file"] = METADATA_PATH.name

    for k in REGISTRY_FIELDS:
        registry[k] = meta[k]
    registry["active_version"] = VERSION

    write_json_atomic(REGISTRY_PATH, registry)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="activate v2 even if macro-F1 dropped vs v1")
    args = parser.parse_args()

    print(f"Incremental update -> {VERSION} | device: {DEVICE}")

    train_entries, test_entries = load_manifest()
    feedback_entries = load_feedback()
    check_no_test_leakage(test_entries, feedback_entries)

    replay_entries = select_replay_subset(train_entries)
    update_entries = feedback_entries + replay_entries
    random.Random(RANDOM_SEED).shuffle(update_entries)
    print(
        f"\nFeedback: {len(feedback_entries)} | Replay: {len(replay_entries)} "
        f"| Total: {len(update_entries)}"
    )

    train_loader = DataLoader(
        ResolvedPathDataset(update_entries, get_transforms(True)),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    test_loader = DataLoader(
        ResolvedPathDataset(test_entries, get_transforms(False)),
        batch_size=BATCH_SIZE,
    )

    model = load_baseline_model()

    v1_acc, v1_f1 = evaluate(model, test_loader)
    print(f"\nv1 on test set | Acc: {v1_acc} | Macro-F1: {v1_f1}")

    train(model, train_loader)

    print("\nPer-class test report (v2):")
    v2_acc, v2_f1 = evaluate(model, test_loader, detailed=True)
    print(f"v2 on test set | Acc: {v2_acc} | Macro-F1: {v2_f1}")
    print(f"Change vs v1   | Acc: {v2_acc - v1_acc:+.4f} | Macro-F1: {v2_f1 - v1_f1:+.4f}")

    if (v1_f1 - v2_f1) > MAX_MACRO_F1_DROP and not args.force:
        print(
            f"\nv2 NOT saved or activated: macro-F1 dropped by {v1_f1 - v2_f1:.4f} "
            f"(limit {MAX_MACRO_F1_DROP}). Use --force to override. "
            f"registry.json is unchanged, so v1 stays active."
        )
        sys.exit(1)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Exactly the same keys as train_baseline.py.
    torch.save({
        "version": VERSION,
        "classes": CLASSES,
        "state_dict": model.state_dict(),
    }, MODEL_V2_PATH)

    meta = {
        "version": VERSION,
        "classes": CLASSES,
        "split_counts": {
            "feedback": len(feedback_entries),
            "replay": len(replay_entries),
            "total_training": len(update_entries),
            "test": len(test_entries),
        },
        "test_accuracy": v2_acc,
        "test_macro_f1": v2_f1,
        "artifact_file": "model_v2.pt",
        "base_version": "v1.0.0",
        "baseline_test_accuracy": v1_acc,
        "baseline_test_macro_f1": v1_f1,
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "replay_per_class": REPLAY_PER_CLASS,
            "random_seed": RANDOM_SEED,
            "trainable": "classifier only (features frozen)",
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json_atomic(METADATA_PATH, meta)

    # Last step: only flip the active version once the model and metadata exist.
    update_registry(meta)

    print(f"\nSaved {MODEL_V2_PATH.name} and {METADATA_PATH.name}")
    print(f'registry.json: "active_version" = "{VERSION}"')


if __name__ == "__main__":
    main()