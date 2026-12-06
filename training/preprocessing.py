import os
from pathlib import Path, PureWindowsPath

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

def _find_dataset_root():
    """
    TRASHNET_DIR wins if set. Otherwise walk up from this file's folder and use
    the first trashnet-raw/dataset-resized found, so it works whether this file
    is at the project root or inside training/.
    """
    env = os.environ.get("TRASHNET_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for base in (here, *here.parents):
        candidate = base / "trashnet-raw" / "dataset-resized"
        if candidate.exists():
            return candidate
    return here.parent / "trashnet-raw" / "dataset-resized"


DATASET_ROOT = _find_dataset_root()

CLASSES = ["cardboard", "paper", "plastic", "glass"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}


def get_transforms(train: bool = False):
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def resolve_image_path(item):
    """
    Manifest paths were written on another laptop (C:\\Users\\Gabriel\\...), so
    they usually do not exist here. Use the stored path if it exists (this is
    also what makes feedback_data images work); otherwise rebuild it from the
    class label and file name under this machine's DATASET_ROOT.
    PureWindowsPath splits both "\\" and "/" correctly on any OS.
    """
    raw = item["path"]

    direct = Path(raw)
    if direct.exists():
        return direct

    local = DATASET_ROOT / item["label"] / PureWindowsPath(raw).name
    if local.exists():
        return local

    raise FileNotFoundError(
        f"Image not found: {raw}\n"
        f"Also tried: {local}\n"
        f"Set the TRASHNET_DIR environment variable to your "
        f"trashnet-raw/dataset-resized folder."
    )


class ManifestWasteDataset(Dataset):
    def __init__(self, entries, transform=None):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]
        img = Image.open(resolve_image_path(item)).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, CLASS_TO_IDX[item["label"]]