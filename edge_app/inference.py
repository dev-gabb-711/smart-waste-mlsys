import sys
import time
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

sys.path.append(str(Path(__file__).resolve().parents[1] / "training"))
from preprocessing import get_transforms


class LocalWasteClassifier:
    def __init__(self, artifact_path: str = "artifacts/model_v1.pt"):
        self.device = torch.device("cpu")
        self.transform = get_transforms(train=False)
        self.version = "unloaded"
        self.classes = []
        self.model = None
        self.load_model(artifact_path)

    def load_model(self, artifact_path: str):
        ckpt = torch.load(artifact_path, map_location=self.device, weights_only=True)
        self.classes = ckpt["classes"]
        self.version = ckpt["version"]
        model = mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, len(self.classes))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.model = model

    def predict(self, image: Image.Image) -> dict:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0]
        latency_ms = (time.perf_counter() - t0) * 1000
        conf, idx = torch.max(probs, dim=0)
        return {
            "predicted_label": self.classes[idx.item()],
            "confidence": round(conf.item(), 4),
            "latency_ms": round(latency_ms, 2),
            "model_version": self.version,
        }


if __name__ == "__main__":
    img_path = sys.argv[1]
    clf = LocalWasteClassifier()
    result = clf.predict(Image.open(img_path))
    print(result)