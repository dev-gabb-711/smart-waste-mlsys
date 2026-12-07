
import os
import tempfile
from pathlib import Path

import requests


# Cloud API configuration
CLOUD_API_URL = os.environ.get(
    "CLOUD_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

CONNECT_TIMEOUT = 5
FEEDBACK_TIMEOUT = (CONNECT_TIMEOUT, 15)
MODEL_INFO_TIMEOUT = (CONNECT_TIMEOUT, 10)
MODEL_DOWNLOAD_TIMEOUT = (CONNECT_TIMEOUT, 30)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def submit_feedback(
    image_bytes,
    predicted_label,
    corrected_label,
    confidence,
    model_version
):
    """
    Submit a corrected prediction and its image to the Cloud API.

    Returns:
        dict: Server response if successful.
        None: If the request fails.
    """
    try:
        if not image_bytes:
            return None

        if len(image_bytes) > MAX_UPLOAD_BYTES:
            return None

        files = {
            "file": ("feedback.jpg", image_bytes, "image/jpeg")
        }

        data = {
            "predicted_label": predicted_label,
            "corrected_label": corrected_label,
            "confidence": str(confidence),
            "model_version": model_version
        }

        with requests.post(
            f"{CLOUD_API_URL}/feedback",
            files=files,
            data=data,
            timeout=FEEDBACK_TIMEOUT
        ) as response:

            response.raise_for_status()

            result = response.json()

            if isinstance(result, dict):
                return result

            return None

    except (requests.RequestException, ValueError, TypeError):
        return None


def get_latest_model_info():
    """
    Get information about the latest model from the Cloud API.

    Returns:
        dict: Latest model information if successful.
        None: If the API is offline or the request fails.
    """
    try:
        with requests.get(
            f"{CLOUD_API_URL}/model/latest",
            timeout=MODEL_INFO_TIMEOUT
        ) as response:

            response.raise_for_status()

            result = response.json()

            if isinstance(result, dict):
                return result

            return None

    except (requests.RequestException, ValueError):
        return None


def download_latest_model(dest_dir):
    """
    Download the latest model into the specified directory.

    Uses a temporary file before renaming it to avoid
    leaving a partially downloaded model.

    Returns:
        str: Saved model file path if successful.
        None: If the download fails.
    """
    temp_path = None

    try:
        # Get the latest model's artifact filename
        model_info = get_latest_model_info()

        if not model_info:
            return None

        artifact_file = model_info.get("artifact_file")

        if not artifact_file:
            return None

        # Prevent directory traversal from a server-provided filename
        filename = Path(str(artifact_file)).name

        if not filename.endswith(".pt"):
            return None

        # Create destination folder if it does not exist
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        final_path = dest_dir / filename

        # Download model from Cloud API
        with requests.get(
            f"{CLOUD_API_URL}/model/download",
            stream=True,
            timeout=MODEL_DOWNLOAD_TIMEOUT
        ) as response:

            response.raise_for_status()

            # Save to a temporary file first
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_dir,
                prefix=f".{filename}.",
                suffix=".tmp",
                delete=False
            ) as temp_file:

                temp_path = Path(temp_file.name)

                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        temp_file.write(chunk)

        # Reject an empty download
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            return None

        # Reject an HTML response mistakenly returned as a model
        with temp_path.open("rb") as downloaded_file:
            file_header = downloaded_file.read(512).lstrip().lower()

        if file_header.startswith(b"<!doctype html") or file_header.startswith(b"<html"):
            return None

        # Replace destination only after download finishes
        os.replace(temp_path, final_path)
        temp_path = None

        return str(final_path)

    except (requests.RequestException, OSError, ValueError, TypeError):
        return None

    finally:
        # Clean up incomplete temporary downloads
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
