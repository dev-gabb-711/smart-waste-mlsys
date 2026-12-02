from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse

from cloud_api.model_registry import get_latest_model_meta, get_latest_model_path
from cloud_api.storage import list_feedback_records, save_feedback_item

app = FastAPI(title="Smart Waste Cloud API", version="1.0.0")


@app.get("/health")
def health_check():
    latest = get_latest_model_meta()
    return {
        "status": "ok",
        "service": "smart-waste-cloud",
        "latest_model_version": latest.get("version"),
    }


@app.post("/feedback", status_code=201)
async def submit_feedback(
    file: UploadFile = File(...),
    predicted_label: str = Form(...),
    corrected_label: str = Form(...),
    confidence: float = Form(...),
    model_version: str = Form(...),
):
    record = await save_feedback_item(
        file=file,
        predicted_label=predicted_label,
        corrected_label=corrected_label,
        confidence=confidence,
        model_version=model_version,
    )
    return {"message": "Feedback recorded", "record": record}


@app.get("/feedback")
def get_feedback():
    records = list_feedback_records()
    return {
        "total_count": len(records),
        "records": records,
    }


@app.get("/model/latest")
def latest_model():
    return get_latest_model_meta()


@app.get("/model/download")
def download_latest_model():
    model_path = get_latest_model_path()
    return FileResponse(
        path=model_path,
        media_type="application/octet-stream",
        filename=model_path.name,
    )