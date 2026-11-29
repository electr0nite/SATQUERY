"""Image analysis endpoint. Never substitute location-based values for observations."""
import base64
from typing import Literal
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.models.schemas import AnalysisStats, RemoteSensingAnalysisResponse, UploadedImageMetadata
from app.services.geocoding_service import resolve_location
from app.services.image_processor import process_uploaded_image, compute_bitemporal_change
from app.services.ollama_service import vision_analyze, VISION_MODEL
from app.services.satellite_capture_service import satellite_capture_service

router = APIRouter(prefix="/api/rs", tags=["remote-sensing"])
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


async def _read_image(upload: UploadFile):
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 20 MB limit.")
    result = process_uploaded_image(data, upload.filename or "image")
    if not result.width or not result.height:
        raise HTTPException(422, "Could not decode the uploaded image. Use a valid PNG, JPEG or TIFF.")
    return data, result


def _metadata(image):
    return UploadedImageMetadata(filename=image.filename, format=image.format_name, width=image.width,
        height=image.height, bands=image.bands_count, crs=image.crs, bounds=image.bounds_latlng,
        thumbnail=image.thumbnail_b64, notes=image.notes)


@router.post("/analyze", response_model=RemoteSensingAnalysisResponse)
async def analyze_remote_sensing(
    question: str = Form(default="Analyze this image."),
    analysis_mode: Literal["single_image", "optical_sar", "before_after"] = Form(default="single_image"),
    location: str = Form(default="India"),
    image_1: UploadFile | None = File(default=None),
    image_2: UploadFile | None = File(default=None),
) -> RemoteSensingAnalysisResponse:
    if analysis_mode != "single_image" and (not image_1 or not image_2):
        raise HTTPException(422, "This mode requires two images.")
    if analysis_mode == "optical_sar":
        raise HTTPException(422, "Optical-SAR fusion is not implemented; calibrated, co-registered data is required.")

    loc = await resolve_location(location, question)
    if image_1 and image_1.filename:
        data1, proc1 = await _read_image(image_1)
    else:
        snap = await satellite_capture_service.capture_place(loc.displayName, query=question)
        if not snap.get("success"):
            raise HTTPException(503, snap.get("error", "Satellite imagery unavailable."))
        data1 = snap["raw_bytes"]
        proc1 = process_uploaded_image(data1, snap["filename"])
        if not proc1.width:
            raise HTTPException(502, "Satellite imagery provider returned an invalid image.")
        proc1.bounds_latlng = snap["bounds"]
        proc1.crs = "EPSG:4326"
        proc1.notes.append("Bounds supplied by the imagery provider.")

    meta1 = _metadata(proc1)
    meta2 = None
    change = None
    models = []
    if analysis_mode == "before_after":
        data2, proc2 = await _read_image(image_2)
        meta2 = _metadata(proc2)
        if (proc1.width, proc1.height) != (proc2.width, proc2.height):
            raise HTTPException(422, "Images must have matching dimensions and be co-registered.")
        if proc1.bounds_latlng and proc2.bounds_latlng and (proc1.crs != proc2.crs or proc1.bounds_latlng != proc2.bounds_latlng):
            raise HTTPException(422, "Images must have matching CRS and geographic bounds.")
        change = compute_bitemporal_change(data1, data2, proc1.filename, proc2.filename)
        if not change.get("success"):
            raise HTTPException(422, change.get("error", "Could not compare images."))
        answer = (f"Pixel brightness comparison: {change['increased_pct']}% brighter, "
                  f"{change['decreased_pct']}% darker and {change['unchanged_pct']}% unchanged. "
                  "This is not land-cover change detection; illumination, registration and seasonal differences can affect it. "
                  "Verify that the images are co-registered and comparable.")
        task = "Pixel brightness comparison"
        models = ["Fixed-threshold pixel differencing"]
        status = "Complete"
    else:
        # Use a decoded thumbnail, so even TIFF input is passed as a supported JPEG to Ollama.
        vision = await vision_analyze(proc1.thumbnail_b64 or base64.b64encode(data1).decode(), question, loc.displayName)
        task = "Image visual question answering"
        if vision:
            models = [VISION_MODEL]
            answer = vision + "\n\nModel observations are unverified; check them against the source image."
            status = "Complete"
        else:
            answer = ("Image loaded, but visual analysis is unavailable. Start Ollama with the configured vision model "
                      "and retry. No objects or spectral indices were inferred.")
            status = "Unavailable"

    notes = proc1.notes + ["No calibrated confidence score or independently validated object counts are available."]
    return RemoteSensingAnalysisResponse(
        detected_task=task, selected_models=models, execution_status=status,
        confidence_score=None, confidence_status="Not available", question=question, answer=answer,
        analysis_mode=analysis_mode, image_1=meta1, image_2=meta2,
        stats=AnalysisStats(evidence=notes, calculationNotes=notes, aiWorkflow=task),
        bitemporal_change=change, location=loc,
    )
