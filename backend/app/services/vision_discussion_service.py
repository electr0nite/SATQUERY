"""Snapshot discussion using the configured Ollama models when available."""
import uuid
from datetime import datetime, timezone
from app.models.schemas import DiscussionMessage, SnapshotDiscussionRequest, SnapshotDiscussionResponse
from app.services import ollama_service


class VisionDiscussionService:
    async def discuss_snapshot(self, req: SnapshotDiscussionRequest) -> SnapshotDiscussionResponse:
        now = datetime.now(timezone.utc).isoformat()
        coords = f"{abs(req.lat):.4f}° {'N' if req.lat >= 0 else 'S'}, {abs(req.lng):.4f}° {'E' if req.lng >= 0 else 'W'}"
        query = req.follow_up_question or req.query
        supplied = req.indices or {}
        context = ", ".join(f"{k}: {v}" for k, v in supplied.items()) or "No spectral measurements supplied"
        vision = await ollama_service.vision_analyze(req.image_data, query, req.location_name, context) if req.image_data else None
        messages = []
        if vision:
            messages.append(DiscussionMessage(speaker="Ollama vision model", role="vision_model", message=vision, timestamp=now))
            summary = vision
        else:
            summary = ("No image was supplied." if not req.image_data else
                       "Vision analysis is unavailable. Check that Ollama and the configured vision model are running.")
            messages.append(DiscussionMessage(speaker="Analysis status", role="analyst", message=summary, timestamp=now))
        return SnapshotDiscussionResponse(
            snapshot_id=f"snap-{uuid.uuid4().hex[:8]}", location_name=req.location_name,
            coordinates=coords, zoom_level=req.zoom, analysis_timestamp=now,
            vision_summary=summary, detailed_discussion=messages, detected_features=[],
            spectral_alignment="No independent spectral validation was performed. " + context,
            recommendations=["Verify model observations against source imagery and independent data."],
        )


vision_discussion_service = VisionDiscussionService()
