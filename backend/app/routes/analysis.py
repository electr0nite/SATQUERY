from fastapi import APIRouter
from app.models.schemas import AnalysisRequest, AnalysisResponse
from app.services.geocoding_service import resolve_location
from app.services.geojson_service import build_dynamic_layers

router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/analysis", response_model=AnalysisResponse)
async def run_geospatial_analysis(request: AnalysisRequest) -> AnalysisResponse:
    loc = await resolve_location(request.location)
    from app.models.schemas import AnalysisStats
    stats = AnalysisStats(evidence=["No imagery supplied; satellite metrics are unavailable."], aiWorkflow="location_only")
    layers = build_dynamic_layers(loc, [])
    summary = "No imagery supplied. Upload suitable imagery to calculate satellite metrics."
    return AnalysisResponse(
        location=loc,
        stats=stats,
        layers=layers,
        summary=summary,
    )
