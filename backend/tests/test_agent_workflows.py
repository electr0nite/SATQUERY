import io
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.models.schemas import QueryRequest, SnapshotDiscussionRequest, WeatherData
from app.services.cv_detector import cv_detector
from app.services.image_processor import compute_bitemporal_change, process_uploaded_image
from app.services.query_parser import parse_query
from app.services.vision_discussion_service import vision_discussion_service


def png(color=(20, 30, 40), size=(64, 64)):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def client(monkeypatch):
    weather = WeatherData(temperature=28, condition="Partly Cloudy", humidity=62, wind="14 km/h", cloudCover=18,
                          soilMoisture=24.5, uvIndex=6.2, precipitationMm=0, updatedAt="fallback", isLive=False)
    monkeypatch.setattr("app.routes.query.get_live_weather", AsyncMock(return_value=weather))
    monkeypatch.setattr("app.routes.rs_analysis.vision_analyze", AsyncMock(return_value=None))
    return TestClient(app)


def test_parser_routes_and_does_not_invent_dates():
    cases = [
        ("rain in Odisha", "weather", "weather"),
        ("terrain in Odisha", "unsupported", "unsupported"),
        ("water change in Cuttack 2020 to 2025", "change_detection", "water"),
        ("show vegetation in Odisha", "detection", "vegetation"),
        ("show buildings in Odisha", "detection", "built_up"),
        ("show roads in Odisha", "detection", "roads"),
    ]
    for question, task, target in cases:
        parsed = parse_query(QueryRequest(question=question))
        assert (parsed.task, parsed.target) == (task, target)
    parsed = parse_query(QueryRequest(question="vegetation change in Odisha"))
    assert parsed.startDate is None and parsed.endDate is None
    assert parse_query(QueryRequest(question="water change in Cuttack 2020 to 2025")).startDate == "2020"


def test_location_query_does_not_fabricate_observations(client):
    response = client.post("/api/query", json={"question": "vegetation change in Odisha", "location": "India"})
    assert response.status_code == 200
    data = response.json()
    assert data["location"]["regionName"] == "Odisha"
    assert "two comparable" in data["answer"]
    assert data["analysis"]["meanNdvi"] is None
    assert data["analysis"]["confidence"] is None
    assert data["detailed_report"] is None
    assert not data["layers"]["decrease"]["features"]


def test_weather_fallback_not_called_live(client):
    result = client.post("/api/query", json={"question": "weather in Odisha"}).json()
    assert "unavailable" in result["answer"].lower()
    assert not result["weather"]["isLive"]


def test_image_upload_without_model_has_no_fake_metrics(client):
    response = client.post("/api/rs/analyze", data={"question": "count water", "location": "Odisha"},
                           files={"image_1": ("test.png", png(), "image/png")})
    assert response.status_code == 200
    result = response.json()
    assert result["execution_status"] == "Unavailable"
    assert result["selected_models"] == []
    assert result["stats"]["waterBodies"] is None
    assert result["stats"]["meanNdvi"] is None
    assert result["confidence_score"] is None
    assert result["water_polygons"] == []
    assert result["image_1"]["bounds"] is None


def test_image_upload_uses_model_when_available(client, monkeypatch):
    mock = AsyncMock(return_value="Some green areas are visible.")
    monkeypatch.setattr("app.routes.rs_analysis.vision_analyze", mock)
    result = client.post("/api/rs/analyze", data={"location": "Odisha"},
                         files={"image_1": ("test.png", png(), "image/png")}).json()
    assert result["execution_status"] == "Complete"
    assert "green areas" in result["answer"]
    mock.assert_awaited_once()


def test_modes_validation_and_decode(client):
    assert client.post("/api/rs/analyze", data={"analysis_mode": "before_after"}).status_code == 422
    assert client.post("/api/rs/analyze", data={"analysis_mode": "invalid"}).status_code == 422
    assert client.post("/api/rs/analyze", files={"image_1": ("bad.png", b"invalid", "image/png")}).status_code == 422
    files = {"image_1": ("a.png", png()), "image_2": ("b.png", png())}
    assert client.post("/api/rs/analyze", data={"analysis_mode": "optical_sar"}, files=files).status_code == 422
    files = {"image_1": ("a.png", png()), "image_2": ("b.png", png(size=(32, 32)))}
    assert client.post("/api/rs/analyze", data={"analysis_mode": "before_after", "location": "Odisha"}, files=files).status_code == 422


def test_brightness_comparison_does_not_claim_land_cover(client):
    files = {"image_1": ("a.png", png((40, 40, 40))), "image_2": ("b.png", png((42, 42, 42)))}
    result = client.post("/api/rs/analyze", data={"analysis_mode": "before_after", "location": "Odisha"}, files=files).json()
    assert result["bitemporal_change"]["unchanged_pct"] == 100
    assert "not land-cover change detection" in result["answer"]
    assert result["stats"]["vegetationChange"] is None


def test_capture_failure_does_not_generate_fake_image(client, monkeypatch):
    monkeypatch.setattr("app.routes.rs_analysis.satellite_capture_service.capture_place", AsyncMock(return_value={"success": False, "error": "Imagery unavailable"}))
    resp = client.post("/api/rs/analyze", data={"location": "Odisha"})
    assert resp.status_code == 503
    assert resp.json()["detail"] == "Imagery unavailable"


def test_rgb_indices_are_unavailable():
    result = process_uploaded_image(png((30, 130, 20)), "a.png")
    assert result.ndvi_mean is None and result.ndwi_mean is None and result.veg_cover_pct is None
    assert compute_bitemporal_change(png(), png(size=(32, 32)), "a", "b")["success"] is False


def test_vegetation_detector_returns_centers():
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    arr[30:150, 30:150] = [20, 140, 20]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    result = cv_detector.detect_vegetation_clusters(buf.getvalue(), [20, 20.001, 85, 85.001])
    assert result["count"] > 0
    assert len(result["vegetation"][0]["center_latlng"]) == 2


def test_vision_fallback_has_no_made_up_findings(monkeypatch):
    monkeypatch.setattr("app.services.ollama_service.vision_analyze", AsyncMock(return_value=None))
    with TestClient(app) as client:
        result = client.post("/api/snapshot/discuss", json={"query": "water", "location_name": "Odisha", "lat": 20, "lng": 85, "image_data": "test"}).json()
    assert result["detected_features"] == []
    assert "unavailable" in result["vision_summary"].lower()
    assert "No independent spectral validation" in result["spectral_alignment"]


def test_capture_endpoint_failure_and_bounds_validation(client, monkeypatch):
    from app.services.satellite_capture_service import SatelliteCaptureService
    class OfflineClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, *args, **kwargs): raise RuntimeError("offline")
    monkeypatch.setattr("app.services.satellite_capture_service.httpx.AsyncClient", lambda **kwargs: OfflineClient())
    result = client.post("/api/snapshot/capture-bounds", json={"bbox": [20, 21, 85, 86]}).json()
    assert result["success"] is False
    assert "data_url" not in result
    assert client.post("/api/snapshot/capture-bounds", json={"bbox": [21, 20, 85, 86]}).status_code == 422
    assert client.post("/api/snapshot/capture-bounds", json={"bbox": [20, 21, 85, 86], "width": 99999}).status_code == 422


def test_bigearthnet_search_parameterizes_country(tmp_path):
    import duckdb
    from app.services.bigearthnet_service import BigEarthNetService
    path = tmp_path / "patches.parquet"
    con = duckdb.connect()
    con.execute("""COPY (SELECT 'p1' AS patch_id, 's1' AS s1_name, 'Austria' AS country,
                48.0 AS latitude, 12.0 AS longitude, 'Summer' AS season, 'warm' AS climate_zone,
                'forest here' AS input, 'yes' AS output) TO ? (FORMAT PARQUET)""", [str(path)])
    service = BigEarthNetService(str(path))
    assert len(service.search_patches("forest", "Austria")) == 1
    assert service.search_patches("forest", "Austria' OR 1=1 --") == []
    assert service.get_sample_patches("nowhere") == []
    assert BigEarthNetService(str(tmp_path / "missing")).get_dataset_stats().status == "unavailable"


def test_unresolvable_location_does_not_become_india(client, monkeypatch):
    monkeypatch.setattr("app.services.geocoding_service._live_nominatim_geocode", AsyncMock(return_value=None))
    monkeypatch.setattr("app.services.geocoding_service._mappls_geocode", AsyncMock(return_value=None))
    result = client.get("/api/geocode", params={"q": "Unresolvable Test Place"})
    assert result.status_code == 404


def test_rgb_thumbnail_preserves_color():
    import base64
    image = process_uploaded_image(png((30, 130, 20)), "a.png")
    raw = base64.b64decode(image.thumbnail_b64.split(",", 1)[1])
    pixel = Image.open(io.BytesIO(raw)).getpixel((10, 10))
    assert pixel[1] > 100 and pixel[0] < 50
