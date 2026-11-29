"""
Satellite Capture Service
=========================
Exports and captures real high-resolution satellite imagery for any place or coordinates
with Query-Dependent Zoom Calibration and Geographic Boundary Generation.

Calibrated Zoom Scales (as established in SIH Technical Report):
- Buildings / Houses: High zoom (Zoom 17-18, ~350m FOV, delta = 0.0035°)
- Small Ponds / Water Bodies: Medium-High zoom (Zoom 16, ~850m FOV, delta = 0.008°)
- Large Water Bodies / Lakes: Medium-Low zoom (Zoom 14, ~2.5km FOV, delta = 0.025°)
- Roads / Infrastructure: Medium zoom (Zoom 15, ~1.2km FOV, delta = 0.012°)
- Land Use / General: Zoom 15 (~1.5km FOV, delta = 0.015°)
"""

import base64
import io
import httpx
from typing import Any
from PIL import Image

from app.models.schemas import LocationMetadata
from app.services.geocoding_service import resolve_location


def determine_query_zoom_and_delta(query: str) -> tuple[int, float, str]:
    """
    Analyzes user query to return calibrated zoom level, degree delta, and feature category.
    """
    q = query.lower() if query else ""

    # 1. Building / House detection requires high zoom so individual structures are distinct
    if any(w in q for w in ["house", "building", "roof", "structure", "residential", "construction", "shed"]):
        return 17, 0.0035, "buildings"

    # 2. Ponds & small water bodies
    if any(w in q for w in ["pond", "small water", "wetland", "pool", "tank"]):
        return 16, 0.0080, "small_water"

    # 3. Large lakes, rivers, reservoirs, bays
    if any(w in q for w in ["lake", "reservoir", "river", "ocean", "sea", "bay", "flood"]):
        return 14, 0.0250, "large_water"

    # 4. General water bodies
    if "water" in q:
        return 15, 0.0140, "water"

    # 5. Roads & transportation networks
    if any(w in q for w in ["road", "highway", "street", "bridge", "intersection"]):
        return 15, 0.0120, "roads"

    # 6. Vegetation & canopy
    if any(w in q for w in ["vegetation", "forest", "tree", "canopy", "crop", "farm"]):
        return 15, 0.0180, "vegetation"

    # Default overview
    return 15, 0.0150, "overview"




class SatelliteCaptureService:
    """
    Exports high-resolution satellite scenes with calibrated zoom control.
    """

    async def capture_place(
        self,
        place_name: str,
        query: str = "",
        custom_zoom: int | None = None,
    ) -> dict[str, Any]:
        """
        Geocodes a place name, calibrates zoom level based on the query,
        and exports a high-resolution satellite scene.
        """
        loc: LocationMetadata = await resolve_location(place_name, query)
        return await self.capture_bounds(
            bbox=[],
            displayName=loc.displayName,
            lat=loc.lat,
            lng=loc.lng,
            query=query,
            custom_zoom=custom_zoom,
        )

    async def capture_bounds(
        self,
        bbox: list[float],
        displayName: str = "Satellite Scene",
        lat: float = 20.5937,
        lng: float = 78.9629,
        query: str = "",
        custom_zoom: int | None = None,
        width: int = 800,
        height: int = 600,
    ) -> dict[str, Any]:
        """
        Fetches satellite imagery with query-calibrated scale.
        """
        cal_zoom, cal_delta, category = determine_query_zoom_and_delta(query)
        if custom_zoom:
            cal_zoom = custom_zoom
            # Recompute delta for custom zoom
            cal_delta = 0.015 * (2 ** (15 - custom_zoom))

        if bbox and len(bbox) == 4 and (bbox[1] > bbox[0]) and (bbox[3] > bbox[2]):
            south = round(float(bbox[0]), 6)
            north = round(float(bbox[1]), 6)
            west = round(float(bbox[2]), 6)
            east = round(float(bbox[3]), 6)
            lat = round((south + north) / 2.0, 6)
            lng = round((west + east) / 2.0, 6)
            delta = round((north - south) / 2.0, 6)
        else:
            delta = cal_delta
            aspect = width / height  # 800 / 600 = 1.333
            north = round(lat + delta, 6)
            south = round(lat - delta, 6)
            east = round(lng + delta * aspect, 6)
            west = round(lng - delta * aspect, 6)

        # Analysis boundary definition
        analysis_boundary = {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
            "leaflet_bounds": [[south, west], [north, east]],
            "center": [lat, lng],
            "zoom": cal_zoom,
            "category": category,
            "delta_deg": round(delta, 5),
            "bounds": [south, north, west, east],
        }

        # ArcGIS World Imagery Export Map URL (EPSG:4326)
        url = (
            f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
            f"bbox={west:.6f},{south:.6f},{east:.6f},{north:.6f}"
            f"&bboxSR=4326&imageSR=4326&size={width},{height}&format=png32&f=image"
        )

        clean_slug = "".join(c if c.isalnum() else "_" for c in displayName).strip("_")
        filename = f"{clean_slug}_Zoom{cal_zoom}_{category}.png"

        try:
            async with httpx.AsyncClient(timeout=9.0) as client:
                resp = await client.get(url, headers={"User-Agent": "SatQuery-Satellite-Engine/2.0"})
                resp.raise_for_status()
                img_bytes = resp.content
                with Image.open(io.BytesIO(img_bytes)) as image:
                    image.verify()
                data_url = "data:image/png;base64," + base64.b64encode(img_bytes).decode("utf-8")
                return {
                    "success": True, "filename": filename, "data_url": data_url,
                    "raw_bytes": img_bytes, "width": width, "height": height, "format": "PNG",
                    "bounds": [south, north, west, east], "lat": lat, "lng": lng,
                    "displayName": displayName, "zoom": cal_zoom, "category": category,
                    "analysis_boundary": analysis_boundary, "source": "ArcGIS World Imagery",
                }
        except Exception as e:
            print(f"[SatelliteCapture] External fetch failed: {e}")

        return {"success": False, "error": "Satellite imagery could not be acquired. Upload an image or retry later."}


satellite_capture_service = SatelliteCaptureService()
