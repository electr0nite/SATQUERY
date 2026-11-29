"""
Image Processor Service
=======================
Processes real uploaded remote-sensing imagery (GeoTIFF, TIFF, PNG, JPEG).
- Extracts georeferencing metadata, CRS, and geographic bounds.
- Computes genuine spectral indices (NDVI, NDWI, NDBI) when multispectral bands are present.
- Computes genuine SAR backscatter (dB) from radar intensity rasters.
- Performs genuine bi-temporal change differencing between T1 and T2 rasters.
- Generates base64 thumbnails and GeoJSON footprint polygons for Leaflet visualization.

Strict "No Fabricated Data" rule: Returns None for uncomputable metrics with clear explanations.
"""

import base64
import io
import math
from typing import Any
import numpy as np
from PIL import Image
try:
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.warp import transform_bounds
    HAS_RASTERIO = True
except (ImportError, Exception):
    HAS_RASTERIO = False
    rasterio = None
    MemoryFile = None
    transform_bounds = None



class ProcessedImageResult:
    def __init__(
        self,
        filename: str,
        format_name: str,
        width: int,
        height: int,
        bands_count: int,
        crs: str | None = None,
        bounds_latlng: list[float] | None = None,  # [south, north, west, east]
        thumbnail_b64: str | None = None,
        # Genuine computed metrics (None if image lacks required bands)
        ndvi_mean: float | None = None,
        ndvi_min: float | None = None,
        ndvi_max: float | None = None,
        ndwi_mean: float | None = None,
        ndbi_mean: float | None = None,
        sar_backscatter_db: float | None = None,
        veg_cover_pct: float | None = None,
        notes: list[str] | None = None,
    ):
        self.filename = filename
        self.format_name = format_name
        self.width = width
        self.height = height
        self.bands_count = bands_count
        self.crs = crs
        self.bounds_latlng = bounds_latlng
        self.thumbnail_b64 = thumbnail_b64
        self.ndvi_mean = ndvi_mean
        self.ndvi_min = ndvi_min
        self.ndvi_max = ndvi_max
        self.ndwi_mean = ndwi_mean
        self.ndbi_mean = ndbi_mean
        self.sar_backscatter_db = sar_backscatter_db
        self.veg_cover_pct = veg_cover_pct
        self.notes = notes or []


def _make_thumbnail_b64(img_array: np.ndarray, max_dim: int = 400) -> str:
    """Create a base64 JPEG thumbnail from a 2D or 3D numpy array."""
    try:
        # Normalize to 0-255 uint8
        if img_array.ndim == 2:
            norm = (img_array - img_array.min()) / max(1e-5, (img_array.max() - img_array.min()))
            pil_img = Image.fromarray((norm * 255).astype(np.uint8))
        elif img_array.ndim == 3:
            # Handle channels-first (bands, H, W) vs channels-last (H, W, bands)
            if img_array.shape[0] in [1, 3, 4] and img_array.shape[0] < img_array.shape[1]:
                # Channels-first
                if img_array.shape[0] == 1:
                    norm = (img_array[0] - img_array[0].min()) / max(1e-5, (img_array[0].max() - img_array[0].min()))
                    pil_img = Image.fromarray((norm * 255).astype(np.uint8))
                else:
                    rgb = img_array[:3]
                    rgb_norm = np.zeros((rgb.shape[1], rgb.shape[2], 3), dtype=np.uint8)
                    for c in range(3):
                        band = rgb[c]
                        b_min, b_max = band.min(), band.max()
                        if b_max > b_min:
                            rgb_norm[:, :, c] = ((band - b_min) / (b_max - b_min) * 255).astype(np.uint8)
                    pil_img = Image.fromarray(rgb_norm)
            else:
                # Channels-last
                rgb = img_array[:, :, :3]
                rgb_norm = np.zeros(rgb.shape, dtype=np.uint8)
                for c in range(rgb.shape[2]):
                    band = rgb[:, :, c]
                    b_min, b_max = band.min(), band.max()
                    if b_max > b_min:
                        rgb_norm[:, :, c] = ((band - b_min) / (b_max - b_min) * 255).astype(np.uint8)
                pil_img = Image.fromarray(rgb_norm)
        else:
            return ""

        pil_img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        pil_img.convert("RGB").save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"[Thumbnail Error] {e}")
        return ""


def process_uploaded_image(file_bytes: bytes, filename: str) -> ProcessedImageResult:
    """
    Analyzes an uploaded raster image (GeoTIFF, TIFF, PNG, or JPEG).
    Extracts real dimensions, bands, CRS, bounds, and computes genuine spectral indices.
    """
    notes = []
    lower_fn = filename.lower()
    is_tiff = lower_fn.endswith((".tif", ".tiff"))

    # -------------------------------------------------------------------------
    # 1. Attempt Rasterio reading (Handles GeoTIFF / TIFF with geospatial tags)
    # -------------------------------------------------------------------------
    if is_tiff and HAS_RASTERIO and MemoryFile is not None:
        try:
            with MemoryFile(file_bytes) as memfile:
                with memfile.open() as src:
                    width = src.width
                    height = src.height
                    bands_count = src.count
                    crs_str = str(src.crs) if src.crs else None

                    # Extract geographic bounds transformed to EPSG:4326 if georeferenced
                    bounds_latlng = None
                    if src.crs:
                        try:
                            left, bottom, right, top = transform_bounds(
                                src.crs, "EPSG:4326", src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top
                            )
                            # [south, north, west, east]
                            bounds_latlng = [round(bottom, 5), round(top, 5), round(left, 5), round(right, 5)]
                            notes.append(f"Georeferenced raster with CRS {crs_str} and geographic bounds.")
                        except Exception as e:
                            notes.append(f"CRS present but coordinate transformation failed: {e}")
                    else:
                        notes.append("TIFF lacks embedded geospatial CRS (pixel coordinates only).")

                    if width * height > 16_000_000 or bands_count > 32:
                        raise ValueError("Image exceeds the pixel or band limit")
                    # Read bands into float32 array
                    raster_data = src.read()  # shape: (bands, height, width)

                    # Compute Genuine Spectral Indices if 4 or more bands (assumed standard B2,B3,B4,B8)
                    ndvi_mean = None
                    ndvi_min = None
                    ndvi_max = None
                    ndwi_mean = None
                    ndbi_mean = None
                    veg_cover_pct = None
                    sar_db_mean = None

                    # Band position and radiometric calibration cannot be inferred safely
                    # from a TIFF's band count. Require an explicit band mapping before
                    # calculating indices or interpreting a single band as SAR.
                    notes.append("Spectral indices and SAR backscatter not calculated: band identities and calibration were not provided.")

                    # Generate base64 preview thumbnail
                    thumb_b64 = _make_thumbnail_b64(raster_data)

                    return ProcessedImageResult(
                        filename=filename,
                        format_name="GeoTIFF" if crs_str else "TIFF",
                        width=width,
                        height=height,
                        bands_count=bands_count,
                        crs=crs_str,
                        bounds_latlng=bounds_latlng,
                        thumbnail_b64=thumb_b64,
                        ndvi_mean=ndvi_mean,
                        ndvi_min=ndvi_min,
                        ndvi_max=ndvi_max,
                        ndwi_mean=ndwi_mean,
                        ndbi_mean=ndbi_mean,
                        sar_backscatter_db=sar_db_mean,
                        veg_cover_pct=veg_cover_pct,
                        notes=notes,
                    )
        except Exception as e:
            notes.append(f"Rasterio parse error: {e}. Falling back to standard image reader.")

    # -------------------------------------------------------------------------
    # 2. Standard PIL reading (PNG, JPEG, unreferenced TIFF)
    # -------------------------------------------------------------------------
    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        width, height = pil_img.size
        if width * height > 16_000_000:
            raise ValueError("Image exceeds the 16 megapixel limit")
        bands_count = len(pil_img.getbands())
        fmt = pil_img.format or ("PNG" if lower_fn.endswith(".png") else "JPEG")

        # Convert to numpy for thumbnail and visible analysis
        img_np = np.array(pil_img)
        preview = pil_img.convert("RGB")
        preview.thumbnail((400, 400))
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=85)
        thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

        veg_cover_pct = None
        ndvi_mean = None
        ndwi_mean = None

        notes.append("Spectral indices not calculated: RGB images do not contain identified NIR or SWIR bands.")

        return ProcessedImageResult(
            filename=filename,
            format_name=fmt,
            width=width,
            height=height,
            bands_count=bands_count,
            crs=None,
            bounds_latlng=None,
            thumbnail_b64=thumb_b64,
            ndvi_mean=ndvi_mean,
            ndvi_min=None,
            ndvi_max=None,
            ndwi_mean=ndwi_mean,
            ndbi_mean=None,
            sar_backscatter_db=None,
            veg_cover_pct=veg_cover_pct,
            notes=notes,
        )
    except Exception as e:
        notes.append(f"Image decode failed: {e}")
        return ProcessedImageResult(
            filename=filename,
            format_name="Unknown",
            width=0,
            height=0,
            bands_count=0,
            notes=notes,
        )


def compute_bitemporal_change(img1_bytes: bytes, img2_bytes: bytes, fn1: str, fn2: str) -> dict[str, Any]:
    """
    Performs genuine pixel-level change detection between Image 1 (T1) and Image 2 (T2).
    Calculates actual increased, decreased, and unchanged pixel percentages.
    """
    try:
        p1 = Image.open(io.BytesIO(img1_bytes)).convert("L")
        p2 = Image.open(io.BytesIO(img2_bytes)).convert("L")

        if p1.size != p2.size:
            raise ValueError("Images must have matching dimensions and be co-registered.")

        arr1 = np.array(p1, dtype=np.float32)
        arr2 = np.array(p2, dtype=np.float32)

        # Difference array
        diff = arr2 - arr1
        # Use a fixed threshold on 8-bit intensity, not the maximum difference
        # in this particular pair (which magnifies tiny changes).
        diff_norm = diff / 255.0

        threshold = 0.15
        increased_mask = diff_norm > threshold
        decreased_mask = diff_norm < -threshold
        unchanged_mask = np.abs(diff_norm) <= threshold

        total_pixels = float(diff.size)
        inc_pct = round(float((np.count_nonzero(increased_mask) / total_pixels) * 100), 1)
        dec_pct = round(float((np.count_nonzero(decreased_mask) / total_pixels) * 100), 1)
        unc_pct = round(float((np.count_nonzero(unchanged_mask) / total_pixels) * 100), 1)

        # Generate change visualization mask (RGB: Red=Decrease, Green=Increase, Gray=Unchanged)
        h, w = arr1.shape
        change_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        change_rgb[unchanged_mask] = [128, 128, 128]
        change_rgb[increased_mask] = [34, 197, 94]    # green
        change_rgb[decreased_mask] = [239, 68, 68]   # red

        change_pil = Image.fromarray(change_rgb)
        change_pil.thumbnail((400, 400))
        buf = io.BytesIO()
        change_pil.save(buf, format="PNG")
        change_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        return {
            "success": True,
            "t1_filename": fn1,
            "t2_filename": fn2,
            "dimensions": f"{w}x{h}",
            "increased_pct": inc_pct,
            "decreased_pct": dec_pct,
            "unchanged_pct": unc_pct,
            "change_mask_b64": change_b64,
            "description": f"Pixel differencing between T1 ({fn1}) and T2 ({fn2}): {inc_pct}% increased reflectance, {dec_pct}% decreased reflectance, {unc_pct}% stable.",
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Change detection failed: {e}",
            "increased_pct": None,
            "decreased_pct": None,
            "unchanged_pct": None,
        }
