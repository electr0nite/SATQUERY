import html2canvas from "html2canvas";

export interface SatelliteCaptureResult {
  success: boolean;
  filename: string;
  dataUrl: string;
  width: number;
  height: number;
  format: string;
  bounds?: [number, number, number, number];
  lat?: number;
  lng?: number;
  displayName?: string;
  source?: string;
}

/**
 * Fetch a genuine high-resolution satellite scene for any searched place via backend export proxy.
 */
export async function capturePlaceSatelliteImage(placeName: string): Promise<SatelliteCaptureResult> {
  try {
    const resp = await fetch("/api/snapshot/capture-place", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ place: placeName }),
    });
    if (resp.ok) {
      const data = await resp.json();
      if (!data.success || !data.data_url) throw new Error(data.error || "Imagery unavailable");
      return {
        success: true,
        filename: data.filename || `${placeName.replace(/[^a-zA-Z0-9_-]/g, "_")}_Satellite.png`,
        dataUrl: data.data_url,
        width: data.width || 800,
        height: data.height || 600,
        format: data.format || "PNG",
        bounds: data.bounds,
        lat: data.lat,
        lng: data.lng,
        displayName: data.displayName || placeName,
        source: data.source || "ArcGIS World Imagery Satellite",
      };
    }
  } catch (err) {
    console.warn("Backend satellite capture request failed, capture unavailable:", err);
  }

  throw new Error("Satellite imagery could not be captured. Upload an image or retry.");
}

/**
 * Fetch a genuine high-resolution satellite scene for a geographic bounding box via backend proxy.
 */
export async function captureBoundsSatelliteImage(
  bbox: [number, number, number, number],
  displayName = "Selected Area",
  lat = 20.5937,
  lng = 78.9629,
  custom_zoom?: number,
  width?: number,
  height?: number
): Promise<SatelliteCaptureResult> {
  try {
    const resp = await fetch("/api/snapshot/capture-bounds", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bbox,
        displayName,
        lat,
        lng,
        custom_zoom,
        width: width || 800,
        height: height || 600,
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      if (!data.success || !data.data_url) throw new Error(data.error || "Imagery unavailable");
      return {
        success: true,
        filename: data.filename || `Selected_Area_Satellite.png`,
        dataUrl: data.data_url,
        width: data.width || 800,
        height: data.height || 600,
        format: data.format || "PNG",
        bounds: data.bounds,
        lat: data.lat,
        lng: data.lng,
        displayName: data.displayName || displayName,
        source: data.source || "ArcGIS World Imagery Satellite",
      };
    }
  } catch (err) {
    console.warn("Backend bounds capture failed, capture unavailable:", err);
  }

  throw new Error("Satellite imagery could not be captured. Upload an image or retry.");
}

/**
 * Capture a screenshot of the Leaflet map container.
 * Uses html2canvas with CORS support and fallback image synthesis.
 */
export async function captureMapSnapshot(
  elementId = "satquery-map-element",
  _fallbackMeta?: { displayName: string; lat: number; lng: number }
): Promise<string> {
  const element = document.querySelector(".satellite-map") || document.getElementById(elementId);

  if (element) {
    try {
      const canvas = await html2canvas(element as HTMLElement, {
        useCORS: true,
        allowTaint: false,
        logging: false,
        backgroundColor: "#0F172A",
        scale: 1.25,
        ignoreElements: (el: Element) => {
          // ignore map navigation toolbar, compass, and UI controls from screenshot
          return (
            el.classList.contains("map-toolbar") ||
            el.classList.contains("compass") ||
            el.classList.contains("leaflet-control-container") ||
            el.classList.contains("center-mode-switch-bar")
          );
        },
      });

      const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
      if (dataUrl && dataUrl.length > 2000) {
        return dataUrl;
      }
    } catch (err) {
      console.warn("Direct html2canvas capture had CORS restrictions on some tiles, capture unavailable:", err);
    }
  }

  throw new Error("Map capture failed. Upload an image or retry.");
}

/**
 * Convert base64 dataURL to browser File object for uploading.
 */
export function dataUrlToFile(dataUrl: string, filename: string): File {
  const arr = dataUrl.split(",");
  const mimeMatch = arr[0].match(/:(.*?);/);
  const mime = mimeMatch ? mimeMatch[1] : "image/jpeg";
  const bstr = atob(arr[1]);
  let n = bstr.length;
  const u8arr = new Uint8Array(n);
  while (n--) {
    u8arr[n] = bstr.charCodeAt(n);
  }
  return new File([u8arr], filename, { type: mime });
}

