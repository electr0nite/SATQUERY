"""Routing for location-only queries.

A location is not an observation.  Do not generate measurements or model traces
until an actual image or other measurement is supplied.
"""
from app.models.schemas import AnalysisStats, LocationMetadata, ParsedQueryIntent, WeatherData
from app.services.geojson_service import build_dynamic_layers


class AgentControllerOutput:
    def __init__(self, answer, analysis, layers, highlights, bigearthnet=None, detailed_report=None):
        self.answer = answer
        self.analysis = analysis
        self.layers = layers
        self.highlights = highlights
        self.bigearthnet = bigearthnet
        self.detailed_report = detailed_report


class AgenticAIController:
    def process_query(self, intent: ParsedQueryIntent, loc: LocationMetadata, weather: WeatherData) -> AgentControllerOutput:
        if intent.task == "weather":
            if weather.isLive:
                answer = (f"Weather for {loc.displayName}: {weather.temperature}°C, {weather.condition}, "
                          f"humidity {weather.humidity}%. Source: Open-Meteo ({weather.updatedAt}).")
            else:
                answer = (f"Live weather is unavailable for {loc.displayName}. The weather panel shows "
                          "a fallback estimate, not a current observation.")
        elif intent.task == "change_detection":
            answer = (f"Change in {loc.displayName} cannot be determined from a location alone. "
                      "Provide two comparable, co-registered images from the requested dates.")
        elif intent.task == "unsupported":
            answer = (f"No imagery was analyzed for {loc.displayName}. Ask about a supported feature "
                      "or upload an image for analysis.")
        else:
            answer = (f"No satellite imagery was analyzed for {loc.displayName}. "
                      "Upload imagery or capture the map view to inspect this question. "
                      "Spectral indices require appropriately identified multispectral bands.")
        stats = AnalysisStats(
            evidence=["Location-only request: no satellite imagery or trained model was analyzed."],
            aiWorkflow="location_only",
        )
        return AgentControllerOutput(answer, stats, build_dynamic_layers(loc, []), [loc.displayName])


agent_controller = AgenticAIController()
