import re
from app.models.schemas import ParsedQueryIntent, QueryRequest, TaskType, TargetType
from app.services.geocoding_service import INDIA_REGIONS


def parse_query(request: QueryRequest) -> ParsedQueryIntent:
    question = request.question.strip()
    q_lower = question.lower()

    # 1. Extract years
    start_date, end_date = extract_year_range(q_lower)

    # 2. Detect location inside question text if not explicitly provided or if "India" was generic
    detected_loc = extract_location_name(q_lower, request.location)

    # 3. Detect intent & keywords
    task: TaskType = "unsupported"
    target: TargetType = "unsupported"
    highlights: list[str] = []

    if detected_loc:
        highlights.append(detected_loc.title())

    if start_date:
        highlights.append(start_date)
    if end_date:
        highlights.append(end_date)

    def mentions(*terms: str) -> bool:
        return any(re.search(r"\b" + re.escape(term) + r"\b", q_lower) for term in terms)

    change = mentions("change", "changed", "loss", "lost", "increase", "increased", "decrease", "decreased", "growth", "expansion", "deforestation", "sprawl")
    if mentions("weather", "temperature", "climate", "rainfall", "rain", "humidity", "wind", "cloud"):
        task, target = "weather", "weather"
        highlights.append("weather")
    elif mentions("water", "pond", "ponds", "lake", "lakes", "river", "rivers", "wetland", "reservoir", "dam", "canal"):
        task, target = ("change_detection" if change else "proximity"), "water"
        highlights.append("water bodies")
    elif mentions("ndvi", "ndwi", "ndbi", "spectral index", "greenness", "chlorophyll"):
        task, target = "index", ("water" if mentions("ndwi") else "built_up" if mentions("ndbi") else "vegetation")
        highlights.append("spectral index")
    elif mentions("road", "roads", "highway", "expressway", "corridor", "transport"):
        task, target = ("change_detection" if change else "detection"), "roads"
        highlights.append("road network")
    elif mentions("built", "built-up", "building", "buildings", "settlement", "urban", "construction", "concrete", "infrastructure"):
        task, target = ("change_detection" if change else "detection"), "built_up"
        highlights.append("built-up area")
    elif mentions("vegetation", "forest", "canopy", "deforestation", "green cover", "trees"):
        task, target = ("change_detection" if change else "detection"), "vegetation"
        highlights.append("vegetation")
    elif mentions("describe", "caption", "image", "imagery", "satellite"):
        task, target = "vqa", "unsupported"
        highlights.append("satellite analysis")
    else:
        highlights.append("satellite analysis")

    return ParsedQueryIntent(
        task=task,
        target=target,
        startDate=start_date,
        endDate=end_date,
        location=detected_loc or request.location,
        detectedLocation=detected_loc,
        highlights=list(dict.fromkeys(highlights)),
    )


def extract_location_name(q_lower: str, default_location: str) -> str | None:
    # 1. Match known Indian locations using word boundaries (longest key first)
    for key in sorted(INDIA_REGIONS.keys(), key=len, reverse=True):
        if key == "india":
            continue
        if re.search(r"\b" + re.escape(key) + r"\b", q_lower):
            return INDIA_REGIONS[key]["regionName"]

    if re.search(r"\b(?:in|near|around|at|for|across)\s+india\b", q_lower):
        return "India"

    # 3. Regex patterns for prepositions: "in Mumbai", "near Bengaluru", "of Delhi", "around Jaipur"
    match = re.search(r"\b(?:in|near|around|at|for|across)\s+([a-zA-Z\s]{3,25})\b", q_lower)
    if match:
        candidate = match.group(1).strip()
        cand_clean = re.sub(
            r"\b(this|the|area|region|city|village|vegetation|water|bodies|construction|expansion|roads|canopy|forest|ndvi|image|imagery|map|view|scene|current|selected)\b",
            "",
            candidate,
            flags=re.I,
        ).strip()
        if len(cand_clean) >= 3:
            return cand_clean.title()

    if default_location and default_location.lower() not in ["india", "all"]:
        return default_location

    # 4. If query is a direct place name (e.g. "Kochi" or "Surat")
    if re.fullmatch(r"[a-z]{3,}", q_lower) and q_lower not in {"weather", "rain", "vegetation", "water", "buildings", "ndvi", "ndwi", "ndbi"}:
        return q_lower.title()

    return None


def extract_year_range(question: str) -> tuple[str | None, str | None]:
    years = re.findall(r"(20\d{2})", question)
    if len(years) >= 2:
        return years[0], years[1]
    if len(years) == 1:
        return years[0], None
    return None, None
