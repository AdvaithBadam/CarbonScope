"""Human-readable feedback built from the structured results.

Deterministic: the same input always gives the same text. No external AI service is used.
Every section is labelled with its basis, so readers can tell which statements come from:
- observed_satellite   what the satellite measurements show
- model_prediction     what the trained classifier predicts (not field-verified)
- methodology_check    what the implemented rules found
- missing_information  documents or evidence still required
- scoring_reason       why the traffic light was given
- assumption           simplifications the screen depends on
- disclaimer           what the result does not mean
"""

from .. import config

TREND_WORDS = {
    "increasing": "increasing over the year",
    "decreasing": "decreasing over the year",
    "stable": "no clear change over the year",
    "insufficient_data": "could not be determined (too few usable months)",
}

CLASS_NAMES = {
    "tree_cover": "tree cover",
    "shrubland": "shrubland",
    "grassland": "grassland",
    "cropland": "cropland",
    "built_up": "built-up land",
    "bare_sparse": "bare or sparsely vegetated land",
    "snow_ice": "snow or ice",
    "permanent_water": "permanent water",
    "herbaceous_wetland": "herbaceous wetland",
    "mangroves": "mangroves",
    "moss_lichen": "moss and lichen",
}

STATUS_WORDS = {
    "pass": "passed",
    "fail": "failed",
    "review": "needs review",
    "unresolved": "not assessed",
}


def _pct(share):
    return f"{share * 100:.0f}%"


def _section(heading, basis, lines):
    return {"heading": heading, "basis": basis, "lines": list(lines)}


def build_feedback(result):
    """Build the feedback from the assembled screening result (see screening.screen_land)."""
    sections = []
    scoring = result["scoring"]
    landcover = result["landcover"]
    trends = result["trends"]
    rules = result["rules"]
    data = result["data_quality"]

    sections.append(_section("Result", "methodology_check", [
        f"Preliminary traffic light: {scoring['traffic_light'].upper()} (score {scoring['score']} out of 100).",
        scoring["summary"],
    ]))

    if result["status"] == "no_satellite_data":
        sat_lines = [
            f"No sample point in the parcel had usable Sentinel-2 data for {result['meta']['year']}, "
            "so no land-cover or trend result was produced.",
        ]
    else:
        sat_lines = [
            f"Sentinel-2 values were usable at {data['points_used']} of {data['points_requested']} "
            f"random points in the parcel for {result['meta']['year']}.",
            f"Vegetation (NDVI) trend over the year: {TREND_WORDS.get(trends['ndvi'], trends['ndvi'])}.",
            f"Water (NDWI) trend over the year: {TREND_WORDS.get(trends['ndwi'], trends['ndwi'])}.",
        ]
    sections.append(_section("What the satellite data shows", "observed_satellite", sat_lines))

    if landcover["fractions"]:
        model_lines = ["Share of points the classifier assigned to each land type:"]
        for name, share in landcover["fractions"].items():
            model_lines.append(f"- {CLASS_NAMES.get(name, name)}: {_pct(share)}")
        model_lines.append(
            "The classifier was trained on ESA WorldCover labels, not on field checks. "
            "Treat these shares as estimates."
        )
    else:
        model_lines = ["No land-cover shares were produced because no points had usable data."]
    sections.append(_section("Land-cover estimate", "model_prediction", model_lines))

    check_lines = []
    for check in rules["checks"]:
        check_lines.append(f"- {check['title']}: {STATUS_WORDS.get(check['status'], check['status'])}. {check['explanation']}")
    sections.append(_section("Methodology checks (BM FR05.002)", "methodology_check", check_lines))

    missing_lines = [
        f"- {item['description']} ({item['reference']})" for item in rules["missing_requirements"]
    ]
    sections.append(_section("Information still missing", "missing_information", missing_lines))

    reason_lines = [f"- {reason['text']}" for reason in scoring["reasons"]]
    if not reason_lines:
        reason_lines = ["- No checks raised a concern in the automated screen."]
    reason_lines.append(f"- {scoring['basis']}")
    sections.append(_section("Why this traffic light", "scoring_reason", reason_lines))

    assumption_lines = [
        f"- Satellite data: Sentinel-2 surface reflectance ({config.S2_COLLECTION}), cloud-masked with SCL, "
        "one median composite per month.",
        f"- Labels: ESA WorldCover {config.WORLDCOVER_YEAR} is used as training labels for {result['meta']['year']} features.",
        "- Points are random, so the shares describe the sampled points, not every pixel.",
        "- Thresholds for indicators and scores are provisional until the team confirms them.",
    ]
    sections.append(_section("Assumptions", "assumption", assumption_lines))

    sections.append(_section("Limitations and disclaimers", "disclaimer", [
        *[f"- {text}" for text in result["limitations"]],
        *[f"- {text}" for text in result["disclaimers"]],
    ]))

    text_parts = []
    for section in sections:
        text_parts.append(section["heading"])
        text_parts.extend(section["lines"])
        text_parts.append("")
    return {
        "summary": scoring["summary"],
        "sections": sections,
        "text": "\n".join(text_parts).rstrip() + "\n",
    }


__all__ = ["build_feedback"]
