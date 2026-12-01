"""Methodology-based checks for a parcel, and the documents still needed.

Each check has one of these statuses:
- pass        the check was run and no problem was found
- fail        the check was run and the parcel does not meet it
- review      the satellite data raises a concern that a person must review
- unresolved  the check cannot be done from satellite data or from the documents in this repository

Only the wetland check can fail, and it does so only on a satellite indicator with a provisional threshold.
Nothing here is an official eligibility decision. See the limitations in the result.
"""

from .. import config
from . import references as ref

PASS, FAIL, REVIEW, UNRESOLVED = "pass", "fail", "review", "unresolved"

# Documents and information that the methodology requires but that this module does not have.
# source says whether the requirement comes from the methodology text or from the team.
MISSING_REQUIREMENTS = [
    {
        "id": "doc.tool_applicability",
        "description": "Evidence that the adopted tools BM-T-AR-001 to BM-T-AR-006 apply to the project.",
        "reference": ref.FR05_002_TOOLS,
        "source": "methodology",
    },
    {
        "id": "doc.additionality",
        "description": "Baseline scenario and additionality demonstration (BM-T-AR-001).",
        "reference": ref.FR05_002_ADDITIONALITY,
        "source": "methodology",
    },
    {
        "id": "doc.baseline_stratification",
        "description": "Baseline vegetation types and crown cover, for stratifying the parcel.",
        "reference": ref.FR05_002_STRATIFICATION,
        "source": "methodology",
    },
    {
        "id": "doc.planting_plan",
        "description": "Project planting or management plan.",
        "reference": ref.FR05_002_PLANTING_PLAN,
        "source": "methodology",
    },
    {
        "id": "doc.soil",
        "description": "Soil type, whether the soil is organic or has high baseline organic carbon, and the planned soil disturbance (must stay at or below 10% where this applies).",
        "reference": ref.FR05_002_SOIL,
        "source": "methodology",
    },
    {
        "id": "doc.biomass_data",
        "description": "Tree and shrub biomass data and precision as required by BM-T-AR-004.",
        "reference": ref.FR05_002_BIOMASS,
        "source": "methodology",
    },
    {
        "id": "doc.monitoring_plan",
        "description": "Monitoring plan that verifies the applicability conditions; data kept for at least two years after the crediting period.",
        "reference": ref.FR05_002_MONITORING,
        "source": "methodology",
    },
    {
        "id": "doc.inventory_practices",
        "description": "Forest inventory and management practices recorded in the project design document.",
        "reference": ref.FR05_002_PDD_PRACTICES,
        "source": "methodology",
    },
    {
        "id": "doc.historical_evidence",
        "description": "Historical land-use evidence. Satellite data cannot establish historical eligibility on its own.",
        "reference": ref.TEAM_SYNOPSIS,
        "source": "team",
    },
]


def _check(check_id, title, kind, status, explanation, basis, reference=None, evidence=None):
    return {
        "id": check_id,
        "title": title,
        "kind": kind,              # project_scope | methodology | screening_indicator | data_quality | team_requirement
        "status": status,
        "explanation": explanation,
        "basis": basis,            # what the status is based on
        "reference": reference,    # verified clause, or None
        "evidence": evidence or {},
    }


def _pct(value):
    return f"{value * 100:.1f}%"


def evaluate_rules(parcel, landcover):
    """Run the implemented checks.

    parcel: a ValidatedParcel (from validate_parcel).
    landcover: {"fractions": {...}, "points_used": int, "points_requested": int}.
    """
    fractions = landcover.get("fractions", {})
    points_used = int(landcover.get("points_used", 0))
    points_requested = int(landcover.get("points_requested", 0)) or 1
    has_data = points_used > 0
    coverage = points_used / points_requested

    wetland_share = fractions.get("permanent_water", 0.0) + fractions.get("herbaceous_wetland", 0.0)
    mangrove_share = fractions.get("mangroves", 0.0)
    tree_share = fractions.get("tree_cover", 0.0)

    checks = []

    checks.append(_check(
        "scope.karnataka", "Parcel is inside the project area (Karnataka)", "project_scope", PASS,
        "The parcel passed the boundary check in the GeoJSON validation.",
        basis="coordinate check (approximate Karnataka bounding box)",
        evidence={"bbox": list(parcel.bbox), "area_km2": round(parcel.area_km2, 4)},
    ))

    if not has_data:
        wetland_status = UNRESOLVED
        wetland_text = "No usable satellite data, so the wetland indicator could not be checked."
    elif wetland_share >= config.WETLAND_FAIL_SHARE:
        wetland_status = FAIL
        wetland_text = (f"{_pct(wetland_share)} of sampled points are permanent water or herbaceous wetland, "
                        f"at or above the provisional fail threshold of {_pct(config.WETLAND_FAIL_SHARE)}. "
                        "BM FR05.002 excludes wetland land.")
    elif wetland_share >= config.WETLAND_REVIEW_SHARE:
        wetland_status = REVIEW
        wetland_text = (f"{_pct(wetland_share)} of sampled points are permanent water or herbaceous wetland, "
                        f"at or above the provisional review threshold of {_pct(config.WETLAND_REVIEW_SHARE)}. "
                        "A person must confirm the land is not wetland.")
    else:
        wetland_status = PASS
        wetland_text = (f"{_pct(wetland_share)} of sampled points are permanent water or herbaceous wetland, "
                        "below the provisional review threshold. The BEE definition of wetland was not found "
                        "in the documents available here, so this is only a satellite indicator.")
    checks.append(_check(
        "methodology.not_wetland", "Land is not wetland", "screening_indicator", wetland_status, wetland_text,
        basis="satellite indicator with provisional thresholds (WorldCover classes)",
        reference=ref.FR05_002_WETLAND,
        evidence={"wetland_share": round(wetland_share, 4)},
    ))

    if not has_data:
        mangrove_status, mangrove_text = UNRESOLVED, "No usable satellite data, so the mangrove indicator could not be checked."
    elif mangrove_share >= config.MANGROVE_REVIEW_SHARE:
        mangrove_status = REVIEW
        mangrove_text = (f"{_pct(mangrove_share)} of sampled points are mangrove. BM FR05.001 covers degraded "
                         "mangrove habitats, so a reviewer must decide which methodology applies.")
    else:
        mangrove_status = PASS
        mangrove_text = f"{_pct(mangrove_share)} of sampled points are mangrove, below the provisional threshold."
    checks.append(_check(
        "methodology.mangrove_scope", "Parcel is not a mangrove habitat that needs BM FR05.001",
        "screening_indicator", mangrove_status, mangrove_text,
        basis="satellite indicator with a provisional threshold",
        reference=f"{ref.FR05_001_SCOPE}; {ref.FR05_001_APPLICABILITY}",
        evidence={"mangrove_share": round(mangrove_share, 4)},
    ))

    checks.append(_check(
        "methodology.soil_disturbance", "Soil disturbance is at most 10% on organic or high-SOC land",
        "methodology", UNRESOLVED,
        "Soil type and planned soil disturbance are needed. Satellite data does not show either.",
        basis="not assessable from satellite data", reference=ref.FR05_002_SOIL,
    ))
    checks.append(_check(
        "methodology.tools", "Applicability conditions of the adopted tools are met",
        "methodology", UNRESOLVED,
        "The tools BM-T-AR-001 to BM-T-AR-006 are referenced by the methodology but are not in this repository.",
        basis="tool documents not available", reference=ref.FR05_002_TOOLS,
    ))
    checks.append(_check(
        "methodology.additionality", "Baseline scenario and additionality",
        "methodology", UNRESOLVED,
        "Requires BM-T-AR-001, which is not in this repository.",
        basis="tool document not available", reference=ref.FR05_002_ADDITIONALITY,
    ))

    checks.append(_check(
        "team.historical_evidence", "Historical land-use evidence",
        "team_requirement", UNRESOLVED,
        "Satellite observations cannot establish historical eligibility. Historical evidence must be provided separately.",
        basis="team requirement", reference=ref.TEAM_SYNOPSIS,
    ))

    if not has_data:
        coverage_status = REVIEW
        coverage_text = "No sample point had usable satellite data for this year."
    elif coverage >= config.MIN_DATA_COVERAGE:
        coverage_status = PASS
        coverage_text = f"{points_used} of {points_requested} sample points had usable data ({_pct(coverage)})."
    else:
        coverage_status = REVIEW
        coverage_text = (f"Only {points_used} of {points_requested} sample points had usable data ({_pct(coverage)}); "
                         f"below the provisional minimum of {_pct(config.MIN_DATA_COVERAGE)}.")
    checks.append(_check(
        "data.coverage", "Enough usable satellite data", "data_quality", coverage_status, coverage_text,
        basis="share of sample points with usable data (provisional threshold)",
        evidence={"points_used": points_used, "points_requested": points_requested},
    ))

    if not has_data:
        tree_status, tree_text = UNRESOLVED, "No usable satellite data, so tree cover could not be checked."
    elif tree_share >= config.TREE_REVIEW_SHARE:
        tree_status = REVIEW
        tree_text = (f"{_pct(tree_share)} of sampled points are tree cover. The methodology text available here "
                     "does not define a forest threshold, so a person must check the existing vegetation "
                     "against the baseline requirements.")
    else:
        tree_status = PASS
        tree_text = f"{_pct(tree_share)} of sampled points are tree cover, below the provisional threshold."
    checks.append(_check(
        "screening.existing_tree_cover", "Existing tree cover is low enough to review as a non-forest baseline",
        "screening_indicator", tree_status, tree_text,
        basis="team screening heuristic with a provisional threshold; not a methodology definition",
        reference=ref.FR05_002_STRATIFICATION,
        evidence={"tree_share": round(tree_share, 4)},
    ))

    failed = [c["id"] for c in checks if c["status"] == FAIL]
    review = [c["id"] for c in checks if c["status"] == REVIEW]
    unresolved = [c["id"] for c in checks if c["status"] == UNRESOLVED]
    passed = [c["id"] for c in checks if c["status"] == PASS]

    if failed:
        overall = "fail"
    elif review:
        overall = "review"
    else:
        overall = "passed_implemented_checks"

    references = []
    for c in checks:
        if c["reference"] and c["reference"] not in references:
            references.append(c["reference"])

    return {
        "overall": overall,
        "passes_implemented_checks": overall == "passed_implemented_checks",
        "passed_checks": passed,
        "failed_checks": failed,
        "review_checks": review,
        "unresolved_checks": unresolved,
        "checks": checks,
        "missing_requirements": [dict(item) for item in MISSING_REQUIREMENTS],
        "methodology_references": references,
        "limitations": [
            "Only the checks listed above are implemented. Other BM FR05.002 requirements need documents that are not in this repository.",
            "Wetland, mangrove and tree-cover indicators come from ESA WorldCover classes and use provisional thresholds.",
            "The BEE definitions of wetland and forest were not found in the documents available here.",
        ],
    }
