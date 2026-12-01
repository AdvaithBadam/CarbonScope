"""Preliminary traffic-light category (green / orange / red) and a score from 0 to 100.

Rules, in order (all thresholds are provisional, see carbonscope_ml/config.py):
1. RED     if any implemented check fails (only the wetland indicator can fail).
2. ORANGE  if any check needs review, the data-quality check did not pass, or the score is below GREEN_MIN_SCORE.
3. GREEN   otherwise.

Score = 100 minus PENALTY_REVIEW for each check that needs review, minus PENALTY_UNRESOLVED
for each unresolved check (0 by default, so unresolved documents do not lower the score),
never below 0.

GREEN means only "passed the automated satellite screen". It is not eligibility, not a
carbon-credit decision and not a guarantee of issuance.
"""

from .. import config

GREEN, ORANGE, RED = "green", "orange", "red"

LABELS = {
    GREEN: "Green: no red flags in the automated satellite screen",
    ORANGE: "Orange: the parcel needs review or more information",
    RED: "Red: the parcel fails an implemented check",
}


def score_screening(rules, landcover=None):
    """Return the traffic light, score, reasons and the basis for them.

    rules: result of rules.evaluate_rules().
    landcover: optional land-cover result (used only for the no-data reason).
    """
    checks = {c["id"]: c for c in rules["checks"]}
    reasons = []
    score = 100

    for check in rules["checks"]:
        status = check["status"]
        if status == "fail":
            reasons.append({"check_id": check["id"], "status": status, "text": check["explanation"]})
        elif status == "review":
            score -= config.PENALTY_REVIEW
            reasons.append({"check_id": check["id"], "status": status, "text": check["explanation"]})
        elif status == "unresolved":
            score -= config.PENALTY_UNRESOLVED
            reasons.append({
                "check_id": check["id"],
                "status": status,
                "text": f"Not assessed by this screen: {check['title'].lower()}. Needs document review.",
            })
    score = max(0, score)

    data_check = checks.get("data.coverage")
    data_ok = data_check is None or data_check["status"] == "pass"
    any_review = any(c["status"] == "review" for c in rules["checks"])

    if any(c["status"] == "fail" for c in rules["checks"]):
        light = RED
    elif not data_ok or any_review or score < config.GREEN_MIN_SCORE:
        light = ORANGE
    else:
        light = GREEN

    if light == GREEN:
        summary = (
            "The parcel passed the automated satellite screen. This does not mean the parcel is eligible "
            "or that carbon credits will be issued. The documents listed as missing are still required."
        )
    elif light == ORANGE:
        summary = (
            "The screen found items that need review or more information before the parcel can be "
            "considered further. This is not a decision that the parcel is ineligible."
        )
    else:
        summary = (
            "The screen found a check that the parcel does not meet under the implemented rules. "
            "This is a preliminary result and should be reviewed by a person."
        )

    return {
        "traffic_light": light,
        "label": LABELS[light],
        "score": score,
        "summary": summary,
        "reasons": reasons,
        "basis": (
            "Provisional rules and thresholds in carbonscope_ml/config.py. "
            "These values require team confirmation before use."
        ),
        "provisional": True,
        "green_means": "Passed the automated satellite screen only. Not eligibility and not credit issuance.",
    }


__all__ = ["score_screening", "GREEN", "ORANGE", "RED"]
