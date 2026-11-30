"""CCTS / BM FR05.002 rules: implemented checks, unresolved checks and missing documents.

    from carbonscope_ml.rules import evaluate_rules
    result = evaluate_rules(validated_parcel, landcover_result)

Team members who own rules/ should update checks.py and references.py together.
"""

from .checks import MISSING_REQUIREMENTS, evaluate_rules

__all__ = ["evaluate_rules", "MISSING_REQUIREMENTS"]
