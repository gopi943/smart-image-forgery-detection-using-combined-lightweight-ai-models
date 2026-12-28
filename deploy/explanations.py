"""
Explanation Engine — Human-readable forensic verdict generation.

Produces natural language explanations for each analysis result,
calibrated by prediction class and confidence tier.
"""


def _confidence_tier(confidence: float) -> str:
    """Classify confidence into human-interpretable tier."""
    if confidence >= 0.90:
        return "high"
    elif confidence >= 0.70:
        return "medium"
    else:
        return "low"


# ── Template Matrix ───────────────────────────────────────────

_TEMPLATES = {
    ("Authentic", "high"): (
        "This image shows consistent compression levels and texture patterns "
        "across all regions. No evidence of manipulation was detected by any "
        "analysis stream."
    ),
    ("Authentic", "medium"): (
        "This image appears authentic, though some regions show minor "
        "inconsistencies that may be due to natural camera processing or "
        "editing. Further review may be warranted if stakes are high."
    ),
    ("Authentic", "low"): (
        "The analysis is inconclusive. While the image leans authentic, "
        "the model is not confident enough to make a definitive determination. "
        "Manual review by a forensic expert is recommended."
    ),
    ("CopyMove", "high"): (
        "Copy-move forgery detected with high confidence. Regions of this "
        "image appear to have been duplicated and repositioned. The Grad-CAM "
        "heatmap highlights the suspected duplicated areas."
    ),
    ("CopyMove", "medium"): (
        "Possible copy-move manipulation detected. Some regions show textural "
        "similarities that may indicate duplication, but the evidence is not "
        "definitive. Consider examining the highlighted areas manually."
    ),
    ("CopyMove", "low"): (
        "The model detected weak signals of possible copy-move manipulation, "
        "but confidence is too low for a definitive conclusion. This could also "
        "be a natural repetitive pattern. Expert review is recommended."
    ),
    ("Splicing", "high"): (
        "Splicing detected with high confidence. This image contains regions "
        "with inconsistent compression artifacts and texture discontinuities, "
        "suggesting content was inserted from a different source."
    ),
    ("Splicing", "medium"): (
        "Possible splicing detected. Some regions show compression level "
        "differences and edge discontinuities that may indicate inserted "
        "content. The highlighted areas warrant closer inspection."
    ),
    ("Splicing", "low"): (
        "The model detected weak signals of possible splicing, but confidence "
        "is too low for a definitive conclusion. Environmental variations "
        "(lighting, surfaces) can produce similar signals. Expert review "
        "is recommended."
    ),
}

_CALIBRATION_NOTE = (
    " Confidence is calibrated using temperature scaling, meaning the stated "
    "probability closely matches empirical accuracy."
)

_UNCALIBRATED_NOTE = (
    " Note: confidence scores have not been calibrated and may not precisely "
    "reflect true accuracy."
)


def generate_explanation(
    prediction: str,
    probabilities: dict,
    confidence: float,
    calibrated: bool = False,
) -> dict:
    """
    Generate human-readable forensic verdict explanation.

    Returns:
        dict with keys: explanation, confidence_tier, summary
    """
    tier = _confidence_tier(confidence)

    template = _TEMPLATES.get((prediction, tier))
    if template is None:
        template = (
            "The analysis produced an unexpected result. Please verify the "
            "image and try again, or consult a forensic expert."
        )

    explanation = template
    if calibrated:
        explanation += _CALIBRATION_NOTE
    else:
        explanation += _UNCALIBRATED_NOTE

    # One-line summary for UI header
    if tier == "high":
        if prediction == "Authentic":
            summary = "No manipulation detected"
        else:
            summary = f"{prediction} forgery detected"
    elif tier == "medium":
        if prediction == "Authentic":
            summary = "Likely authentic — minor inconsistencies noted"
        else:
            summary = f"Possible {prediction} manipulation"
    else:
        summary = "Inconclusive — expert review recommended"

    return {
        "explanation": explanation,
        "confidence_tier": tier,
        "summary": summary,
    }
