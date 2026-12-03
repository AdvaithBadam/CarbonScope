from io import BytesIO

from pypdf import PdfReader

from backend.app.report import Report, download_report


def test_pdf_keeps_class_percentages_and_numbers_every_page():
    report = Report(
        source="Sentinel-2 screening",
        denominator="Share of classified sample points (%)",
        bars=[{"label": "Tree cover", "percent": 72.5}],
        sections=[
            {"heading": "Land-cover composition", "lines": ["Reported class share"]},
            {"heading": "Technical analysis", "lines": [f"Check {i}" for i in range(110)]},
        ],
    )
    response = download_report(report)
    pages = PdfReader(BytesIO(response.body)).pages
    assert response.media_type == "application/pdf"
    assert len(pages) > 1
    text = [page.extract_text() for page in pages]
    assert "72.50%" in text[0]
    assert "Check 109" in text[-1]
    assert all(f"Page {i}" in content for i, content in enumerate(text, 1))
