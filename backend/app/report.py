"""Typeset the completed analysis displayed by the client, without repeating inference."""
from io import BytesIO
from xml.sax.saxutils import escape

from fastapi import APIRouter, Response
from typing import Annotated
from pydantic import BaseModel, Field

router = APIRouter()


class Section(BaseModel):
    heading: str = Field(max_length=180)
    lines: list[Annotated[str, Field(max_length=3000)]] = Field(max_length=150)


class Bar(BaseModel):
    label: str = Field(max_length=100)
    percent: float = Field(ge=0, le=100)


class Report(BaseModel):
    source: str = Field(max_length=200)
    denominator: str = Field(max_length=250)
    bars: list[Bar] = Field(max_length=30)
    sections: list[Section] = Field(max_length=40)


@router.post("/report.pdf", response_class=Response)
def download_report(report: Report):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer, KeepTogether

    class Strip(Flowable):
        height = 7

        def __init__(self, percent):
            super().__init__()
            self.percent = percent
            self.height = 7

        def wrap(self, width, height):
            self.width = width
            return width, self.height

        def draw(self):
            for width, colour in [(self.width, "#E2E9DB"), (self.width*self.percent/100, "#495938")]:
                self.canv.setFillColor(colors.HexColor(colour))
                self.canv.rect(0, 0, width, self.height, fill=1, stroke=0)

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="CarbonScope parcel analysis",
                            leftMargin=48, rightMargin=48, topMargin=48, bottomMargin=48)
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 11
    styles["BodyText"].leading = 15
    styles["BodyText"].textColor = colors.HexColor("#263126")
    styles["Heading2"].textColor = colors.HexColor("#495938")
    styles["Title"].alignment = 0
    def paragraph(text, style="BodyText"):
        return Paragraph(escape(text), styles[style])

    story = [paragraph("CarbonScope parcel analysis", "Title"), paragraph(report.source)]
    for section in report.sections:
        story.append(paragraph(section.heading, "Heading2"))
        story.extend(paragraph(line) for line in section.lines)
        if section.heading == "Land-cover composition" and report.bars:
            story.append(paragraph(report.denominator))
            for bar in report.bars:
                story.append(KeepTogether([paragraph(f"{bar.label}    {bar.percent:.2f}%"),
                                           Spacer(1, 3), Strip(bar.percent), Spacer(1, 4)]))
    def footer(canvas, document):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(48, 25, "CarbonScope   /   Preliminary screening")
        canvas.drawRightString(A4[0]-48, 25, f"Page {document.page}")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return Response(buffer.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="carbonscope-analysis.pdf"'})
