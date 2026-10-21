"""Report model + renderers (Markdown, PDF via reportlab, PowerPoint via python-pptx)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field


class Source(BaseModel):
    title: str
    url: str = ""
    note: str = ""


class Section(BaseModel):
    heading: str
    body: str
    bullets: list[str] = Field(default_factory=list)


class Table(BaseModel):
    title: str
    columns: list[str]
    rows: list[list[str]]


class Report(BaseModel):
    title: str
    subtitle: str = ""
    executive_summary: str
    key_findings: list[str] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


def to_markdown(r: Report) -> str:
    def bullets(items: list[str], numbered: bool = False) -> str:
        return "\n".join(f"{i}. {x}" if numbered else f"- {x}" for i, x in enumerate(items, 1))

    blocks = [f"# {r.title}", f"_{r.subtitle}_" if r.subtitle else "", "## Executive summary", r.executive_summary]
    if r.key_findings:
        blocks += ["## Key findings", bullets(r.key_findings)]
    for s in r.sections:
        blocks += [f"## {s.heading}", s.body, bullets(s.bullets) if s.bullets else ""]
    for t in r.tables:
        blocks += [f"### {t.title}", "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns),
                                                 *["| " + " | ".join(row) + " |" for row in t.rows]])]
    if r.recommendations:
        blocks += ["## Recommendations", bullets(r.recommendations, numbered=True)]
    if r.sources:
        blocks += ["## Sources", bullets([f"{s.title} {s.url}".strip() for s in r.sources], numbered=True)]
    blocks.append(f"_Generated {date.today().isoformat()}_")
    return "\n\n".join(b for b in blocks if b) + "\n"


def to_pdf(r: Report, path: str | Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table as RLTable, TableStyle
    from xml.sax.saxutils import escape

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    st = getSampleStyleSheet()
    story = [Paragraph(escape(r.title), st["Title"])]
    if r.subtitle:
        story.append(Paragraph(escape(r.subtitle), st["Italic"]))
    story += [Spacer(1, 0.4 * cm), Paragraph("Executive summary", st["Heading2"]), Paragraph(escape(r.executive_summary), st["BodyText"])]

    def bullets(items):
        return ListFlowable([ListItem(Paragraph(escape(i), st["BodyText"])) for i in items], bulletType="bullet")

    if r.key_findings:
        story += [Paragraph("Key findings", st["Heading2"]), bullets(r.key_findings)]
    for s in r.sections:
        story += [Paragraph(escape(s.heading), st["Heading2"]), Paragraph(escape(s.body), st["BodyText"])]
        if s.bullets:
            story.append(bullets(s.bullets))
    for t in r.tables:
        data = [t.columns] + t.rows
        tbl = RLTable([[Paragraph(escape(str(c)), st["BodyText"]) for c in row] for row in data], repeatRows=1)
        tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b57")),
                                 ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                 ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]))
        story += [Paragraph(escape(t.title), st["Heading3"]), tbl]
    if r.recommendations:
        story += [Paragraph("Recommendations", st["Heading2"]), bullets(r.recommendations)]
    if r.sources:
        story += [Paragraph("Sources", st["Heading2"]),
                  bullets([f"{s.title} {s.url}".strip() for s in r.sources])]
    SimpleDocTemplate(str(path), pagesize=A4, title=r.title).build(story)
    return path


def to_pptx(r: Report, path: str | Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    title = prs.slides.add_slide(prs.slide_layouts[0])
    title.shapes.title.text = r.title
    title.placeholders[1].text = r.subtitle or date.today().isoformat()

    def bullet_slide(heading: str, items: list[str]):
        for start in range(0, max(1, len(items)), 6):  # max 6 bullets per slide
            s = prs.slides.add_slide(prs.slide_layouts[1])
            s.shapes.title.text = heading if start == 0 else f"{heading} (cont.)"
            body = s.placeholders[1].text_frame
            body.clear()
            for i, item in enumerate(items[start:start + 6]):
                p = body.paragraphs[0] if i == 0 else body.add_paragraph()
                p.text = item[:300]
                p.font.size = Pt(18)

    bullet_slide("Executive summary", _sentences(r.executive_summary)[:6])
    if r.key_findings:
        bullet_slide("Key findings", r.key_findings)
    for s in r.sections:
        bullet_slide(s.heading, s.bullets or _sentences(s.body)[:6])
    for t in r.tables:
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = t.title
        rows, cols = min(len(t.rows), 12) + 1, len(t.columns)
        tbl = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.5), Inches(12.3), Inches(0.4) * rows).table
        for j, c in enumerate(t.columns):
            tbl.cell(0, j).text = c
        for i, row in enumerate(t.rows[: rows - 1], 1):
            for j, v in enumerate(row):
                tbl.cell(i, j).text = str(v)
    if r.recommendations:
        bullet_slide("Recommendations", r.recommendations)
    if r.sources:
        bullet_slide("Sources", [f"{x.title} {x.url}".strip() for x in r.sources])
    prs.save(str(path))
    return path


def _sentences(text: str) -> list[str]:
    import re

    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
