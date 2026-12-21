"""Draw the evaluation report as a PDF."""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

INK, MUTED = HexColor("#1d1d1f"), HexColor("#5f6368")
BLUE, OCHRE = HexColor("#2b5c93"), HexColor("#c58a3a")
RULE, SHADE = HexColor("#cfd3d8"), HexColor("#f5f6f3")
MARGIN = 20 * mm
WIDTH = A4[0] - 2 * MARGIN - 12  # ReportLab's page frame keeps 6 points free on each side
BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=14.5, textColor=INK)
STYLES = {
    "title": ParagraphStyle("title", BODY, fontSize=24, leading=30, spaceAfter=4),
    "heading": ParagraphStyle(
        "heading", BODY, fontName="Times-Bold", fontSize=14, leading=18, textColor=BLUE,
        spaceBefore=12, spaceAfter=5,
    ),
    "text": ParagraphStyle("text", BODY, spaceBefore=3, spaceAfter=6),
}  # fmt: skip


class NumberedCanvas(Canvas):
    """A canvas that knows the page count, so each footer can say "Page 1 of 4"."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Start with no finished pages.

        Input: what ReportLab passes to a canvas.
        Output: none.
        Why: the pages are kept here until the last one is known.
        """
        super().__init__(*args, **kwargs)
        self.pages: list[dict] = []

    def showPage(self) -> None:
        """Keep the page until the count is known.

        Input: none.
        Output: none; the page is stored, not yet written.
        Why: a footer cannot say how many pages there are before the last one is drawn.
        """
        self.pages.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        """Add the footers and write every page.

        Input: none.
        Output: none; the pages go into the PDF file.
        Why: only now is the page count known.
        """
        for page in self.pages:
            self.__dict__.update(page)
            self.setFont("Times-Roman", 8.5)
            self.setFillColor(MUTED)
            self.drawString(MARGIN + 6, 11 * mm, "AI Act compliance copilot · Evaluation report")
            number = f"Page {self._pageNumber} of {len(self.pages)}"
            self.drawRightString(A4[0] - MARGIN - 6, 11 * mm, number)
            super().showPage()
        super().save()


def write_pdf(blocks: list[tuple], path: Path) -> None:
    """Draw the report's blocks on A4 pages.

    Input: the blocks from evaluation_report.report_blocks and the file to write.
    Output: none; the file is replaced.
    Why: ReportLab draws the pages in Python, so the report needs no browser and can also be
    made in the Docker image. The same blocks always give the same file.
    """
    story: list[Flowable] = []
    for kind, *content in blocks:
        if kind == "table":
            story += [_table(*content), Spacer(1, 7)]
        elif kind == "bars":
            story += [_bars(*content), Spacer(1, 7)]
        else:
            if content[0].startswith("Appendix"):  # one page of its own
                story.append(PageBreak())
            elif kind == "heading":  # never alone at the foot of a page
                story.append(CondPageBreak(75 * mm))
            elif content[0].endswith(":"):  # kept with the table it leads into
                story.append(CondPageBreak(30 * mm))
            story.append(Paragraph(_markup(content[0]), STYLES[kind]))
    SimpleDocTemplate(
        str(path), pagesize=A4, title="Evaluation report", author="", invariant=1,
        leftMargin=MARGIN, rightMargin=MARGIN, topMargin=17 * mm, bottomMargin=19 * mm,
    ).build(story, canvasmaker=NumberedCanvas)  # fmt: skip


def _markup(text: str) -> str:
    """Write **bold** as ReportLab's markup and escape the rest.

    Input: text from a block.
    Output: the text as ReportLab reads it.
    Why: a sign such as "&" or "<" in an answer would otherwise break the page.
    """
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))


def _table(header: list[str], rows: list[list[str]], widths: list[int]) -> Table:
    """Draw a table with a rule under its header and every other row shaded.

    Input: the header, the rows and each column's share of the width, in percent.
    Output: the table; its header repeats when it runs over a page.
    Why: a long or wide table is set smaller, so the appendix stays on one page.
    """
    dense = len(rows) > 20 or len(header) > 5
    size = 8.2 if dense else 9.5
    cell = ParagraphStyle("cell", BODY, fontSize=size, leading=size * 1.25)
    head = ParagraphStyle("head", cell, fontName="Times-Bold", textColor=MUTED)
    pad = 1.7 if dense else 3.6
    return Table(
        [
            [Paragraph(_markup(text), style) for text in line]
            for line, style in [(header, head), *((row, cell) for row in rows)]
        ],
        colWidths=[WIDTH * share / 100 for share in widths],
        repeatRows=1,
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), pad),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, SHADE]),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
            ]
        ),
    )


def _bars(labels: list[str], agent: list[tuple[int, int]], alone: list[tuple[int, int]]) -> Drawing:
    """Draw one pair of bars per check: the agent's share above the model alone's.

    Input: the checks' names and, for each run, (passed, out of) per check.
    Output: the drawing, with a legend on top and the counts at the end of each bar.
    Why: the gap between the two is seen at once; the table below has the exact numbers.
    """
    row, bar, left, full = 31, 10, 125, WIDTH - 125 - 45
    height = row * len(labels) + 22
    chart = Drawing(WIDTH, height)
    for x, colour, name in ((left, BLUE, "Agent"), (left + 60, OCHRE, "Model alone")):
        chart.add(Rect(x, height - 10, 8, 8, fillColor=colour, strokeColor=None))
        chart.add(String(x + 12, height - 9, name, fontName="Times-Roman", fontSize=9.5))
    chart.add(Line(left, 0, left, height - 18, strokeColor=RULE))
    for i, label in enumerate(labels):
        top = height - 22 - i * row
        chart.add(String(0, top - bar - 3, label, fontName="Times-Roman", fontSize=10))
        for y, colour, (part, whole) in (
            (top - bar, BLUE, agent[i]),
            (top - 2 * bar - 2, OCHRE, alone[i]),
        ):
            length = full * part / whole if whole else 0
            chart.add(Rect(left, y, length, bar, fillColor=colour, strokeColor=None))
            count = String(left + length + 5, y + 2, f"{part} of {whole}")
            count.fontName, count.fontSize = "Times-Bold", 9
            chart.add(count)
    return chart
