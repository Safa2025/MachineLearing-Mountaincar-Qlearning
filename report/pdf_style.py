"""Styles et éléments communs du rapport PDF (reportlab, polices Oswald/Montserrat)."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import re

from reportlab.platypus import Image, Spacer, Table, TableStyle
from reportlab.platypus import Paragraph as _Paragraph

_GREEK = re.compile(r"([\u0370-\u03FF\u2200-\u22FF\u2190-\u21FF]+)")


def greek(text: str) -> str:
    """Bascule les lettres grecques et symboles mathématiques sur DejaVu Sans."""
    return _GREEK.sub(r"<font name='DejaVu'>\1</font>", text)


class Paragraph(_Paragraph):
    """Paragraph avec repli automatique pour les glyphes absents de Montserrat/Oswald."""

    def __init__(self, text, style=None, *args, **kwargs):
        super().__init__(greek(str(text)), style, *args, **kwargs)


FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
pdfmetrics.registerFont(TTFont("Oswald", FONTS / "Oswald-SemiBold.ttf"))
pdfmetrics.registerFont(TTFont("Mont", FONTS / "Montserrat-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Mont-B", FONTS / "Montserrat-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Mont-I", FONTS / "Montserrat-Italic-Static.ttf"))
pdfmetrics.registerFont(TTFont("DejaVu", FONTS / "DejaVuSans.ttf"))
pdfmetrics.registerFontFamily("Mont", normal="Mont", bold="Mont-B", italic="Mont-I", boldItalic="Mont-B")

VIOLET = colors.HexColor("#3B1366")
CYAN = colors.HexColor("#1BA3D6")
PAGE_W, PAGE_H = A4
FRAME_W = PAGE_W - 5 * cm

BODY = ParagraphStyle("body", fontName="Mont", fontSize=9.6, leading=14, alignment=TA_JUSTIFY, spaceAfter=5)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)
H1 = ParagraphStyle(
    "h1", fontName="Oswald", fontSize=18, leading=23, textColor=VIOLET, spaceBefore=10, spaceAfter=8
)
H2 = ParagraphStyle(
    "h2", fontName="Oswald", fontSize=13, leading=17, textColor=CYAN, spaceBefore=8, spaceAfter=4
)
H3 = ParagraphStyle(
    "h3", fontName="Mont-B", fontSize=10, leading=14, textColor=VIOLET, spaceBefore=5, spaceAfter=2
)
CAPTION = ParagraphStyle(
    "cap",
    fontName="Mont-I",
    fontSize=8.3,
    leading=11,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#444444"),
    spaceAfter=9,
)
CELL = ParagraphStyle("cell", fontName="Mont", fontSize=7.6, leading=9.5)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="Mont-B", textColor=colors.white)
CODE = ParagraphStyle(
    "code",
    fontName="Courier",
    fontSize=8,
    leading=10.5,
    leftIndent=10,
    backColor=colors.HexColor("#F3EEF9"),
    borderPadding=6,
    spaceBefore=4,
    spaceAfter=8,
)
EQ = ParagraphStyle(
    "eq", fontName="Mont", fontSize=10, leading=15, alignment=TA_CENTER, spaceBefore=3, spaceAfter=6
)


class Counter:
    """Numérotation des figures et tableaux (pour légendes et listes)."""

    def __init__(self) -> None:
        self.fig, self.tab = 0, 0
        self.figs: list[str] = []
        self.tabs: list[str] = []


C = Counter()


def p(text: str, style=BODY):
    return Paragraph(text, style)


def bullets(items: list[str]):
    return [Paragraph(t, BULLET, bulletText="•") for t in items]


def figure(path: Path, caption: str, width: float = FRAME_W * 0.92):
    from PIL import Image as PIm

    w, h = PIm.open(path).size
    C.fig += 1
    C.figs.append(caption)
    return [
        Image(str(path), width=width, height=width * h / w),
        Paragraph(f"Figure {C.fig} — {caption}", CAPTION),
    ]


def table(rows: list[list], caption: str, widths=None, header=True):
    C.tab += 1
    C.tabs.append(caption)
    data = [
        [Paragraph(str(c), CELL_B if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)
    ]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="CENTER")
    st = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F0FA")]),
    ]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), VIOLET))
    t.setStyle(TableStyle(st))
    return [Paragraph(f"Tableau {C.tab} — {caption}", CAPTION), t, Spacer(1, 8)]
