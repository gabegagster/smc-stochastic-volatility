#!/usr/bin/env python3
"""Build the ENSAE Paris 16:9 presentation (reference typography, compiled math, muted upcoming placeholders)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Paths & Design Tokens
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
PRES_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PRES_DIR / "assets"
PLOTS_DIR = ROOT_DIR / "plots"
OUTPUT_PPTX = PRES_DIR / "smc_chmsv_ensae_presentation.pptx"

SLIDE_W = 13.333
SLIDE_H = 7.5

# Page & Uniform Card Padding Constants
SLIDE_MARGIN_X = 0.80
USABLE_W = SLIDE_W - 2 * SLIDE_MARGIN_X  # 11.733 in
CONTENT_TOP = 1.54
CONTENT_BOTTOM = 6.58

CARD_PAD_X = 0.24
CARD_PAD_TOP = 0.20
CARD_PAD_BOTTOM = 0.20
CARD_TITLE_H = 0.36
CARD_TITLE_GAP = 0.10

PILL_PAD_X = 0.20
PILL_PAD_Y = 0.14

NAVY = RGBColor(0x00, 0x27, 0x52)
CYAN = RGBColor(0x00, 0x8B, 0xD2)
SUBTITLE_BLUE = RGBColor(0x1B, 0x44, 0x6B)
STEEL = RGBColor(0x4E, 0x74, 0x96)
SLATE_MUTED = RGBColor(0x7A, 0x8E, 0xA3)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x64, 0x74, 0x8B)
CARD_BG = RGBColor(0xF4, 0xF7, 0xFB)
CARD_BG_ALT = RGBColor(0xEB, 0xF1, 0xF7)
CARD_BG_TBD = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BORDER = RGBColor(0xC8, 0xD4, 0xE3)
BORDER_TBD = RGBColor(0xB8, 0xC5, 0xD4)
ROW_ALT = RGBColor(0xEB, 0xF0, 0xF6)
DIVIDER = RGBColor(0x7B, 0x92, 0xAA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_WHITE = RGBColor(0xE2, 0xE8, 0xF0)

FONT_FAMILY = "Calibri"
# Standardized 2-tier typography scale (Primary/Spacious vs. Dense/Multi-Component)
TITLE_PRIMARY = 16.5
BODY_PRIMARY = 15.0
TITLE_DENSE = 15.5
BODY_DENSE = 13.8
PRES_DATE = "17.12.2026"

BulletItem = Union[str, Tuple[str, str]]
_MATH_SCRIPT_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\})")


# ---------------------------------------------------------------------------
# Low-level XML, Inline Formula Runs & Styling Helpers
# ---------------------------------------------------------------------------
def _set_cell_margins(cell, left=0.07, right=0.07, top=0.04, bottom=0.04) -> None:
    cell.margin_left = Inches(left)
    cell.margin_right = Inches(right)
    cell.margin_top = Inches(top)
    cell.margin_bottom = Inches(bottom)


def _set_cell_border(cell, color_hex: str = "D6DFE8", width_pt: float = 0.65) -> None:
    w_emu = int(width_pt * 12700)
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        existing = tcPr.find(qn(tag))
        if existing is not None:
            tcPr.remove(existing)
        ln = parse_xml(
            f'<{tag} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'w="{w_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f'<a:prstDash val="solid"/>'
            f'</{tag}>'
        )
        tcPr.append(ln)


def _enable_bullet_xml(
    paragraph, char: str = "•", left_in: float = 0.22, hang_in: float = 0.16, color_hex: str = "002752"
) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(left_in))))
    pPr.set("indent", str(-int(Inches(hang_in))))
    for old_tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont", "a:buClr"):
        old = pPr.find(qn(old_tag))
        if old is not None:
            pPr.remove(old)
    buClr = parse_xml(
        f'<a:buClr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f'<a:srgbClr val="{color_hex}"/></a:buClr>'
    )
    buFont = parse_xml(
        f'<a:buFont xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" typeface="{FONT_FAMILY}"/>'
    )
    buChar = parse_xml(
        f'<a:buChar xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" char="{char}"/>'
    )
    pPr.append(buClr)
    pPr.append(buFont)
    pPr.append(buChar)


def _add_rich_runs(
    paragraph,
    text: str,
    font_size: float,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
) -> None:
    """Split explicit _{sub} and ^{sup} markup into native PowerPoint sub/superscript runs."""
    parts = _MATH_SCRIPT_RE.split(text)
    for part in parts:
        if not part:
            continue
        baseline = None
        clean_txt = part
        if part.startswith("_{") and part.endswith("}"):
            clean_txt = part[2:-1]
            baseline = "-25000"
        elif part.startswith("^{") and part.endswith("}"):
            clean_txt = part[2:-1]
            baseline = "30000"
        r = paragraph.add_run()
        r.text = clean_txt
        r.font.name = FONT_FAMILY
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        if baseline is not None:
            rPr = r._r.get_or_add_rPr()
            rPr.set("baseline", baseline)


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 14.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)
    if text:
        for li, line_txt in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            _add_rich_runs(p, line_txt, font_size=font_size, bold=bold, italic=italic, color=color)
    return tb


def add_rounded_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_rgb: RGBColor = CARD_BG,
    border_rgb: Optional[RGBColor] = CARD_BORDER,
    border_pt: float = 1.0,
    adj: float = 0.035,
    dashed: bool = False,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.shadow.inherit = False
    if len(shape.adjustments) > 0:
        shape.adjustments[0] = adj
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        shape.line.color.rgb = border_rgb
        shape.line.width = Pt(border_pt)
        if dashed:
            ln = shape.line._get_or_add_ln()
            for old in ln.findall(qn("a:prstDash")):
                ln.remove(old)
            ln.append(
                parse_xml(
                    '<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="dash"/>'
                )
            )
    else:
        shape.line.fill.background()
    return shape


def add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    align_right: bool = False,
):
    with Image.open(img_path) as im:
        pw, ph = im.size
    aspect = pw / ph
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = w / aspect
    else:
        h = max_h
        w = h * aspect
    x = (left + max_w - w) if align_right else (left + (max_w - w) / 2.0)
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_equation_exact(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    dpi: float = 400.0,
):
    """Place a compiled equation PNG at its true physical inch size (equalized across all slides)."""
    with Image.open(img_path) as im:
        pw, ph = im.size
    w = pw / dpi
    h = ph / dpi
    scale = min(1.0, max_w / w, max_h / h)
    w *= scale
    h *= scale
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_header_footer(
    slide,
    title: str,
    subtitle: Optional[str],
    page_num: Union[int, str],
) -> None:
    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=0.34,
        width=10.65,
        height=0.48,
        text=title,
        font_size=27.5,
        bold=True,
        color=NAVY,
    )
    if subtitle:
        add_textbox(
            slide,
            left=SLIDE_MARGIN_X,
            top=0.86,
            width=10.65,
            height=0.40,
            text=subtitle,
            font_size=18.5,
            color=SUBTITLE_BLUE,
        )

    add_picture_fit(
        slide,
        ASSETS_DIR / "ensae_logo.png",
        left=11.73,
        top=0.26,
        max_w=0.80,
        max_h=0.98,
        align_right=True,
    )

    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=6.96,
        width=2.00,
        height=0.28,
        text=PRES_DATE,
        font_size=11.0,
        color=NAVY,
    )
    add_textbox(
        slide,
        left=11.53,
        top=6.96,
        width=1.00,
        height=0.28,
        text=str(page_num),
        font_size=11.0,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
    )


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[BulletItem],
    font_size: float = 14.0,
    space_after: float = 10.0,
    line_spacing: float = 1.18,
    bullet_char: str = "•",
    lead_color: RGBColor = NAVY,
    body_color: RGBColor = TEXT_DARK,
    bullet_hex: str = "002752",
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after if idx < len(items) - 1 else 0.0)
        p.line_spacing = line_spacing
        _enable_bullet_xml(p, char=bullet_char, color_hex=bullet_hex)

        if isinstance(item, tuple):
            lead, body = item
            _add_rich_runs(p, lead + " ", font_size=font_size, bold=True, color=lead_color)
            _add_rich_runs(p, body, font_size=font_size, bold=False, color=body_color)
        else:
            _add_rich_runs(p, item, font_size=font_size, bold=False, color=body_color)
    return tb


def add_titled_bullet_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    items: Sequence[BulletItem],
    title_size: float = 15.5,
    font_size: float = 14.0,
    space_after: float = 10.0,
    title_space_after: float = 10.0,
    line_spacing: float = 1.18,
    muted: bool = False,
) -> None:
    bg = CARD_BG_TBD if muted else CARD_BG
    bd = BORDER_TBD if muted else CARD_BORDER
    t_col = SLATE_MUTED if muted else NAVY
    b_col = TEXT_MUTED if muted else TEXT_DARK
    bu_hex = "7A8EA3" if muted else "002752"

    add_rounded_card(slide, left, top, width, height, fill_rgb=bg, border_rgb=bd, dashed=muted)

    inner_x = left + CARD_PAD_X
    inner_w = width - 2 * CARD_PAD_X
    inner_y = top + CARD_PAD_TOP
    inner_h = max(0.40, height - CARD_PAD_TOP - CARD_PAD_BOTTOM)

    tb = slide.shapes.add_textbox(Inches(inner_x), Inches(inner_y), Inches(inner_w), Inches(inner_h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)

    p_title = tf.paragraphs[0]
    p_title.space_after = Pt(title_space_after)
    p_title.line_spacing = 1.15
    _add_rich_runs(p_title, title, font_size=title_size, bold=True, color=t_col)

    for idx, item in enumerate(items):
        p = tf.add_paragraph()
        p.space_after = Pt(space_after if idx < len(items) - 1 else 0.0)
        p.line_spacing = line_spacing
        _enable_bullet_xml(p, char="•", color_hex=bu_hex)

        if isinstance(item, tuple):
            lead, body = item
            _add_rich_runs(p, lead + " ", font_size=font_size, bold=True, color=t_col)
            _add_rich_runs(p, body, font_size=font_size, bold=False, color=b_col)
        else:
            _add_rich_runs(p, item, font_size=font_size, bold=False, color=b_col)


def add_styled_table(
    slide,
    left: float,
    top: float,
    col_widths: Sequence[float],
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    font_size: float = 10.5,
    row_height: float = 0.36,
    header_height: Optional[float] = None,
    col_aligns: Optional[Sequence[PP_ALIGN]] = None,
    bold_first_col: bool = True,
    bold_last_row: bool = False,
    muted: bool = False,
):
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    total_w = sum(col_widths)
    hh = header_height if header_height is not None else row_height
    total_h = hh + len(rows) * row_height

    graphic_frame = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(total_w), Inches(total_h)
    )
    table = graphic_frame.table
    tblPr = table._tbl.tblPr
    for attr in ("firstRow", "bandRow", "bandCol", "firstCol", "lastCol", "lastRow"):
        tblPr.set(attr, "0")

    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)

    table.rows[0].height = Inches(hh)
    for i in range(1, n_rows):
        table.rows[i].height = Inches(row_height)

    hdr_fill = SLATE_MUTED if muted else NAVY
    fc_color = TEXT_MUTED if muted else NAVY
    body_color = TEXT_MUTED if muted else TEXT_DARK

    for j, htxt in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = hdr_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_margins(cell, left=0.07, right=0.07, top=0.03, bottom=0.03)
        _set_cell_border(cell, "B8C7D8", 0.6)
        p = cell.text_frame.paragraphs[0]
        p.alignment = col_aligns[j] if col_aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT)
        _add_rich_runs(p, htxt, font_size=font_size, bold=True, color=WHITE)

    for i, row_vals in enumerate(rows):
        r_idx = i + 1
        bg = ROW_ALT if i % 2 == 0 else WHITE
        is_last = bold_last_row and (i == len(rows) - 1)
        if is_last:
            bg = RGBColor(0xDC, 0xE6, 0xF2)
        for j, val in enumerate(row_vals):
            cell = table.cell(r_idx, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(cell, left=0.07, right=0.07, top=0.03, bottom=0.03)
            _set_cell_border(cell, "D6DFE8", 0.6)
            p = cell.text_frame.paragraphs[0]
            p.alignment = col_aligns[j] if col_aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT)
            is_bold = is_last or (bold_first_col and j == 0)
            col = fc_color if is_bold else body_color
            _add_rich_runs(p, val, font_size=font_size, bold=is_bold, color=col)

    return graphic_frame


def add_hline(slide, left: float, top: float, width: float, color: RGBColor = DIVIDER, weight_pt: float = 0.85):
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Pt(weight_pt),
    )
    line.shadow.inherit = False
    line.fill.solid()
    line.fill.fore_color.rgb = color
    line.line.fill.background()
    return line


def add_pipeline_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    dark: bool = False,
    muted: bool = False,
) -> None:
    if dark:
        fill_c = SLATE_MUTED if muted else NAVY
        add_rounded_card(slide, left, top, width, height, fill_rgb=fill_c, border_rgb=fill_c, adj=0.08)
        t_color, s_color = WHITE, SOFT_WHITE
    else:
        border = BORDER_TBD if muted else NAVY
        add_rounded_card(
            slide, left, top, width, height, fill_rgb=WHITE, border_rgb=border, border_pt=1.0, adj=0.08, dashed=muted
        )
        t_color = SLATE_MUTED if muted else NAVY
        s_color = TEXT_MUTED if muted else TEXT_DARK

    tb = slide.shapes.add_textbox(
        Inches(left + PILL_PAD_X),
        Inches(top + PILL_PAD_Y),
        Inches(width - 2 * PILL_PAD_X),
        Inches(height - 2 * PILL_PAD_Y),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)

    t_fs = 14.5 if dark else 13.5
    s_fs = 12.6 if dark else 12.0

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER if dark else PP_ALIGN.LEFT
    p1.space_after = Pt(4.0 if dark else 3.0)
    _add_rich_runs(p1, title, font_size=t_fs, bold=True, color=t_color)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER if dark else PP_ALIGN.LEFT
    p2.line_spacing = 1.15
    _add_rich_runs(p2, subtitle, font_size=s_fs, color=s_color)


def add_muted_plot_frame(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    details: str,
) -> None:
    """Clean, understated muted figure frame without explicit '[INSERT PLOT]' clutter."""
    add_rounded_card(
        slide,
        left=left,
        top=top,
        width=width,
        height=height,
        fill_rgb=CARD_BG_TBD,
        border_rgb=BORDER_TBD,
        border_pt=1.2,
        adj=0.03,
        dashed=True,
    )
    tb = slide.shapes.add_textbox(
        Inches(left + 0.42),
        Inches(top + 0.30),
        Inches(width - 0.84),
        Inches(height - 0.60),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(8.0)
    _add_rich_runs(p1, title, font_size=15.0, bold=True, color=SLATE_MUTED)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.line_spacing = 1.22
    _add_rich_runs(p2, details, font_size=12.2, italic=False, color=TEXT_MUTED)


# ---------------------------------------------------------------------------
# Slide Builders (1 to 20)
# ---------------------------------------------------------------------------
def build_slide_01_title(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=0.38,
        width=10.65,
        height=0.52,
        text="Sequential Monte Carlo: Project Presentation",
        font_size=28.0,
        bold=True,
        color=NAVY,
    )
    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=0.96,
        width=10.65,
        height=0.38,
        text="Cholesky Multivariate Stochastic Volatility (ChMSV): Model Setup, Filtering & Estimation",
        font_size=TITLE_PRIMARY,
        color=SUBTITLE_BLUE,
    )
    add_picture_fit(
        slide,
        ASSETS_DIR / "ensae_logo.png",
        left=11.68,
        top=0.28,
        max_w=0.85,
        max_h=1.06,
        align_right=True,
    )

    slide.shapes.add_picture(
        str(ASSETS_DIR / "cover_banner.png"),
        Inches(0.0),
        Inches(1.88),
        width=Inches(SLIDE_W),
        height=Inches(SLIDE_W / 3.75),
    )

    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=5.74,
        width=USABLE_W,
        height=0.32,
        text="ENSAE Paris  |  Sequential Monte Carlo (particles)  |  Prof. Nicolas Chopin",
        font_size=12.5,
        color=TEXT_MUTED,
    )
    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=6.12,
        width=USABLE_W,
        height=0.38,
        text="Gabriel Himmelein, Maria-Giulia Salvarani, Tomàs Planelles Alonso, Matteo Mola",
        font_size=13.5,
        bold=True,
        color=NAVY,
    )
    add_textbox(slide, left=SLIDE_MARGIN_X, top=6.96, width=2.00, height=0.28, text=PRES_DATE, font_size=11.0, color=NAVY)
    add_textbox(
        slide, left=11.53, top=6.96, width=1.00, height=0.28, text="1", font_size=11.0, color=NAVY, align=PP_ALIGN.RIGHT
    )


def build_slide_02_agenda(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Agenda", None, 2)

    sections = [
        ("Use Case, Motivation & Empirical Data", "01", False),
        ("Phase I: ChMSV State-Space Model & Synthetic Benchmarks", "02", False),
        ("Phase II: Bootstrap Particle Filter & Safe-Haven Results", "03", False),
        ("Phase III: Iterated Filtering (IF2)", "04", False),
        ("Phase IV: Bayesian Estimation (PMMH)", "05", False),
        ("Evaluation & Conclusion", "06", False),
    ]
    start_y = 1.62
    step_y = 0.86
    for i, (label, num, is_muted) in enumerate(sections):
        y = start_y + i * step_y
        col = SLATE_MUTED if is_muted else NAVY
        bu_hex = "7A8EA3" if is_muted else "002752"

        add_textbox(
            slide,
            left=1.10,
            top=y,
            width=0.38,
            height=0.44,
            text="•",
            font_size=22.0,
            bold=True,
            color=col,
            valign=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(
            slide,
            left=1.48,
            top=y,
            width=8.47,
            height=0.44,
            text=label,
            font_size=21.0,
            color=col,
            valign=MSO_ANCHOR.MIDDLE,
        )

        add_textbox(
            slide,
            left=10.05,
            top=y,
            width=0.75,
            height=0.44,
            text=num,
            font_size=21.0,
            bold=True,
            color=col,
            align=PP_ALIGN.RIGHT,
        )
        if i < len(sections) - 1:
            add_hline(slide, left=1.40, top=y + 0.58, width=9.40, color=DIVIDER, weight_pt=0.85)


def build_slide_03_use_case(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Use Case & Motivation",
        "Dynamic Volatility and Safe-Haven Assessment Across Four Asset Classes",
        3,
    )

    bullets = [
        (
            "Beyond Static Correlation:",
            "Full-sample Pearson correlations hide crisis regimes when asset co-movements jump simultaneously.",
        ),
        (
            "Safe Haven vs. Hedge (Baur & Lucey, 2009):",
            "A strong safe haven stays negatively correlated with stocks during turmoil; a weak safe haven is uncorrelated.",
        ),
        (
            "Guaranteed Covariance Validity:",
            "ChMSV factors the covariance matrix via LDL^{T} Cholesky decomposition so Σ_{t} stays positive definite.",
        ),
        (
            "Joint 4D Scope in particles:",
            "Models S&P 500, Gold, Bitcoin, and Ethereum together (2018–2023) to uncover cross-asset dynamics.",
        ),
    ]
    add_bullets(slide, left=SLIDE_MARGIN_X, top=1.56, width=6.20, height=5.00, items=bullets, font_size=BODY_PRIMARY, space_after=18.0, line_spacing=1.20, valign=MSO_ANCHOR.MIDDLE)

    cx, cy, cw, ch = 7.30, CONTENT_TOP, 5.23, 5.04
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="Four-Asset Empirical Universe (2018–2023)",
        font_size=14.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    boxes = [
        ("S&P 500 Index (SPX)", "1,258 returns  |  Equity benchmark (Kurtosis 16.22)"),
        ("Spot Gold (XAU/USD)", "1,258 returns  |  Traditional candidate (St. Dev. 0.93)"),
        ("Bitcoin & Ethereum (BTC/ETH)", "1,258 returns each  |  High-volatility crypto assets"),
    ]
    box_y = cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP
    for bt, bs in boxes:
        add_pipeline_box(slide, left=ix, top=box_y, width=inner_w if False else iw, height=0.78, title=bt, subtitle=bs, dark=False)
        box_y += 0.90

    add_textbox(
        slide,
        left=inner_x if False else ix,
        top=box_y - 0.08,
        width=iw,
        height=0.34,
        text="↓",
        font_size=18.0,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_pipeline_box(
        slide,
        left=ix,
        top=box_y + 0.30,
        width=iw,
        height=(cy + ch - CARD_PAD_BOTTOM) - (box_y + 0.30),
        title="ChMSV State-Space Model (p = 4)",
        subtitle="T = 1,258 daily returns  |  10 latent states  |  30 parameters",
        dark=True,
    )


def build_slide_04_architecture(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Project Scope & Architecture",
        "Four Modular Phases in particles: Empirical Filtering & Parameter Inference",
        4,
    )

    cards = [
        (
            "Phase I:\nData & ChMSV Model",
            [
                "Align Stooq closes (2018–2023, T = 1,258) & Table 1 stats",
                "Build vectorized ChMSV models (p = 2, p = 4) in particles",
                "Generate synthetic ground-truth benchmarks",
            ],
            ASSETS_DIR / "icon_data.png",
            False,
        ),
        (
            "Phase II:\nBootstrap Filtering",
            [
                "Run Bootstrap SMC with adaptive & step resampling",
                "Verify CLT scaling & Table 2 log-likelihood",
                "Extract Figs. 2–4 volatilities & correlations",
            ],
            ASSETS_DIR / "icon_filter.png",
            False,
        ),
        (
            "Phase III:\nIterated Filtering (IF2)",
            [
                "Carry parameter swarm with /50 cooling (α = 0.5)",
                "Run 10-simulation recovery checks (Table 3)",
                "Fit real 4-asset MLE (log L = -9878.71 vs. -9972.73)",
            ],
            ASSETS_DIR / "icon_model.png",
            False,
        ),
        (
            "Phase IV:\nBayesian PMMH",
            [
                "Specify StructDist priors (Beta(2, 1.5) via LogitD)",
                "Run 6-chain PMMH in 9D (29.8% acc) & 30D (7.1% acc)",
                "Compare Bayesian posteriors & noise vs. IF2 MLE",
            ],
            ASSETS_DIR / "icon_estimate.png",
            False,
        ),
    ]

    w = 2.71
    gap = (USABLE_W - 4 * w) / 3.0
    for i, (ctitle, citems, icon_path, is_muted) in enumerate(cards):
        x = SLIDE_MARGIN_X + i * (w + gap)
        y, h = CONTENT_TOP, 5.04
        add_rounded_card(
            slide,
            left=x,
            top=y,
            width=w,
            height=h,
            fill_rgb=CARD_BG_TBD if is_muted else CARD_BG,
            border_rgb=BORDER_TBD if is_muted else CARD_BORDER,
            dashed=is_muted,
        )

        ix = x + CARD_PAD_X
        iw = w - 2 * CARD_PAD_X
        add_textbox(
            slide,
            left=ix,
            top=y + CARD_PAD_TOP,
            width=iw,
            height=0.62,
            text=ctitle,
            font_size=TITLE_DENSE,
            bold=True,
            color=SLATE_MUTED if is_muted else NAVY,
        )
        add_bullets(
            slide,
            left=ix,
            top=y + CARD_PAD_TOP + 0.72,
            width=iw,
            height=2.66,
            items=citems,
            font_size=BODY_DENSE,
            space_after=11.0,
            valign=MSO_ANCHOR.MIDDLE,
            lead_color=SLATE_MUTED if is_muted else NAVY,
            body_color=TEXT_MUTED if is_muted else TEXT_DARK,
            bullet_hex="7A8EA3" if is_muted else "002752",
        )
        add_picture_fit(slide, icon_path, left=x + (w - 1.22) / 2.0, top=y + h - CARD_PAD_BOTTOM - 1.22, max_w=1.22, max_h=1.22)


def build_slide_05_datasets_profiling(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Input Datasets & Profiling",
        "Stooq Alignment, Summary Statistics, and Close-Time Verification",
        5,
    )

    t1_headers = ["Asset", "Mean", "St.Dev.", "Skew.", "Kurt.", "Min", "Max"]
    t1_rows = [
        ["SPX", "0.035", "1.374", "-0.770", "16.221", "-12.765", "8.968"],
        ["Gold", "0.033", "0.926", "-0.413", "6.528", "-5.868", "4.605"],
        ["Bitcoin", "0.102", "4.302", "-0.262", "8.485", "-32.360", "23.230"],
        ["Ethereum", "0.092", "5.693", "-0.445", "8.553", "-42.446", "31.151"],
    ]
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP,
        col_widths=[1.05, 0.72, 0.80, 0.78, 0.80, 0.85, 0.85],
        headers=t1_headers,
        rows=t1_rows,
        font_size=10.3,
        row_height=0.36,
        header_height=0.36,
    )

    add_textbox(
        slide,
        left=SLIDE_MARGIN_X,
        top=3.52,
        width=5.85,
        height=0.34,
        text="Paper (Table 1) vs. Replicated Dataset",
        font_size=14.0,
        bold=True,
        color=NAVY,
    )
    cmp_headers = ["Asset", "Paper vs. Repo", "Alignment Note"]
    cmp_rows = [
        ["SPX", "Exact Match", "Fixed 16:00 EST closing bell across all metrics"],
        ["Gold", "Spot xauusd", "Mean 0.033 & St.Dev. 0.926 (not GC=F futures)"],
        ["Bitcoin", "4.305 vs. 4.302", "Early Stooq reciprocal FX rounding (~0.005%)"],
        ["Ethereum", "-42.86 vs. -42.45", "Warsaw midnight (00:00 CET) aligns COVID crash"],
    ]
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=3.92,
        col_widths=[0.95, 1.55, 3.35],
        headers=cmp_headers,
        rows=cmp_rows,
        font_size=10.0,
        row_height=0.56,
        header_height=0.36,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    add_picture_fit(slide, ASSETS_DIR / "chart_slide5_stats.png", left=6.88, top=1.48, max_w=5.65, max_h=2.48)

    add_titled_bullet_card(
        slide,
        left=6.88,
        top=4.12,
        width=5.65,
        height=2.46,
        title="Key Data Alignment Findings",
        items=[
            (
                "ETH Timestamp Discovery:",
                "00:00 UTC feeds distort 12 Mar 2020 to -55.07%; Warsaw midnight matches Table 1 (-42.45%, kurtosis 8.55).",
            ),
            (
                "Common Trading Calendar:",
                "Retains 1,259 aligned trading days across all 4 Stooq feeds (T = 1,258 returns).",
            ),
            (
                "Dual Datasets:",
                "Prepares 4-asset and 2-asset empirical series alongside synthetic ground-truth benchmarks.",
            ),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=8.0,
    )


def build_slide_06_fig1_reproduction(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Empirical Data: Prices & Log-Returns (Fig. 1)",
        "Daily Closing Prices and Percentage Log-Returns (4 June 2018 – 4 June 2023)",
        6,
    )

    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_fig1.png",
        left=SLIDE_MARGIN_X,
        top=1.50,
        max_w=6.05,
        max_h=5.08,
    )

    add_titled_bullet_card(
        slide,
        left=7.10,
        top=CONTENT_TOP,
        width=5.43,
        height=3.74,
        title="Key Return Characteristics (T = 1,258)",
        items=[
            (
                "S&P 500 Tail Shock:",
                "Low typical spread (1.374%), but highest kurtosis (16.221) from March 2020 (-12.77%).",
            ),
            (
                "Gold Stability:",
                "Lowest daily volatility (0.926%), lowest kurtosis (6.528), and tightest range.",
            ),
            (
                "Crypto Volatility:",
                "Bitcoin (4.302%) and Ethereum (5.693%) show persistent bursts (-42.45% / +31.15%).",
            ),
            (
                "Common Calendar:",
                "1,259 aligned Stooq closing prices yield 1,258 daily log-returns × 100.",
            ),
        ],
        title_size=TITLE_PRIMARY,
        font_size=BODY_PRIMARY,
        space_after=12.0,
    )

    add_pipeline_box(
        slide,
        left=7.10,
        top=5.44,
        width=5.43,
        height=1.10,
        title="Cleaned Empirical Datasets Ready for Filtering",
        subtitle="4-Asset Empirical Series (T = 1,258 × 4)  |  2-Asset Subset (SPX & Gold)",
        dark=True,
    )


def build_slide_07_chmsv_model(prs: Presentation, page_num: Union[int, str] = 7) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "ChMSV State-Space Specification",
        "LDL^{T} Cholesky Decomposition and Vectorized particles Architecture", page_num)

    # Left: Compiled math cards + concise takeaways
    cx_l, cw_l = SLIDE_MARGIN_X, 6.08
    add_rounded_card(slide, cx_l, CONTENT_TOP, cw_l, 3.64, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix_l = cx_l + CARD_PAD_X
    iw_l = cw_l - 2 * CARD_PAD_X

    add_textbox(
        slide, left=ix_l, top=CONTENT_TOP + CARD_PAD_TOP, width=iw_l, height=0.28,
        text="1. Observation & Covariance Factorization", font_size=12.5, bold=True, color=NAVY
    )
    add_equation_exact(slide, ASSETS_DIR / "eq_chmsv_obs.png", left=ix_l, top=CONTENT_TOP + 0.52, max_w=iw_l, max_h=0.52)

    add_textbox(
        slide, left=ix_l, top=CONTENT_TOP + 1.14, width=iw_l, height=0.28,
        text="2. Independent Mean-Reverting AR(1) Latent States", font_size=12.5, bold=True, color=NAVY
    )
    add_equation_exact(slide, ASSETS_DIR / "eq_chmsv_ar1.png", left=ix_l, top=CONTENT_TOP + 1.46, max_w=iw_l, max_h=0.82)

    add_textbox(
        slide, left=ix_l, top=CONTENT_TOP + 2.36, width=iw_l, height=0.28,
        text="3. Conditional Volatilities & Dynamic Correlations", font_size=12.5, bold=True, color=NAVY
    )
    add_equation_exact(slide, ASSETS_DIR / "eq_chmsv_corr.png", left=ix_l, top=CONTENT_TOP + 2.68, max_w=iw_l, max_h=0.74)

    add_bullets(
        slide,
        left=SLIDE_MARGIN_X,
        top=5.32,
        width=cw_l,
        height=1.28,
        items=[
            (
                "Guaranteed Positive Definiteness:",
                "Diagonal log-variances and unit lower-triangular Cholesky factors ensure valid covariances.",
            ),
            (
                "Dimensionality:",
                "2-Asset model uses 3 latent states (9 parameters); 4-Asset model uses 10 latent states (30 parameters).",
            ),
        ],
        font_size=BODY_DENSE,
        space_after=7.0,
    )

    # Right vertical architecture pipeline card
    cx, cy, cw, ch = 7.15, CONTENT_TOP, 5.38, 5.04
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="ChMSV Architecture in particles",
        font_size=14.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    steps = [
        ("1. Initial Distribution (PX0)", "Dirac point-mass at unconditional mean (t = 0)"),
        ("2. State Transition Kernel (PX)", "Diagonal Gaussian AR(1) transitions across latent states"),
        ("3. Observation Density (PY)", "Evaluate multivariate Gaussian returns via Cholesky solve"),
    ]
    y_curr = cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP
    for st_title, st_sub in steps:
        add_pipeline_box(slide, left=ix, top=y_curr, width=iw, height=0.74, title=st_title, subtitle=st_sub, dark=False)
        add_textbox(
            slide,
            left=ix,
            top=y_curr + 0.74,
            width=iw,
            height=0.26,
            text="↓",
            font_size=15.0,
            bold=True,
            color=NAVY,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )
        y_curr += 1.00

    add_pipeline_box(
        slide,
        left=ix,
        top=y_curr,
        width=iw,
        height=(cy + ch - CARD_PAD_BOTTOM) - y_curr,
        title="4. State-to-Finance Transforms",
        subtitle="Reconstruct covariance matrix → volatilities & correlations",
        dark=True,
    )


def build_slide_08_simulated_benchmarks(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Simulated Ground-Truth Benchmarks",
        "Controlled Synthetic Testbeds Using Szczepocki (2023) Table 2 Parameters",
        8,
    )

    cx, cy, cw, ch = SLIDE_MARGIN_X, CONTENT_TOP, 4.45, 5.04
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="Synthetic Testbed Configurations",
        font_size=14.5,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )

    sim_headers = ["Config", "2-Asset (p=2)", "4-Asset (p=4)"]
    sim_rows = [
        ["Assets", "SPX, Gold", "SPX, Gold, BTC, ETH"],
        ["States (d_{x})", "3 (h_{1}, h_{2}, q_{21})", "10 (4 h_{i}, 6 q_{ij})"],
        ["Parameters", "9 (Table 2 sub)", "30 (Table 2 full)"],
        ["Length (T)", "500", "1,258"],
        ["Seed / Init", "42 / Dirac(μ)", "42 / Dirac(μ)"],
    ]
    tbl_y = cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP
    add_styled_table(
        slide,
        left=ix,
        top=tbl_y,
        col_widths=[1.12, 1.32, 1.53],
        headers=sim_headers,
        rows=sim_rows,
        font_size=10.2,
        row_height=0.38,
        header_height=0.36,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    add_bullets(
        slide,
        left=ix,
        top=4.68,
        width=iw,
        height=1.70,
        items=[
            (
                "Exact Ground Truth:",
                "Retains exact latent states, volatilities, and correlations to score filtering RMSE.",
            ),
            (
                "Fast Prototyping:",
                "2-asset subset (T = 500) accelerates debugging before full 10D runs.",
            ),
        ],
        font_size=BODY_DENSE,
        space_after=9.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_picture_fit(
        slide,
        PLOTS_DIR / "simulated_chmsv_datasets_overview.png",
        left=5.46,
        top=CONTENT_TOP,
        max_w=7.07,
        max_h=4.32,
    )
    add_textbox(
        slide,
        left=5.46,
        top=5.94,
        width=7.07,
        height=0.58,
        text="Ground-truth simulated volatilities and dynamic correlations for 4-asset (top, T = 1,258) and 2-asset (bottom, T = 500) datasets.",
        font_size=11.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )


def build_slide_09_bpf_sim_tracking(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Bootstrap Particle Filter & Simulated Tracking",
        "Feynman–Kac Implementation and Ground-Truth State Recovery",
        9,
    )

    cx, cy, cw, ch = SLIDE_MARGIN_X, CONTENT_TOP, 4.35, 2.58
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="Feynman–Kac Setup in particles",
        font_size=14.0,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_bullets(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP,
        width=iw,
        height=1.20,
        items=[
            ("Bootstrap SMC:", "N = 1,000 particles in particles.SMC (seed 42)."),
            ("Resampling & Bands:", "Systematic resampling + 5th–95th percentiles."),
        ],
        font_size=BODY_DENSE,
        space_after=7.0,
    )
    add_picture_fit(slide, ASSETS_DIR / "eq_bpf_ess.png", left=ix, top=cy + 1.88, max_w=iw, max_h=0.52)

    trk_headers = ["Simulated Metric (T = 1,258)", "Value"]
    trk_rows = [
        ["SPX Volatility RMSE", "0.180"],
        ["Gold Volatility RMSE", "0.379"],
        ["SPX–Gold Correlation RMSE", "0.026"],
        ["Simulated Log-Likelihood", "-9885.50"],
        ["Mean Daily ESS", "401.3 / 1000"],
    ]
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=4.30,
        col_widths=[3.00, 1.35],
        headers=trk_headers,
        rows=trk_rows,
        font_size=10.4,
        row_height=0.38,
        header_height=0.36,
    )

    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_sim_tracking.png",
        left=5.36,
        top=CONTENT_TOP,
        max_w=7.17,
        max_h=4.44,
    )
    add_textbox(
        slide,
        left=5.36,
        top=6.04,
        width=7.17,
        height=0.52,
        text="True hidden volatilities and correlations (dashed black) track inside 90% particle credibility bands; sharp shocks drop ESS below 500 and trigger resampling.",
        font_size=11.2,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )


def build_slide_10_sensitivity_table2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Monte Carlo Sensitivity & Table 2 Verification",
        "CLT Scaling Across N and Real 4-Asset Log-Likelihood Replication",
        10,
    )

    add_picture_fit(slide, ASSETS_DIR / "chart_slide10_clt.png", left=SLIDE_MARGIN_X, top=1.48, max_w=5.65, max_h=2.72)

    n_headers = ["Particles (N)", "Mean log L", "Std log L", "SE log L", "Mean ESS"]
    n_rows = [
        ["250", "-9904.59", "7.56", "2.39", "103.2"],
        ["500", "-9889.84", "5.28", "1.67", "203.0"],
        ["1000", "-9885.20", "3.66", "1.16", "402.6"],
        ["2000", "-9880.92", "2.89", "0.91", "798.7"],
    ]
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=4.36,
        col_widths=[1.25, 1.25, 1.05, 1.00, 1.10],
        headers=n_headers,
        rows=n_rows,
        font_size=10.2,
        row_height=0.41,
        header_height=0.38,
    )

    add_textbox(
        slide,
        left=6.78,
        top=1.50,
        width=5.75,
        height=0.34,
        text="Real 4-Asset Log-Likelihood vs. Table 2 (N = 1,000)",
        font_size=13.5,
        bold=True,
        color=NAVY,
    )

    t2_headers = ["Metric", "Adap. (γ=0.5)", "Std. (γ=1.0)", "Paper Table 2"]
    t2_rows = [
        ["Mean Log-Lik.", "-9979.09", "-9979.42", "-9972.73"],
        ["logmeanexp (pomp)", "-9962.88", "-9975.17", "-9972.73*"],
        ["Single-Run Std", "9.11", "4.16", "--"],
        ["SE / Jackknife SE", "2.88 / 6.24", "1.32 / 1.12", "0.65 (12 runs)"],
        ["Mean / Min ESS", "404.2 / 2.1", "476.3 / 1.8", "--"],
    ]
    add_styled_table(
        slide,
        left=6.78,
        top=1.88,
        col_widths=[1.75, 1.32, 1.32, 1.36],
        headers=t2_headers,
        rows=t2_rows,
        font_size=9.8,
        row_height=0.35,
        header_height=0.35,
    )

    add_titled_bullet_card(
        slide,
        left=6.78,
        top=4.18,
        width=5.75,
        height=2.22,
        title="Key Diagnostic Takeaways",
        items=[
            ("CLT O(N^{-1/2}) Scaling:", "Empirical Std halves from N=250 to 1,000 (7.56 → 3.66); ESS stays ~40% of N."),
            ("Std vs. SE:", "Paper's 0.65 is a multi-run jackknife SE (12 runs), matching our γ=1.0 SE (1.32 / 1.12)."),
            ("Step Resampling (γ=1.0):", "Halves single-run Std (9.11 → 4.16) under 10D COVID crash shocks."),
        ],
        title_size=15.0,
        font_size=13.2,
        space_after=7.5,
    )


def build_slide_11_fig2_volatilities(prs: Presentation, page_num: Union[int, str] = 11) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Empirical Results: Return Volatilities",
        "Daily Conditional Standard Deviations with 90% Particle Credibility Bands", page_num)

    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_fig2.png",
        left=SLIDE_MARGIN_X,
        top=1.50,
        max_w=6.15,
        max_h=5.08,
    )

    add_titled_bullet_card(
        slide,
        left=7.18,
        top=CONTENT_TOP,
        width=5.35,
        height=3.74,
        title="Volatility Findings (N = 1,000)",
        items=[
            (
                "S&P 500 (SPX):",
                "Calm baseline (~0.7%–1.5%) spiking sharply near ~3.0% during March 2020.",
            ),
            (
                "Spot Gold:",
                "Most stable asset (~0.7%–1.1% baseline), peaking milder near ~2.6%.",
            ),
            (
                "Bitcoin & Ethereum:",
                "High-volatility regimes (BTC ~2%–12%, ETH ~3%–16%) with recurrent bursts.",
            ),
            (
                "Calibrated Uncertainty:",
                "90% credibility bands widen during market stress and reproduce the paper's volatility profiles cleanly.",
            ),
        ],
        title_size=TITLE_PRIMARY,
        font_size=BODY_PRIMARY,
        space_after=12.0,
    )

    add_pipeline_box(
        slide,
        left=7.18,
        top=5.44,
        width=5.35,
        height=1.10,
        title="Empirical Volatility Hierarchy (2018–2023)",
        subtitle="Gold (0.93%) < SPX (1.37%, COVID tail)  <<  BTC (4.30%) < ETH (5.69%)",
        dark=True,
    )


def build_slide_12_fig3_spx_corr(prs: Presentation, page_num: Union[int, str] = 12) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Empirical Results: SPX Correlations",
        "Dynamic Correlations Between S&P 500 and Safe-Haven Candidates", page_num)

    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_fig3.png",
        left=SLIDE_MARGIN_X,
        top=1.52,
        max_w=6.80,
        max_h=4.92,
    )

    add_titled_bullet_card(
        slide,
        left=7.82,
        top=CONTENT_TOP,
        width=4.71,
        height=3.30,
        title="SPX Pairwise Correlations",
        items=[
            (
                "Strictly Positive:",
                "SPX–Gold (~0.03–0.13), SPX–BTC (~0.02–0.21), and SPX–ETH (~0.01–0.14) never turn negative.",
            ),
            (
                "COVID-19 Stress Peak:",
                "All three correlations peak during the March 2020 equity sell-off.",
            ),
            (
                "Dynamic Scale:",
                "Y-axes adapt cleanly around zero to expose regime shifts.",
            ),
        ],
        title_size=TITLE_PRIMARY,
        font_size=BODY_PRIMARY,
        space_after=14.0,
    )

    add_pipeline_box(
        slide,
        left=7.82,
        top=5.02,
        width=4.71,
        height=1.42,
        title="Safe-Haven Verdict (Baur & McDermott, 2010)",
        subtitle="None of Gold, BTC, or ETH is a strong safe haven. Gold offers the best diversifier profile (lowest vol & crisis co-movement).",
        dark=True,
    )


def build_slide_13_fig4_candidate_corr(prs: Presentation, page_num: Union[int, str] = 13) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Empirical Results: Cross-Correlations",
        "Joint 4D Dynamics Among Gold, Bitcoin, and Ethereum", page_num)

    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_fig4.png",
        left=SLIDE_MARGIN_X,
        top=1.52,
        max_w=6.80,
        max_h=4.92,
    )

    add_titled_bullet_card(
        slide,
        left=7.82,
        top=CONTENT_TOP,
        width=4.71,
        height=3.82,
        title="Joint 4D Candidate Dynamics",
        items=[
            (
                "4D Joint Advantage:",
                "Captures cross-candidate co-movement missed by prior 2D studies.",
            ),
            (
                "Gold vs. Crypto:",
                "Low-to-moderate correlation, dipping negative in 2018–19 & 2022.",
            ),
            (
                "BTC vs. ETH:",
                "Strong co-movement (0.40–0.95) with limited mutual diversification.",
            ),
        ],
        title_size=TITLE_PRIMARY,
        font_size=BODY_PRIMARY,
        space_after=14.0,
    )

    add_pipeline_box(
        slide,
        left=7.82,
        top=5.56,
        width=4.71,
        height=1.02,
        title="Portfolio Insight",
        subtitle="Gold provides cross-asset hedging stability, whereas BTC and ETH largely reflect one shared crypto risk factor.",
        dark=True,
    )

def build_slide_14_if2_setup(prs: Presentation, page_num: Union[int, str] = 14) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Iterated Filtering (IF2): Algorithm Setup",
        "Frequentist Maximum Likelihood Estimation via Perturbed Particle Filtering", page_num)

    bullets = [
        (
            "Plug-and-Play MLE:",
            "Estimates all 30 ChMSV parameters jointly in unconstrained (μ, logit(φ), log(σ)) coordinates; no priors required.",
        ),
        (
            "Swarm Carry-Over & Perturbations:",
            "Propagates the full resampled swarm across M = 200 passes (noise σ_{0} = 0.005).",
        ),
        (
            "Continuous Geometric Cooling:",
            "Shrinks perturbation SD by α = 0.5 every 50 passes (N = 1,000) to locate the MLE.",
        ),
    ]
    add_bullets(
        slide,
        left=SLIDE_MARGIN_X,
        top=1.64,
        width=6.05,
        height=3.15,
        items=bullets,
        font_size=BODY_PRIMARY,
        space_after=16.0,
        line_spacing=1.20,
        valign=MSO_ANCHOR.MIDDLE,
        lead_color=NAVY,
        body_color=TEXT_DARK,
        bullet_hex="002752",
    )

    # Compiled IF2 perturbation/cooling equation box
    add_rounded_card(slide, left=SLIDE_MARGIN_X, top=4.98, width=6.05, height=1.60, fill_rgb=CARD_BG, border_rgb=CARD_BORDER, dashed=False)
    add_textbox(
        slide,
        left=SLIDE_MARGIN_X + CARD_PAD_X,
        top=4.98 + CARD_PAD_TOP,
        width=6.05 - 2 * CARD_PAD_X,
        height=0.30,
        text="Parameter Perturbation & Cooling Rule (Ionides et al., 2015)",
        font_size=12.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
    )
    add_picture_fit(
        slide,
        ASSETS_DIR / "eq_if2_cool.png",
        left=SLIDE_MARGIN_X + CARD_PAD_X,
        top=5.56,
        max_w=6.05 - 2 * CARD_PAD_X,
        max_h=0.80,
    )

    # Right active pipeline card
    cx, cy, cw, ch = 7.15, CONTENT_TOP, 5.38, 5.04
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER, dashed=False)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="IF2 Estimation Pipeline",
        font_size=14.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    steps = [
        ("1. Perturbed Parameter Swarm", "Initialize state & parameter particles in unconstrained space"),
        ("2. Augmented Particle Filtering", "Perturb parameters, propagate states, weight & resample daily"),
        ("3. Continuous Cooling & Carry-Over", "Cool perturbation noise geometrically and carry swarm forward"),
    ]
    y_curr = cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP
    for st_title, st_sub in steps:
        add_pipeline_box(slide, left=ix, top=y_curr, width=iw, height=0.74, title=st_title, subtitle=st_sub, muted=False)
        add_textbox(
            slide,
            left=ix,
            top=y_curr + 0.74,
            width=iw,
            height=0.26,
            text="↓",
            font_size=15.0,
            bold=True,
            color=NAVY,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )
        y_curr += 1.00

    add_pipeline_box(
        slide,
        left=ix,
        top=y_curr,
        width=iw,
        height=(cy + ch - CARD_PAD_BOTTOM) - y_curr,
        title="4. Converged MLE & Fixed-PF Evaluation",
        subtitle="10-run synthetic recovery  |  Real 4-asset MLE benchmark",
        dark=True,
        muted=False,
    )


def build_slide_15_if2_results(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Iterated Filtering (IF2): Recovery & Real Fit",
        "Synthetic Parameter Recovery (Table 3) and Empirical 4-Asset Fit (Table 2)",
        15,
    )

    cx, cy, cw, ch = SLIDE_MARGIN_X, CONTENT_TOP, 5.55, 3.16
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER, dashed=False)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="Table 3: Simulated Parameter Recovery (10 Runs)",
        font_size=13.8,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    t3_headers = ["Param Group", "ME Range", "Mean RMSE", "Paper ME"]
    t3_rows = [
        ["Log-Vol (μ_{i})", "-0.16 .. 0.16", "0.264", "-0.23 .. 0.17"],
        ["Log-Vol (φ_{i})", "-0.16 .. 0.03", "0.130", "-0.02 .. 0.08"],
        ["Log-Vol (σ_{ηi})", "-0.02 .. 0.10", "0.152", "-0.05 .. 0.10"],
        ["Cholesky (μ, φ, σ)", "-0.31 .. 0.31", "0.200", "-0.19 .. 0.16"],
    ]
    add_styled_table(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP,
        col_widths=[1.58, 1.18, 0.95, 1.36],
        headers=t3_headers,
        rows=t3_rows,
        font_size=10.2,
        row_height=0.42,
        header_height=0.38,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT],
        muted=False,
    )

    add_titled_bullet_card(
        slide,
        left=SLIDE_MARGIN_X,
        top=4.88,
        width=5.55,
        height=1.70,
        title="Real 4-Asset IF2 Estimates vs. Table 2",
        items=[
            ("10-Run Fixed-PF Fit:", "Logmeanexp -9878.71 (±1.10); mean -9884.33 vs. Table 2 (-9972.73 ±0.65)."),
            ("Parameter Concordance:", "Log-vol φ_{i} matches Table 2 within 0.006–0.020; final IF2 pass -9868.33."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=6.5,
        title_space_after=6.0,
        muted=False,
    )

    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide15_if2.png",
        left=6.58,
        top=CONTENT_TOP,
        max_w=5.95,
        max_h=3.16,
    )

    add_titled_bullet_card(
        slide,
        left=6.58,
        top=4.88,
        width=5.95,
        height=1.70,
        title="Key Estimation Diagnostics",
        items=[
            ("Unbounded Mean Spread:", "As in Szczepocki (2023), unbounded μ_{i} shows largest RMSE (0.21–0.32)."),
            ("Convergence Stability:", "Swarm carry-over, logit(φ), and /50 cooling cut recovery RMSE by ~10x."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=6.5,
        title_space_after=6.0,
        muted=False,
    )


def build_slide_16_bayesian_pmcmc(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Bayesian Estimation: PMMH",
        "Prior Specification, Multi-Chain Posteriors, and Dimensional Scaling",
        16,
    )

    cx, cy, cw, ch = SLIDE_MARGIN_X, CONTENT_TOP, 5.45, 2.90
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER, dashed=False)
    ix = cx + CARD_PAD_X
    iw = cw - 2 * CARD_PAD_X
    add_textbox(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP,
        width=iw,
        height=CARD_TITLE_H,
        text="Bayesian Estimation Setup",
        font_size=TITLE_DENSE,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_bullets(
        slide,
        left=ix,
        top=cy + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP,
        width=iw,
        height=1.18,
        items=[
            ("StructDist Priors:", "Beta(2, 1.5) via LogitD (0 < φ < 1), Normal means, LogNormal σ."),
            ("6-Chain PMMH:", "Dimension-scaled rw_cov in 9D (Nx=500) & 30D (Nx=1,000, γ=1)."),
        ],
        font_size=BODY_DENSE,
        space_after=8.0,
        lead_color=NAVY,
        body_color=TEXT_DARK,
        bullet_hex="002752",
    )
    add_picture_fit(slide, ASSETS_DIR / "eq_bayes_post.png", left=ix, top=cy + 2.02, max_w=iw, max_h=0.68)

    cx2, cy2, cw2, ch2 = SLIDE_MARGIN_X, 4.60, 5.45, 1.98
    add_rounded_card(slide, cx2, cy2, cw2, ch2, fill_rgb=CARD_BG, border_rgb=CARD_BORDER, dashed=False)
    add_textbox(
        slide,
        left=cx2 + CARD_PAD_X,
        top=cy2 + CARD_PAD_TOP,
        width=cw2 - 2 * CARD_PAD_X,
        height=CARD_TITLE_H,
        text="Posterior Parameter Summary",
        font_size=13.8,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    p4_headers = ["Dataset", "Acc. Rate", "Key Metric", "Split R-hat"]
    p4_rows = [
        ["Sim. 2-Asset (p=2)", "29.8%", "5/9 in 95% CI", "1.00–1.47 (med 1.06)"],
        ["Real 4-Asset (p=4)", "7.1%", "log L -9831.2", "3.55–25.6 (med 6.36)"],
    ]
    add_styled_table(
        slide,
        left=cx2 + CARD_PAD_X,
        top=cy2 + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP,
        col_widths=[1.48, 0.85, 1.18, 1.46],
        headers=p4_headers,
        rows=p4_rows,
        font_size=9.8,
        row_height=0.36,
        header_height=0.36,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        muted=False,
    )

    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide16_pmmh.png",
        left=6.48,
        top=CONTENT_TOP,
        max_w=6.05,
        max_h=5.04,
    )


def build_slide_17_head_to_head(prs: Presentation, page_num: Union[int, str] = 17) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Evaluation: IF2 vs. PMMH Comparison",
        "Head-to-Head Frequentist vs. Bayesian Assessment", page_num)

    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide17_comparison.png",
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP,
        max_w=6.15,
        max_h=5.04,
    )

    comp_cards = [
        (
            "1. Estimation Accuracy",
            "On 2-asset truth, IF2 (MAE 0.093, log L -1455.6) and PMMH (MAE 0.112, log L -1456.4) agree closely; on 4-asset real data, both beat the paper baseline (-9859.1 & -9831.2 vs. -9961.0).",
        ),
        (
            "2. Uncertainty & Mixing",
            "In 9D, PMMH delivers well-mixed 95% credible intervals (med R-hat 1.06). In 30D, Std(log L) ~ 6.9 stalls chains (acc 7.1%, med R-hat 6.36), while IF2 converges reliably.",
        ),
        (
            "3. Computational Scaling",
            "One 200-pass IF2 run takes ~1.8 min in 30D; 6 PMMH chains take ~2.3 min (9D, 4k iters) and ~5.6 min (30D, 1.2k iters) in parallel, motivating correlated PMMH or SMC^{2}.",
        ),
    ]
    for idx, (ctitle, cbody) in enumerate(comp_cards):
        cy = CONTENT_TOP + idx * 1.74
        ch = 1.56
        cx, cw = 7.18, 5.35
        add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER, dashed=False)
        ix = cx + CARD_PAD_X
        iw = cw - 2 * CARD_PAD_X
        tb = slide.shapes.add_textbox(
            Inches(ix), Inches(cy + CARD_PAD_TOP), Inches(iw), Inches(ch - CARD_PAD_TOP - CARD_PAD_BOTTOM)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)
        p_t = tf.paragraphs[0]
        p_t.space_after = Pt(6.0)
        p_t.line_spacing = 1.15
        _add_rich_runs(p_t, ctitle, font_size=TITLE_DENSE, bold=True, color=NAVY)
        p_b = tf.add_paragraph()
        p_b.line_spacing = 1.18
        _add_rich_runs(p_b, cbody, font_size=BODY_DENSE, color=TEXT_DARK)


def build_slide_18_discussion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Evaluation", "Discussion, Limitations & Next Steps", 18)

    items = [
        (
            "1. Interpretability of Cholesky Latent States",
            "Raw AR(1) parameters (μ_{ij}, φ_{ij}, σ_{ij}) of q_{ij,t} mix variances and covariances; interpretable volatilities and correlations require reconstructing Σ_{t} = L_{t}V_{t}L_{t}^{T}.",
            False,
        ),
        (
            "2. Weight Degeneracy & Resampling in 10D",
            "During extreme COVID shocks, adaptive resampling (γ = 0.5) drops ESS to ~2.1/1000 and increases log-likelihood Std (9.11); every-step resampling (γ = 1.0) halves variance (Std 4.16).",
            False,
        ),
        (
            "3. Model Specification Boundaries",
            "Current ChMSV assumes symmetric Gaussian innovations without leverage effects (volatility rising faster after negative returns) or heavy-tailed Student-t errors.",
            False,
        ),
        (
            "4. Frequentist IF2 vs. Bayesian PMMH Trade-offs",
            "In 9D both methods agree closely, whereas in 30D Bootstrap PF likelihood noise (Std ~ 6.9) stalls standard PMMH; scaling Bayesian ChMSV requires correlated PMMH or SMC^{2}.",
            False,
        ),
    ]

    y = 1.58
    for title_txt, desc_txt, is_muted in items:
        add_textbox(
            slide,
            left=SLIDE_MARGIN_X,
            top=y,
            width=USABLE_W,
            height=0.36,
            text=title_txt,
            font_size=TITLE_PRIMARY,
            bold=True,
            color=SLATE_MUTED if is_muted else NAVY,
        )
        add_textbox(
            slide,
            left=1.18,
            top=y + 0.38,
            width=USABLE_W - 0.38,
            height=0.72,
            text=desc_txt,
            font_size=13.8,
            italic=is_muted,
            color=TEXT_MUTED if is_muted else TEXT_DARK,
        )
        y += 1.28


def build_slide_19_conclusion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Conclusion", None, 19)

    cx, cy, cw, ch = SLIDE_MARGIN_X, 1.62, USABLE_W, 4.82
    add_rounded_card(slide, cx, cy, cw, ch, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)

    pad_x, pad_top = 0.36, 0.28
    ix = cx + pad_x
    iw = cw - 2 * pad_x

    # Render first 2 active bullets + 2 muted upcoming bullets in one coherent list
    tb = slide.shapes.add_textbox(Inches(ix), Inches(cy + pad_top), Inches(iw), Inches(3.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)

    concl_items = [
        (
            "Phase I (Data & ChMSV Setup):",
            "Aligned 1,258 Stooq trading days matching Table 1 and built vectorized 2D/4D ChMSV StateSpaceModel classes plus synthetic benchmarks.",
            False,
        ),
        (
            "Phase II (Bootstrap PF & Safe-Haven Findings):",
            "Validated tracking RMSE (0.180 SPX vol, 0.026 corr), verified O(N^{-1/2}) CLT scaling, reproduced Table 2 log-likelihood (-9975.17), and confirmed no strong safe haven in Figs. 2–4.",
            False,
        ),
        (
            "Phase III (Iterated Filtering, IF2):",
            "Validated 30-parameter recovery across 10 simulations (RMSE 0.13–0.26) and achieved -9878.71 log-likelihood on real 4-asset data.",
            False,
        ),
        (
            "Phase IV (Bayesian PMMH):",
            "Validated 9D posterior inference (29.8% acc, med R-hat 1.06) and exposed 30D PF-noise mixing limits (-9831.2 exploratory fit vs. IF2 -9859.1).",
            False,
        ),
    ]

    for idx, (lead, body, is_muted) in enumerate(concl_items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(17.0 if idx < len(concl_items) - 1 else 0.0)
        p.line_spacing = 1.15
        _enable_bullet_xml(p, char="•", color_hex="7A8EA3" if is_muted else "002752")
        l_col = SLATE_MUTED if is_muted else NAVY
        b_col = TEXT_MUTED if is_muted else TEXT_DARK
        _add_rich_runs(p, lead + " ", font_size=BODY_PRIMARY, bold=True, color=l_col)
        _add_rich_runs(p, body, font_size=BODY_PRIMARY, bold=False, color=b_col)

    add_hline(slide, left=ix, top=5.14, width=iw, color=CARD_BORDER, weight_pt=1.0)

    tb2 = slide.shapes.add_textbox(Inches(ix), Inches(5.34), Inches(iw), Inches(0.88))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    tf2.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf2.margin_left = tf2.margin_right = tf2.margin_top = tf2.margin_bottom = Inches(0.0)
    p2 = tf2.paragraphs[0]
    p2.line_spacing = 1.2
    _add_rich_runs(p2, "Takeaway: ", font_size=BODY_PRIMARY, bold=True, color=NAVY)
    _add_rich_runs(
        p2,
        "All four phases are implemented and verified in Python (particles), linking state-space filtering, IF2 maximum likelihood, and Bayesian PMMH comparison.",
        font_size=BODY_PRIMARY,
        color=TEXT_DARK,
    )


def build_slide_20_questions(prs: Presentation, page_num: Union[int, str] = 20) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Questions?", None, page_num)

    members = [
        (
            "GH",
            "Gabriel\nHimmelein",
            "Data & Base ChMSV Model\nStooq Data Alignment\nStateSpaceModel Setup\nSynthetic Benchmarks",
            False,
        ),
        (
            "MS",
            "Maria-Giulia\nSalvarani",
            "Bootstrap Particle Filter\nFeynman–Kac Tracking\nCLT & Likelihood Checks\nEmpirical Vols & Corrs",
            False,
        ),
        (
            "TP",
            "Tomàs Planelles\nAlonso",
            "Iterated Filtering (IF2)\nSwarm Carry-Over & Cooling\n30D Parameter Recovery\nReal 4-Asset IF2 MLE",
            False,
        ),
        (
            "MM",
            "Matteo\nMola",
            "Bayesian PMMH Estimation\nStructDist Priors in particles\nMulti-Chain R-hat Checks\nHead-to-Head vs. IF2",
            False,
        ),
    ]

    w = 2.71
    gap = (USABLE_W - 4 * w) / 3.0
    for i, (initials, name, desc, is_muted) in enumerate(members):
        x = SLIDE_MARGIN_X + i * (w + gap)
        y, h = 1.58, 5.00
        add_rounded_card(
            slide,
            left=x,
            top=y,
            width=w,
            height=h,
            fill_rgb=CARD_BG_TBD if is_muted else CARD_BG,
            border_rgb=BORDER_TBD if is_muted else CARD_BORDER,
            dashed=is_muted,
        )

        circ = slide.shapes.add_shape(
            MSO_SHAPE.OVAL,
            Inches(x + (w - 1.18) / 2.0),
            Inches(y + 0.30),
            Inches(1.18),
            Inches(1.18),
        )
        circ.shadow.inherit = False
        circ.fill.solid()
        circ.fill.fore_color.rgb = SLATE_MUTED if is_muted else NAVY
        circ.line.fill.background()
        ctf = circ.text_frame
        ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
        cp = ctf.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        _add_rich_runs(cp, initials, font_size=22.0, bold=True, color=WHITE)

        ix = x + CARD_PAD_X
        iw = w - 2 * CARD_PAD_X
        add_textbox(
            slide,
            left=ix,
            top=y + 1.66,
            width=iw,
            height=0.68,
            text=name,
            font_size=TITLE_DENSE,
            bold=True,
            color=SLATE_MUTED if is_muted else NAVY,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )
        add_hline(slide, left=x + 0.48, top=y + 2.48, width=w - 0.96, color=CARD_BORDER, weight_pt=1.0)
        add_textbox(
            slide,
            left=ix,
            top=y + 2.70,
            width=iw,
            height=1.96,
            text=desc,
            font_size=BODY_DENSE,
            color=TEXT_MUTED if is_muted else TEXT_DARK,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
            line_spacing=1.28,
        )



def build_slide_02_agenda_compact(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Agenda", None, 2)

    sections = [
        ("Motivation & Empirical Data", "01"),
        ("ChMSV State-Space Model in particles", "02"),
        ("Bootstrap Particle Filter & Safe-Haven Results", "03"),
        ("Parameter Inference: Iterated Filtering (IF2) & Bayesian PMMH", "04"),
        ("Head-to-Head Comparison, Limitations & Conclusion", "05"),
    ]
    start_y = 1.72
    step_y = 0.96
    for i, (label, num) in enumerate(sections):
        y = start_y + i * step_y
        add_textbox(
            slide, left=1.10, top=y, width=0.38, height=0.46,
            text="•", font_size=22.0, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(
            slide, left=1.48, top=y, width=8.47, height=0.46,
            text=label, font_size=21.0, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(
            slide, left=10.05, top=y, width=0.75, height=0.46,
            text=num, font_size=21.0, bold=True, color=NAVY, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE,
        )
        if i < len(sections) - 1:
            add_hline(slide, left=1.40, top=y + 0.64, width=9.40, color=DIVIDER, weight_pt=0.85)


def build_slide_03_motivation_and_data(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Motivation & Empirical Data",
        "Dynamic Safe-Haven Testing Across Four Asset Classes (2018–2023)",
        3,
    )

    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_fig1.png",
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP - 0.04,
        max_w=7.12,
        max_h=5.08,
    )

    rx, rw = 8.14, 4.39
    add_titled_bullet_card(
        slide,
        left=rx,
        top=CONTENT_TOP,
        width=rw,
        height=3.86,
        title="Why Joint 4D ChMSV?",
        items=[
            ("Safe-Haven Test:", "Static correlations hide crisis spikes; a strong safe haven stays negatively correlated with SPX in turmoil."),
            ("Tail & Crypto Regimes:", "SPX shows COVID kurtosis (16.22), Gold is calmest (0.93% std), while BTC/ETH burst sharply (4.3%–5.7% std)."),
            ("Clean Alignment:", "1,259 Stooq closes (Warsaw midnight ETH) yield 1,258 returns."),
        ],
        title_size=TITLE_PRIMARY,
        font_size=BODY_DENSE,
        space_after=10.0,
    )

    add_pipeline_box(
        slide,
        left=rx,
        top=5.58,
        width=rw,
        height=1.00,
        title="Empirical Universe: T = 1,258 Daily Returns",
        subtitle="SPX, Gold, Bitcoin & Ethereum  |  Jun 2018 – Jun 2023",
        dark=True,
    )


def build_slide_05_bpf_tracking_visual(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Bootstrap Particle Filter & Simulated Tracking",
        "Feynman–Kac Implementation and Ground-Truth State Recovery (p = 4)",
        5,
    )

    lx, lw = SLIDE_MARGIN_X, 4.18
    # Top setup card with ESS equation
    add_rounded_card(slide, lx, CONTENT_TOP, lw, 3.04, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix = lx + CARD_PAD_X
    iw = lw - 2 * CARD_PAD_X
    add_textbox(
        slide, left=ix, top=CONTENT_TOP + CARD_PAD_TOP, width=iw, height=CARD_TITLE_H,
        text="Feynman–Kac Setup in particles", font_size=TITLE_DENSE, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    add_bullets(
        slide,
        left=ix,
        top=CONTENT_TOP + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP,
        width=iw,
        height=1.55,
        items=[
            ("Bootstrap SMC:", "N = 1,000 particles in particles.SMC (seed 42) on 10D latent state."),
            ("Resampling & Bands:", "Systematic resampling + 5th–95th particle credibility bands."),
        ],
        font_size=BODY_DENSE,
        space_after=8.0,
    )
    add_equation_exact(
        slide,
        ASSETS_DIR / "eq_bpf_ess.png",
        left=ix,
        top=CONTENT_TOP + 2.18,
        max_w=iw,
        max_h=0.66,
    )

    # Compact 5-row Simulated Metrics table for visual variety
    add_styled_table(
        slide,
        left=lx,
        top=4.74,
        col_widths=[2.78, 1.40],
        headers=["Simulated Metric (T = 1,258)", "Value"],
        rows=[
            ["SPX Volatility RMSE", "0.180"],
            ["Gold Volatility RMSE", "0.379"],
            ["SPX–Gold Correlation RMSE", "0.026"],
            ["Simulated Log-Likelihood", "-9885.50"],
            ["Mean Daily ESS", "401.3 / 1000"],
        ],
        font_size=10.8,
        row_height=0.30,
        header_height=0.34,
    )

    # Right 4-panel tracking + ESS figure
    add_picture_fit(
        slide,
        ASSETS_DIR / "pres_sim_tracking.png",
        left=5.18,
        top=CONTENT_TOP - 0.04,
        max_w=7.35,
        max_h=4.68,
    )
    add_textbox(
        slide,
        left=5.18,
        top=6.20,
        width=7.35,
        height=0.38,
        text="True hidden states (dashed black) track inside 90% credibility bands; sharp shocks drop ESS below 500.",
        font_size=11.5,
        italic=True,
        color=STEEL,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


def build_slide_06_clt_resampling_visual(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Monte Carlo CLT Scaling & Resampling",
        "Variance Decay Across N and Real 4-Asset Log-Likelihood Verification",
        6,
    )

    # Top-left: Enlarged CLT variance decay + ESS chart
    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide10_clt.png",
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP - 0.04,
        max_w=5.70,
        max_h=3.40,
    )
    # Top-right: Enlarged Adaptive vs. Every-Step Resampling & Table 2 chart
    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide6_resampling.png",
        left=6.68,
        top=CONTENT_TOP - 0.04,
        max_w=5.85,
        max_h=3.40,
    )

    # Bottom full-width crisp takeaways card (no redundant CLT table; exact numbers in App. A2)
    add_titled_bullet_card(
        slide,
        left=SLIDE_MARGIN_X,
        top=5.02,
        width=USABLE_W,
        height=1.56,
        title="Key Monte Carlo Diagnostic Takeaways",
        items=[
            ("CLT O(N^{-1/2}) Scaling:", "Empirical Std(log L) halves from N=250 to 1,000 (7.56 → 3.66) while ESS stays ~40% of N."),
            ("Every-Step Resampling (γ=1.0):", "Halves 10D COVID-shock variance (9.11 → 4.16) and matches Szczepocki (2023) (-9975.17 vs. -9972.73)."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=7.0,
        title_space_after=6.5,
    )

def build_slide_11_if2_results_visual(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Iterated Filtering (IF2): Recovery & Real Fit",
        "30-Parameter Synthetic Recovery and Empirical 4-Asset MLE",
        11,
    )

    # Top full-width 3-panel visual chart (Trajectory + Bias Range vs. Paper + Mean RMSE)
    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide15_if2.png",
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP - 0.04,
        max_w=USABLE_W,
        max_h=3.26,
    )

    # Bottom 2 balanced takeaway cards
    gap_x = 0.28
    cw = (USABLE_W - gap_x) / 2.0
    cy, ch = 4.90, 1.68
    add_titled_bullet_card(
        slide,
        left=SLIDE_MARGIN_X,
        top=cy,
        width=cw,
        height=ch,
        title="Real 4-Asset Fit vs. Paper Benchmark",
        items=[
            ("10-Run Fixed-PF:", "-9878.71 (±1.10) vs. Paper MLE (-9972.73)."),
            ("Parameter Concordance:", "Log-vol φ_{i} matches Paper MLE (<0.02)."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=6.5,
        title_space_after=6.0,
    )
    add_titled_bullet_card(
        slide,
        left=SLIDE_MARGIN_X + cw + gap_x,
        top=cy,
        width=cw,
        height=ch,
        title="Convergence & Recovery Insights",
        items=[
            ("Bias Alignment:", "Repo ME ranges overlap Szczepocki (2023) across all 4 parameter groups around zero."),
            ("Swarm Carry-Over:", "logit(φ) + /50 geometric cooling cuts recovery RMSE by ~10x."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=6.5,
        title_space_after=6.0,
    )

def build_slide_12_pmmh_visual(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Bayesian Estimation: PMMH",
        "Prior Specification, 9D Posterior Credibility, and 30D Noise Scaling",
        12,
    )

    lx, lw = SLIDE_MARGIN_X, 4.78
    # Top-left: Bayesian Setup + Posterior Formula
    add_rounded_card(slide, lx, CONTENT_TOP, lw, 3.24, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    ix = lx + CARD_PAD_X
    iw = lw - 2 * CARD_PAD_X
    add_textbox(
        slide, left=ix, top=CONTENT_TOP + CARD_PAD_TOP, width=iw, height=CARD_TITLE_H,
        text="Bayesian Estimation Setup", font_size=TITLE_DENSE, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    add_bullets(
        slide,
        left=ix,
        top=CONTENT_TOP + CARD_PAD_TOP + CARD_TITLE_H + CARD_TITLE_GAP,
        width=iw,
        height=1.70,
        items=[
            ("StructDist Priors:", "Beta(2, 1.5) via LogitD (0 < φ < 1), Normal means μ, and LogNormal σ."),
            ("6-Chain PMMH:", "Dimension-scaled random-walk covariance in 9D (N=500) and 30D (N=1,000, γ=1.0)."),
            ("Dimensional Wall:", "In 30D, PF noise (Std ≈ 6.9) exceeds the ~1.5 limit, stalling MH mixing."),
        ],
        font_size=BODY_DENSE,
        space_after=8.0,
    )
    add_equation_exact(
        slide,
        ASSETS_DIR / "eq_bayes_post.png",
        left=ix,
        top=CONTENT_TOP + 2.46,
        max_w=iw,
        max_h=0.52,
    )

    # Bottom-left: Compact 2-row PMMH summary table
    add_rounded_card(slide, lx, 4.86, lw, 1.72, fill_rgb=CARD_BG, border_rgb=CARD_BORDER)
    add_textbox(
        slide, left=ix, top=4.86 + CARD_PAD_TOP, width=iw, height=0.30,
        text="6-Chain Mixing Summary", font_size=TITLE_DENSE, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    add_styled_table(
        slide,
        left=ix,
        top=5.42,
        col_widths=[1.46, 0.64, 1.16, 1.04],
        headers=["Dataset", "Acc.", "Fit / CI", "R-hat"],
        rows=[
            ["Sim. 2-Asset (9D)", "29.8%", "5/9 in 95% CI", "med 1.06"],
            ["Real 4-Asset (30D)", "7.1%", "log L -9831.2", "med 6.36"],
        ],
        font_size=10.2,
        row_height=0.31,
        header_height=0.34,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
    )

    # Right: BIG 3-panel PMMH chart
    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide16_pmmh.png",
        left=5.78,
        top=CONTENT_TOP - 0.04,
        max_w=6.75,
        max_h=5.08,
    )


def build_slide_14_limitations_conclusion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Limitations & Conclusion",
        "Model Boundaries, Next Steps & Verified Project Takeaways",
        14,
    )

    # Left column: 3 crisp, non-redundant Limitations with clean horizontal dividers (no vertical blue bars)
    lx, lw = SLIDE_MARGIN_X, 6.20
    add_textbox(
        slide, left=lx, top=CONTENT_TOP, width=lw, height=0.38,
        text="Model Boundaries & Future Extensions", font_size=TITLE_PRIMARY, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    lims = [
        (
            "1. Latent Cholesky Interpretability",
            "Raw AR(1) Cholesky states mix variances and covariances; interpretable volatilities and correlations require reconstructing the full covariance matrix.",
        ),
        (
            "2. Weight Degeneracy Under Extreme Crashes",
            "During COVID shocks, adaptive ESS drops to ~2.1/1000 (Std 9.11); every-step resampling (γ=1.0) halves variance (Std 4.16) cleanly.",
        ),
        (
            "3. Symmetric Gaussian Innovations",
            "Current ChMSV omits leverage effects (asymmetric volatility after negative returns) and heavy-tailed Student-t shocks; correlated PMMH or SMC^{2} would unlock full 30D Bayesian inference.",
        ),
    ]
    cur_y = CONTENT_TOP + 0.52
    for idx_l, (lt, lb) in enumerate(lims):
        blk_h = 1.26 if idx_l < 2 else 1.54
        tb = slide.shapes.add_textbox(Inches(lx), Inches(cur_y), Inches(lw), Inches(blk_h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.0)
        p1 = tf.paragraphs[0]
        p1.space_after = Pt(5.0)
        _add_rich_runs(p1, lt, font_size=TITLE_DENSE, bold=True, color=NAVY)
        p2 = tf.add_paragraph()
        p2.line_spacing = 1.20
        _add_rich_runs(p2, lb, font_size=BODY_DENSE, color=TEXT_DARK)
        cur_y += blk_h
        if idx_l < 2:
            add_hline(slide, left=lx, top=cur_y + 0.08, width=lw, color=CARD_BORDER, weight_pt=0.85)
            cur_y += 0.20

    # Right column: Tall Dark Navy Conclusion panel with white bullets and generous Primary typography
    rx, rw = 7.36, 5.17
    add_rounded_card(slide, rx, CONTENT_TOP, rw, 5.04, fill_rgb=NAVY, border_rgb=None, adj=0.03)
    ix, iw = rx + 0.28, rw - 0.56
    tb_c = slide.shapes.add_textbox(Inches(ix), Inches(CONTENT_TOP + 0.24), Inches(iw), Inches(4.56))
    tf_c = tb_c.text_frame
    tf_c.word_wrap = True
    tf_c.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_c.margin_left = tf_c.margin_right = tf_c.margin_top = tf_c.margin_bottom = Inches(0.0)

    p_hdr = tf_c.paragraphs[0]
    p_hdr.space_after = Pt(16.0)
    _add_rich_runs(p_hdr, "Key Project Conclusions", font_size=19.0, bold=True, color=WHITE)

    concl_pts = [
        ("Empirical Alignment:", "1,258 Stooq returns verified; Warsaw midnight ETH aligns the 2020 crash."),
        ("Safe-Haven Verdict:", "No asset is a strong safe haven; Gold is the most stable diversifier."),
        ("Frequentist IF2 (30D):", "Converges reliably in 30D, beating the paper baseline (-9878.71 vs. -9972.73)."),
        ("Bayesian PMMH:", "Delivers calibrated 9D posteriors (R-hat 1.06) and quantifies the 30D PF-noise barrier."),
    ]
    for ci, (lead, body) in enumerate(concl_pts):
        pc = tf_c.add_paragraph()
        pc.space_after = Pt(16.0 if ci < len(concl_pts) - 1 else 0.0)
        pc.line_spacing = 1.22
        _enable_bullet_xml(pc, char="•", color_hex="FFFFFF")
        _add_rich_runs(pc, lead + " ", font_size=BODY_PRIMARY, bold=True, color=WHITE)
        _add_rich_runs(pc, body, font_size=BODY_PRIMARY, bold=False, color=SOFT_WHITE)

def build_slide_a1_appendix_table1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Appendix A1: Empirical Dataset Profiling",
        "Backup Slide: Stooq Summary Statistics (Table 1) & Close-Time Verification",
        "A1",
    )
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP,
        col_widths=[1.10, 0.80, 0.86, 0.86, 0.88, 0.90, 0.88],
        headers=["Asset", "Mean", "St.Dev.", "Skew.", "Kurt.", "Min", "Max"],
        rows=[
            ["SPX", "0.035", "1.374", "-0.770", "16.221", "-12.765", "8.968"],
            ["Gold", "0.033", "0.926", "-0.413", "6.528", "-5.868", "4.605"],
            ["Bitcoin", "0.102", "4.302", "-0.262", "8.485", "-32.360", "23.230"],
            ["Ethereum", "0.092", "5.693", "-0.445", "8.553", "-42.446", "31.151"],
        ],
        font_size=10.3,
        row_height=0.38,
    )
    add_textbox(
        slide, left=SLIDE_MARGIN_X, top=3.62, width=6.28, height=0.34,
        text="Paper (Table 1) vs. Replicated Dataset", font_size=14.0, bold=True, color=NAVY,
    )
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=4.00,
        col_widths=[1.02, 1.56, 3.70],
        headers=["Asset", "Paper vs. Repo", "Alignment Note"],
        rows=[
            ["SPX", "Exact Match", "Fixed 16:00 EST closing bell across all metrics"],
            ["Gold", "Spot xauusd", "Mean 0.033 & St.Dev. 0.926 (not GC=F futures)"],
            ["Bitcoin", "4.305 vs. 4.302", "Early Stooq reciprocal FX rounding (~0.005%)"],
            ["Ethereum", "-42.86 vs. -42.45", "Warsaw midnight (00:00 CET) aligns COVID crash"],
        ],
        font_size=10.0,
        row_height=0.51,
        header_height=0.38,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )
    add_picture_fit(
        slide,
        ASSETS_DIR / "chart_slide5_stats.png",
        left=7.30,
        top=CONTENT_TOP,
        max_w=5.23,
        max_h=2.40,
    )
    add_titled_bullet_card(
        slide,
        left=7.30,
        top=4.06,
        width=5.23,
        height=2.52,
        title="Key Data Alignment Findings",
        items=[
            ("ETH Timestamp Discovery:", "00:00 UTC feeds distort 12 Mar 2020 to -55.07%; Warsaw midnight matches Table 1 (-42.45%, kurtosis 8.55)."),
            ("Common Trading Calendar:", "Retains 1,259 aligned trading days across all 4 Stooq feeds (T = 1,258 returns)."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=8.0,
    )


def build_slide_a2_appendix_table2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Appendix A2: Synthetic Testbeds & Table 2 Metrics",
        "Backup Slide: Detailed CLT Particle Counts and Log-Likelihood Tables",
        "A2",
    )
    # Left: Synthetic Testbeds table + CLT Particle Count table
    add_textbox(
        slide, left=SLIDE_MARGIN_X, top=CONTENT_TOP, width=5.55, height=0.34,
        text="Synthetic Ground-Truth Configurations", font_size=TITLE_DENSE, bold=True, color=NAVY,
    )
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP + 0.40,
        col_widths=[1.45, 1.90, 2.20],
        headers=["Config", "2-Asset (p=2)", "4-Asset (p=4)"],
        rows=[
            ["Assets", "SPX, Gold", "SPX, Gold, BTC, ETH"],
            ["States (d_{x})", "3 (h_{1}, h_{2}, q_{21})", "10 (4 h_{i}, 6 q_{ij})"],
            ["Parameters", "9 (Table 2 sub)", "30 (Table 2 full)"],
            ["Length (T)", "500", "1,258"],
        ],
        font_size=10.2,
        row_height=0.38,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )
    add_textbox(
        slide, left=SLIDE_MARGIN_X, top=4.06, width=5.55, height=0.34,
        text="Simulated 4-Asset CLT Scaling (10 Runs per N)", font_size=TITLE_DENSE, bold=True, color=NAVY,
    )
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=4.46,
        col_widths=[1.25, 1.25, 1.00, 1.00, 1.05],
        headers=["Particles (N)", "Mean log L", "Std log L", "SE log L", "Mean ESS"],
        rows=[
            ["250", "-9904.59", "7.56", "2.39", "103.2"],
            ["500", "-9889.84", "5.28", "1.67", "203.0"],
            ["1000", "-9885.20", "3.66", "1.16", "402.6"],
            ["2000", "-9880.92", "2.89", "0.91", "798.7"],
        ],
        font_size=10.2,
        row_height=0.40,
        header_height=0.38,
    )

    # Right: Real 4-Asset Log-Likelihood vs. Table 2
    rx = 6.68
    add_textbox(
        slide, left=rx, top=CONTENT_TOP, width=5.85, height=0.34,
        text="Real 4-Asset Log-Likelihood vs. Paper Table 2 (N = 1,000)", font_size=TITLE_DENSE, bold=True, color=NAVY,
    )
    add_styled_table(
        slide,
        left=rx,
        top=CONTENT_TOP + 0.40,
        col_widths=[1.85, 1.35, 1.35, 1.30],
        headers=["Metric", "Adap. (γ=0.5)", "Step (γ=1.0)", "Paper Table 2"],
        rows=[
            ["Mean Log-Lik.", "-9975.09", "-9975.42", "-9972.73"],
            ["logmeanexp (pomp)", "-9962.88", "-9975.17", "-9972.73*"],
            ["Single-Run Std", "9.11", "4.16", "--"],
            ["SE / Jackknife SE", "2.88 / 6.24", "1.32 / 1.12", "0.65 (12 runs)"],
            ["Mean / Min ESS", "404.2 / 2.1", "476.3 / 1.8", "--"],
        ],
        font_size=10.2,
        row_height=0.46,
        header_height=0.40,
    )
    add_titled_bullet_card(
        slide,
        left=rx,
        top=4.84,
        width=5.85,
        height=1.74,
        title="Note on pomp logmeanexp vs. Single-Run Std",
        items=[
            ("Variance Reduction:", "Every-step resampling (γ=1.0) halves single-run variance under extreme 10D COVID crashes."),
            ("Reproducibility:", "10-run jackknife SE (1.12) aligns with Szczepocki (2023) 12-run pomp SE (0.65)."),
        ],
        title_size=TITLE_DENSE,
        font_size=BODY_DENSE,
        space_after=6.5,
        title_space_after=6.0,
    )


def build_slide_a3_appendix_estimation_tables(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(
        slide,
        "Appendix A3: IF2 & PMMH Summary Tables",
        "Backup Slide: Table 3 Parameter Recovery (10 Runs) & Multi-Chain PMMH Metrics",
        "A3",
    )
    # Top: Table 3 Simulated Parameter Recovery
    add_textbox(
        slide, left=SLIDE_MARGIN_X, top=CONTENT_TOP, width=USABLE_W, height=0.34,
        text="IF2 Table 3: Simulated 30-Parameter Recovery Across 10 Independent Runs", font_size=TITLE_DENSE, bold=True, color=NAVY,
    )
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=CONTENT_TOP + 0.40,
        col_widths=[3.10, 2.85, 2.85, 2.93],
        headers=["Parameter Group", "Repo ME Range", "Repo Mean RMSE", "Paper Table 3 ME"],
        rows=[
            ["Log-Vol Means (μ_{i})", "-0.16 .. 0.16", "0.264", "-0.23 .. 0.17"],
            ["Log-Vol Persistence (φ_{i})", "-0.16 .. 0.03", "0.130", "-0.02 .. 0.08"],
            ["Log-Vol Noise (σ_{η,i})", "-0.02 .. 0.10", "0.152", "-0.05 .. 0.10"],
            ["Cholesky Factors (q_{ij}: μ, φ, σ)", "-0.31 .. 0.31", "0.200", "-0.19 .. 0.16"],
        ],
        font_size=11.0,
        row_height=0.44,
        header_height=0.42,
    )

    # Bottom: PMMH Summary Table
    add_textbox(
        slide, left=SLIDE_MARGIN_X, top=4.34, width=USABLE_W, height=0.34,
        text="Bayesian PMMH: 6-Chain Posterior & Mixing Diagnostics", font_size=TITLE_DENSE, bold=True, color=NAVY,
    )
    add_styled_table(
        slide,
        left=SLIDE_MARGIN_X,
        top=4.74,
        col_widths=[2.50, 1.55, 2.40, 2.60, 2.68],
        headers=["Dataset & Dim", "Acc. Rate", "Fit / Coverage", "Split R-hat", "Runtime (6 Chains)"],
        rows=[
            ["Simulated 2-Asset (9D)", "29.8%", "5/9 in 95% CI (MAE 0.112)", "1.00–1.47 (med 1.06)", "~2.3 min (4k iters)"],
            ["Real 4-Asset (30D)", "7.1%", "log L -9831.2 (exploratory)", "3.55–25.6 (med 6.36)", "~5.6 min (1.2k iters)"],
        ],
        font_size=11.0,
        row_height=0.52,
        header_height=0.42,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
    )


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    # 15 Main Presentation Slides (~12m 15s speaking budget)
    build_slide_01_title(prs)
    build_slide_02_agenda_compact(prs)
    build_slide_03_motivation_and_data(prs)
    build_slide_07_chmsv_model(prs, page_num=4)
    build_slide_05_bpf_tracking_visual(prs)
    build_slide_06_clt_resampling_visual(prs)
    build_slide_11_fig2_volatilities(prs, page_num=7)
    build_slide_12_fig3_spx_corr(prs, page_num=8)
    build_slide_13_fig4_candidate_corr(prs, page_num=9)
    build_slide_14_if2_setup(prs, page_num=10)
    build_slide_11_if2_results_visual(prs)
    build_slide_12_pmmh_visual(prs)
    build_slide_17_head_to_head(prs, page_num=13)
    build_slide_14_limitations_conclusion(prs)
    build_slide_20_questions(prs, page_num=15)

    # 3 Backup / Appendix Slides (detailed tables for Q&A)
    build_slide_a1_appendix_table1(prs)
    build_slide_a2_appendix_table2(prs)
    build_slide_a3_appendix_estimation_tables(prs)

    prs.save(str(OUTPUT_PPTX))
    print(f"Saved {len(prs.slides)}-slide ENSAE presentation (15 main + 3 appendix) to: {OUTPUT_PPTX}")


if __name__ == "__main__":
    main()
