"""Shared editable slide primitives and a PDF renderer."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BG, INK, MUTED = "#F5F7F9", "#193249", "#5C6C7A"
TEAL, ORANGE, PURPLE, BLUE, GRAY = "#00877A", "#C96935", "#8B619F", "#4778B3", "#7A8587"
WHITE, LINE, PALE = "#FFFFFF", "#DFE6EB", "#E4F2EE"
FONT = "DejaVu Sans"
FONTFILE = "/usr/share/fonts/TTF/DejaVuSans.ttf"
BOLDFILE = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
slides = []
layout_warnings = []


def slide(section, title, sub="", source="", notes="", seconds=0, dark=False):
    s = {
        "section": section,
        "title": title,
        "sub": sub,
        "source": source,
        "notes": notes,
        "seconds": seconds,
        "dark": dark,
        "items": [],
    }
    slides.append(s)
    rect(s, 0, 0, 16, 9, INK if dark else BG)
    rect(s, 0.65, 0.48, 0.30, 0.07, TEAL if not dark else "#67D7BC")
    txt(s, 1.08, 0.37, 13.8, 0.3, section.upper(), 11, TEAL if not dark else "#67D7BC", True)
    txt(s, 0.65, 0.95, 14.65, 1.0, title, 31, WHITE if dark else INK, True)
    if sub:
        txt(s, 0.68, 2.0, 14.4, 0.55, sub, 16, "#BED0D1" if dark else MUTED)
    line(s, 0.65, 8.40, 15.35, 8.40, "#425B62" if dark else LINE)
    txt(
        s,
        0.67,
        8.55,
        12,
        0.25,
        source or "EDGE AGENT ENERGY BENCH  /  EVALUATION 1",
        9.3,
        "#BED0D1" if dark else MUTED,
    )
    txt(
        s,
        14.35,
        8.52,
        1,
        0.3,
        f"{len(slides):02}",
        11,
        "#BED0D1" if dark else MUTED,
        True,
        align="right",
    )
    return s


def rect(s, x, y, w, h, color, border=None):
    s["items"].append(
        {"kind": "rect", "x": x, "y": y, "w": w, "h": h, "color": color, "border": border}
    )


def line(s, x, y, x2, y2, color=LINE, width=1):
    s["items"].append(
        {"kind": "line", "x": x, "y": y, "x2": x2, "y2": y2, "color": color, "width": width}
    )


def txt(s, x, y, w, h, text, size=20, color=INK, bold=False, align="left"):
    s["items"].append(
        {
            "kind": "text",
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "text": str(text),
            "size": size,
            "color": color,
            "bold": bold,
            "align": align,
        }
    )


def image(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    aw, ah = iw * scale, ih * scale
    s["items"].append(
        {
            "kind": "image",
            "path": str(path),
            "x": x + (w - aw) / 2,
            "y": y + (h - ah) / 2,
            "w": aw,
            "h": ah,
        }
    )


def card(s, x, y, w, h, label, value, detail="", color=TEAL):
    rect(s, x, y, w, h, WHITE)
    rect(s, x, y, 0.055, h, color)
    txt(s, x + 0.23, y + 0.20, w - 0.45, 0.4, label, 13, MUTED, True)
    txt(s, x + 0.23, y + 0.75, w - 0.45, 0.85, value, 37, color, True)
    if detail:
        txt(s, x + 0.23, y + 1.7, w - 0.45, h - 1.8, detail, 16, INK)


def callout(s, x, y, w, h, title, body, color=TEAL):
    rect(s, x, y, w, h, PALE if color == TEAL else "#FAEBE3")
    txt(s, x + 0.24, y + 0.18, w - 0.48, 0.65, title, 21, color, True)
    if body:
        txt(s, x + 0.24, y + 0.93, w - 0.48, h - 1.02, body, 17, INK)


def table(s, x, y, width, widths, headers, body, row_h=0.52, size=15):
    ys = y
    for idx, row in enumerate([headers] + body):
        rect(s, x, ys, width, row_h, INK if idx == 0 else (WHITE if idx % 2 else "#EAF0ED"))
        xx = x
        for j, value in enumerate(row):
            w = width * widths[j]
            txt(
                s,
                xx + 0.12,
                ys + 0.13,
                w - 0.22,
                row_h - 0.14,
                value,
                size,
                WHITE if idx == 0 else INK,
                idx == 0,
            )
            xx += w
        ys += row_h


def wrap(item):
    f = ImageFont.truetype(BOLDFILE if item["bold"] else FONTFILE, round(item["size"] * 4))
    maxwidth = item["w"] * 72 * 4
    lines = []
    for para in item["text"].split("\n"):
        if not para:
            lines.append("")
            continue
        current = ""
        for word in para.split():
            trial = (current + " " + word).strip()
            if f.getlength(trial) > maxwidth and current:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    height = len(lines) * item["size"] * 1.2 / 72
    if height > item["h"] + 0.08:
        layout_warnings.append(
            {"text": item["text"], "required_height": height, "allowed_height": item["h"]}
        )
    return lines


def rgb(c):
    return RGBColor.from_string(c.lstrip("#"))


def render(out):
    OUT = Path(out)
    prs = Presentation()
    prs.slide_width = Inches(16)
    prs.slide_height = Inches(9)
    prs.core_properties.title = "Energy per Successful Agentic Task"
    prs.core_properties.subject = "Evaluation 1: Problem, Baseline and Experimental Plan"
    prs.core_properties.author = "Edge Agent Energy Bench project team"
    prs.core_properties.keywords = "quantization, agent evaluation, energy, M4, RTX, Pareto"

    with PdfPages(OUT / "presentation.pdf") as pdf:
        for i, s in enumerate(slides):
            ps = prs.slides.add_slide(prs.slide_layouts[6])
            ps.notes_slide.notes_text_frame.text = f"{'BACKUP' if not s['seconds'] else str(s['seconds']) + ' seconds'}\n\n{s['notes']}"
            fig = plt.figure(figsize=(16, 9))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 16)
            ax.set_ylim(9, 0)
            ax.axis("off")
            for it in s["items"]:
                k = it["kind"]
                x, y = it["x"], it["y"]
                if k == "rect":
                    ax.add_patch(
                        Rectangle(
                            (x, y),
                            it["w"],
                            it["h"],
                            facecolor=it["color"],
                            edgecolor=it["border"] or "none",
                            lw=0.8,
                        )
                    )
                    sh = ps.shapes.add_shape(
                        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(it["w"]), Inches(it["h"])
                    )
                    sh.fill.solid()
                    sh.fill.fore_color.rgb = rgb(it["color"])
                    if it["border"]:
                        sh.line.color.rgb = rgb(it["border"])
                    else:
                        sh.line.fill.background()
                elif k == "line":
                    ax.plot([x, it["x2"]], [y, it["y2"]], color=it["color"], lw=it["width"])
                    sh = ps.shapes.add_connector(
                        MSO_CONNECTOR.STRAIGHT,
                        Inches(x),
                        Inches(y),
                        Inches(it["x2"]),
                        Inches(it["y2"]),
                    )
                    sh.line.color.rgb = rgb(it["color"])
                    sh.line.width = Pt(it["width"])
                elif k == "image":
                    ax.imshow(
                        Image.open(it["path"]),
                        extent=[x, x + it["w"], y + it["h"], y],
                        aspect="auto",
                        zorder=2,
                    )
                    ps.shapes.add_picture(
                        it["path"],
                        Inches(x),
                        Inches(y),
                        width=Inches(it["w"]),
                        height=Inches(it["h"]),
                    )
                else:
                    lines = wrap(it)
                    xx = x + it["w"] if it["align"] == "right" else x
                    for j, text_line in enumerate(lines):
                        ax.text(
                            xx,
                            y + j * it["size"] * 1.2 / 72,
                            text_line,
                            fontsize=it["size"],
                            fontfamily=FONT,
                            fontweight="bold" if it["bold"] else "normal",
                            color=it["color"],
                            va="top",
                            ha=it["align"],
                            url=it.get("url"),
                        )
                    box = ps.shapes.add_textbox(
                        Inches(x), Inches(y), Inches(it["w"]), Inches(it["h"])
                    )
                    tf = box.text_frame
                    tf.clear()
                    tf.word_wrap = False
                    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                    for j, text_line in enumerate(lines):
                        p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                        p.text = text_line
                        if it.get("url") and p.runs:
                            p.runs[0].hyperlink.address = it["url"]
                        p.font.name = FONT
                        p.font.size = Pt(it["size"])
                        p.font.bold = it["bold"]
                        p.font.color.rgb = rgb(it["color"])
                        p.space_before = p.space_after = Pt(0)
                        p.line_spacing = Pt(it["size"] * 1.2)
                        p.alignment = PP_ALIGN.RIGHT if it["align"] == "right" else PP_ALIGN.LEFT
            pdf.savefig(fig)
            fig.savefig(OUT / f"slide-{i + 1:02}.png", dpi=110)
            plt.close(fig)
    prs.save(OUT / "presentation.pptx")

    return layout_warnings
