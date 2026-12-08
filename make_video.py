#!/usr/bin/env python3
"""Create a captioned, narrated explainer video from the measured results."""

from __future__ import annotations

import json
import re
import subprocess
import textwrap
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
MEDIA.mkdir(exist_ok=True)
W, H = 1920, 1080
BG = "#0E1129"
CARD = "#191E42"
TEXT = "#F5F3FF"
MUTED = "#B9B7D0"
BLUE = "#8D96FF"
GREEN = "#8BE37F"
TEAL = "#83E1D2"
PINK = "#F29BC4"
YELLOW = "#F5C86B"
FONT_REG = "/System/Library/Fonts/SFNS.ttf"
FONT_BOLD = "/System/Library/Fonts/SFNS.ttf"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_REG, size)


def text(draw: ImageDraw.ImageDraw, xy, value: str, size: int, fill=TEXT, anchor="la", spacing=12):
    draw.multiline_text(xy, value, font=font(size), fill=fill, anchor=anchor, spacing=spacing)


def base_slide(section: str, page: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    # Subtle grid.
    for x in range(0, W, 96):
        draw.line((x, 0, x, H), fill="#151A38", width=1)
    for y in range(0, H, 96):
        draw.line((0, y, W, y), fill="#151A38", width=1)
    text(draw, (84, 50), "ADVENT OF TABPFN-4  ·  DAY 1", 24, BLUE)
    text(draw, (W - 84, 50), section.upper(), 22, MUTED, anchor="ra")
    text(draw, (84, H - 48), "UCI Covertype  ·  fixed 116,203-row test set", 20, MUTED)
    text(draw, (W - 84, H - 48), f"{page:02d}", 22, MUTED, anchor="ra")
    return image, draw


def card(draw, box, title, value, note, color):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=28, fill=CARD, outline="#2C3465", width=2)
    text(draw, (x0 + 34, y0 + 30), title, 26, MUTED)
    text(draw, (x0 + 34, y0 + 86), value, 72, color)
    text(draw, (x0 + 34, y1 - 76), note, 24, TEXT)


def slide_1():
    image, draw = base_slide("Question", 1)
    text(draw, (84, 220), "What do the extra rows\nactually buy?", 90, TEXT, spacing=10)
    text(draw, (90, 490), "TabPFN-4 scale study on UCI Covertype", 42, BLUE)
    text(
        draw,
        (90, 585),
        "581,012 rows  ·  54 features  ·  7 forest-cover classes\n"
        "One split, three training sizes, no tuning",
        31,
        MUTED,
        spacing=15,
    )
    draw.rounded_rectangle((90, 780, 720, 866), radius=20, fill=CARD, outline="#343C72", width=2)
    text(draw, (120, 801), "100k  →  250k  →  464,809 rows", 30, GREEN)
    return image


def slide_2():
    image, draw = base_slide("Protocol", 2)
    text(draw, (84, 170), "A fixed evaluation contract", 68)
    text(draw, (88, 260), "The test rows never change. Only the number of available training rows does.", 28, MUTED)
    card(draw, (88, 390, 600, 720), "HELD-OUT TEST", "116,203", "20% stratified holdout", TEAL)
    card(draw, (650, 390, 1162, 720), "TRAINING SIZES", "3", "100k · 250k · all", PINK)
    card(draw, (1212, 390, 1830, 720), "MODEL SETUP", "4", "estimators · no tuning", YELLOW)
    text(
        draw,
        (90, 800),
        "Same features, same seed, same test rows. TabPFN-3.5 reruns the exact same three splits.",
        27,
        TEXT,
    )
    return image


def slide_3():
    image, draw = base_slide("Result", 3)
    text(draw, (84, 165), "More rows improved every headline metric", 62)
    text(draw, (88, 250), "Accuracy on the fixed test set", 30, MUTED)
    card(draw, (88, 340, 650, 720), "100,000 ROWS", "96.33%", "balanced acc. 92.89%", BLUE)
    card(draw, (690, 340, 1252, 720), "250,000 ROWS", "97.62%", "balanced acc. 95.13%", TEAL)
    card(draw, (1292, 340, 1832, 720), "464,809 ROWS", "98.27%", "balanced acc. 96.47%", GREEN)
    text(draw, (90, 790), "+1.94 accuracy points from 21.5% to 100% of the training split", 34, TEXT)
    text(draw, (90, 855), "Macro F1: 93.29%  →  95.47%  →  96.70%", 30, MUTED)
    return image


def slide_4():
    image, draw = base_slide("Baseline", 4)
    text(draw, (84, 165), "A small accuracy edge —\nand a large speed edge", 64, spacing=8)
    card(draw, (88, 390, 760, 675), "FULL-DATA ACCURACY LEAD", "+0.11 pp", "vs TabPFN-3.5", PINK)
    card(draw, (800, 390, 1470, 675), "END-TO-END TIME", "6.6×", "53.5 s vs 353.4 s", YELLOW)
    card(draw, (1510, 390, 1832, 675), "TOKENS", "2×", "702k vs 351k", TEAL)
    text(
        draw,
        (90, 750),
        "At 100k rows the accuracy gap was +0.13 pp; the latency gap was already 3.1×.",
        30,
        TEXT,
    )
    text(
        draw,
        (90, 815),
        "Full data: balanced accuracy 96.47% vs 96.75%; macro F1 96.70% vs 96.67%.",
        23,
        MUTED,
    )
    return image


def slide_5():
    image, draw = base_slide("Cost", 5)
    text(draw, (84, 165), "The price of the last 46%", 68)
    text(draw, (88, 250), "Measured end-to-end time and TabPFN token usage", 29, MUTED)
    card(draw, (88, 360, 750, 700), "TIME: 100k → FULL", "22 s → 53 s", "2.4× end-to-end", YELLOW)
    card(draw, (800, 360, 1460, 700), "TOKENS: 100k → FULL", "111k → 702k", "6.3× usage", PINK)
    card(draw, (1510, 360, 1832, 700), "ROWS", "4.65×", "more training rows", BLUE)
    text(
        draw,
        (90, 770),
        "250k → full bought +0.65 accuracy points for 214,809 extra rows.",
        32,
        TEXT,
    )
    text(
        draw,
        (90, 835),
        "Accuracy gains shrink; data and inference costs keep growing.",
        28,
        MUTED,
    )
    return image


def slide_6():
    image, draw = base_slide("Takeaway", 6)
    text(draw, (84, 175), "When is the whole table worth it?", 64)
    text(
        draw,
        (90, 290),
        "Use more rows when errors are expensive and the curve is still climbing.\n"
        "Stop early when a 96–97% baseline is enough for the decision.",
        34,
        TEXT,
        spacing=14,
    )
    draw.rounded_rectangle((90, 520, 1830, 790), radius=28, fill=CARD, outline="#343C72", width=2)
    text(draw, (126, 555), "The full context was worth +1.94 points over 100k.", 38, GREEN)
    text(draw, (126, 625), "It also cost 2.4× the wall-clock time and 6.3× the tokens.", 30, MUTED)
    text(draw, (126, 705), "All code, splits, raw runs and measurements are in the repo.", 26, BLUE)
    text(draw, (90, 880), "One dataset, one split. Treat the curve as a measured case study, not a universal law.", 23, MUTED)
    return image


def main():
    slides = [slide_1(), slide_2(), slide_3(), slide_4(), slide_5(), slide_6()]
    for index, slide in enumerate(slides, 1):
        slide.save(MEDIA / f"slide_{index}.png")

    narrations = [
        "TabPFN-4 can fit ten million rows in one context. But how much do more rows actually buy on a real table? I tested this on UCI Covertype: five hundred eighty-one thousand rows, fifty-four features, and seven forest cover classes.",
        "I held out one hundred sixteen thousand rows once. Then I trained on one hundred thousand, two hundred fifty thousand, and all four hundred sixty-four thousand rows. Every run used the same features, the same test rows, four estimators, and no tuning. A TabPFN-3.5 baseline repeated the exact same splits.",
        "Accuracy rose from ninety-six point three three percent, to ninety-seven point six two, to ninety-eight point two seven. Balanced accuracy rose from ninety-two point eight nine to ninety-six point four seven. Macro F one rose from ninety-three point two nine to ninety-six point seven. All three headline metrics improved.",
        "To separate model quality from serving efficiency, I also ran TabPFN-3.5. At full data, TabPFN-4 was zero point one one points more accurate, and slightly higher on macro F one. Its balanced accuracy was slightly lower: ninety-six point four seven versus ninety-six point seven five. The large advantage was speed: fifty-three seconds instead of three hundred fifty-three. At one hundred thousand rows, the latency gap was already three point one times.",
        "The cost is visible. Going from one hundred thousand to full data raised measured usage from one hundred eleven thousand to seven hundred two thousand tokens. End-to-end time rose from twenty-two to fifty-three seconds. The last two hundred fifteen thousand rows bought zero point six five accuracy points, at about one point seven times the time.",
        "That is a good trade when an error is expensive and the curve is still climbing. It is a poor trade when a ninety-six or ninety-seven percent baseline is already enough for the decision. The repository contains every run, the exact split, raw measurements, and one command to reproduce the result.",
    ]
    (MEDIA / "narration.json").write_text(json.dumps(narrations, indent=2) + "\n")
    print("wrote", len(slides), "slides")


if __name__ == "__main__":
    main()
