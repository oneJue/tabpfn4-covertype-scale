"""Frame-accurate drawing for the Day 1 short film. Coordinates are on a 1280 × 720 artboard."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from make_video import RESULTS, cover_series, load_story

W, H, SCALE = 1280, 720, 1.5
SIZE = (1920, 1080)
INK, PAPER, YELLOW = "#202322", "#fff1d8", "#ffbf28"
RED, BLUE, PEACH = "#ae3528", "#202e71", "#ffc2a9"
MINT, FOREST = "#b7e6c2", "#143f35"
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
FACES = {
    "roman": "STIXGeneral.ttf",
    "italic": "STIXGeneralItalic.ttf",
    "sans": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "mono": "DejaVuSansMono.ttf",
}


def clamp(x):
    return max(0.0, min(1.0, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def mix(a, b, t):
    return a + (b - a) * t


def rgb(h):
    return tuple(bytes.fromhex(h.lstrip("#")))


def tint(a, b, t):
    return tuple(round(mix(x, y, t)) for x, y in zip(rgb(a), rgb(b)))


def points(ps):
    return [(round(SCALE * x), round(SCALE * y)) for x, y in ps]


@lru_cache(maxsize=160)
def font(face, size):
    return ImageFont.truetype(str(FONTS / FACES[face]), round(size * SCALE))


@lru_cache(maxsize=8)
def stock(top, bottom):
    """Fixed ink/paper texture. Holding the grain still keeps small type legible."""
    ww, hh = SIZE
    y, x = np.ogrid[0:hh, 0:ww]
    t = np.clip(0.73 * y / hh + 0.17 * x / ww + 0.08, 0, 1)
    noise = np.random.default_rng(7).normal(0, 1.45, (hh, ww)).astype("float32")
    arr = np.stack(
        [(1 - t) * a + t * b + noise for a, b in zip(rgb(top), rgb(bottom))], axis=-1
    )
    return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))


class Page:
    def __init__(self, top, bottom=None):
        self.im = stock(top, bottom or top).copy()
        self.d = ImageDraw.Draw(self.im)

    def poly(self, pts, fill):
        self.d.polygon(points(pts), fill=fill)

    def line(self, pts, fill, w=1):
        self.d.line(
            points(pts), fill=fill, width=max(1, round(w * SCALE)), joint="curve"
        )

    def box(self, x, y, x2, y2, fill):
        if x2 >= x and y2 >= y:
            self.d.rectangle(points([(x, y), (x2, y2)]), fill=fill)

    def oval(self, x, y, rx, ry, fill, outline=None, w=1):
        self.d.ellipse(
            points([(x - rx, y - ry), (x + rx, y + ry)]),
            fill=fill,
            outline=outline,
            width=max(1, round(w * SCALE)),
        )

    def text(self, x, y, s, size, face="sans", color=INK, align="l"):
        self.d.text(
            points([(x, y)])[0],
            str(s),
            font=font(face, size),
            fill=color,
            anchor=align + "t",
            stroke_width=0,
        )

    def tab(self, chapter, label, color=INK):
        self.line([(48, 52), (83, 52)], color, 2)
        self.text(95, 45, label, 13, "mono", color)
        self.text(1232, 45, f"{chapter:02d} / 07", 13, "mono", color, "r")


@dataclass
class Film:
    v: dict
    script: list[list[str]]


def load_film():
    story = load_story()
    taxi = {p.run_id: p for p in story.taxi}
    small, mid, full = story.series("v4")
    old = taxi["v35_1m"]
    if (mid.train_hash, mid.test_hash) != (old.train_hash, old.test_hash):
        raise ValueError("Matched taxi pair has different row identities")
    a, _, b = cover_series(story, "v4")
    with (RESULTS / "taxi/slices_pairs.csv").open() as f:
        pairs = {
            (r["slice"], r["label"]): r
            for r in csv.DictReader(f)
            if (r["candidate"], r["reference"]) == ("v4_full", "v4_100k")
        }
    common = pairs["route_count", "100+"]
    rare = pairs["route_count", "1–9"]
    both = pairs["overall", "all"]
    win, loss = int(both["entered_within_5m"]), int(both["left_within_5m"])
    v = dict(
        small=small,
        mid=mid,
        full=full,
        old=old,
        test=story.test_rows,
        first=a,
        last=b,
        win=win,
        loss=loss,
        net=win - loss,
        delta=(small.mae - full.mae) * 60,
        rare=float(rare["mae_gain_min"]),
        rare_n=int(rare["n_paired"]),
        common=float(common["mae_gain_min"]) * 60,
        common_n=int(common["n_paired"]),
        speed=old.seconds / mid.seconds,
        cost=mid.tokens / old.tokens,
        errors1=round(a.test_rows * (1 - a.accuracy)),
        errors2=round(b.test_rows * (1 - b.accuracy)),
    )
    v["net_forest"] = v["errors1"] - v["errors2"]
    templates = json.loads((Path(__file__).parent / "media/narration.json").read_text())
    return Film(v, [[line.format(**v) for line in scene] for scene in templates])


def wheel(g, x, y, r, t):
    g.oval(x, y, r, r, INK)
    g.oval(x, y, r * 0.67, r * 0.67, "#a4afaf")
    g.oval(x, y, r * 0.49, r * 0.49, "#384451")
    for i in range(5):
        angle = i * math.tau / 5 + t * 1.7
        g.line(
            [(x, y), (x + r * 0.51 * math.cos(angle), y + r * 0.51 * math.sin(angle))],
            "#e7d5ab",
            1.6,
        )
    g.oval(x, y, r * 0.16, r * 0.16, YELLOW)


def cab(g, x, y, s, t):
    """A three-quarter screen-printed cab, anchored between the two axles."""
    p = lambda pts, c: g.poly([(x + a * s, y + b * s) for a, b in pts], c)
    l = lambda pts, c, w: g.line([(x + a * s, y + b * s) for a, b in pts], c, w * s)
    g.oval(x + 10 * s, y + 6 * s, 112 * s, 11 * s, "#2a3842")
    p(
        [
            (-108, -32),
            (-101, -51),
            (-62, -62),
            (-41, -87),
            (26, -91),
            (57, -68),
            (92, -57),
            (110, -39),
            (108, -19),
            (87, -11),
            (-93, -11),
        ],
        "#2b3034",
    )
    p(
        [
            (-102, -46),
            (-54, -56),
            (-34, -81),
            (24, -84),
            (54, -62),
            (91, -54),
            (108, -40),
            (90, -32),
            (-104, -32),
        ],
        "#ffd557",
    )
    p([(-104, -33), (89, -33), (89, -12), (-100, -13), (-107, -21)], "#edaa22")
    p([(89, -33), (108, -40), (107, -21), (89, -12)], "#cf7c1a")
    p([(-54, -55), (-35, -78), (-9, -79), (-12, -55)], "#365166")
    p([(-6, -55), (-3, -79), (17, -78), (38, -57)], "#253947")
    p([(25, -81), (37, -79), (55, -63), (43, -59)], "#91b0b1")
    l([(-106, -30), (88, -30), (108, -38)], "#252833", 1.6)
    l([(-10, -50), (-12, -15)], "#ab7919", 1)
    l([(43, -51), (48, -17)], "#ab7919", 1)
    for k in range(12):
        for j in range(2):
            if (k + j) % 2 == 0:
                p(
                    [
                        (-88 + 5 * k, -42 + 4 * j),
                        (-83 + 5 * k, -42 + 4 * j),
                        (-83 + 5 * k, -38 + 4 * j),
                        (-88 + 5 * k, -38 + 4 * j),
                    ],
                    INK,
                )
    p([(-20, -88), (-17, -96), (8, -97), (12, -89)], "#ffe9a1")
    l([(-9, -50), (1, -50)], INK, 2)
    p([(89, -39), (102, -42), (101, -37), (90, -34)], "#fff2b3")
    p([(-106, -34), (-99, -34), (-99, -28), (-106, -28)], "#ae3f2c")
    for dx in [-64, 63]:
        wheel(g, x + dx * s, y - 10 * s, 17 * s, t)


@lru_cache(maxsize=1)
def buildings():
    rng = np.random.default_rng(19)
    data = []
    for layer in range(2):
        x = -180
        row = []
        while x < 1520:
            w = int(rng.integers(30, 78))
            height = int(rng.integers(32, 148 if layer == 0 else 110))
            row.append((x, w, height))
            x += w + int(rng.integers(2, 8))
        data.append(row)
    return data


def city(g, t, final=False):
    horizon = 438
    sun = "#ffd791" if not final else "#ffd2a2"
    g.oval(1010, 225, 120, 120, sun)
    for layer, row in enumerate(buildings()):
        base = horizon + layer * 22
        speed = 2 + layer * 3
        for i, (x, w, h) in enumerate(row):
            x = x - (t * speed % 85)
            y = base - h
            shade = ["#d39c82", "#986f69"][layer]
            if (i + layer) % 4 == 0:
                g.box(x + w * 0.23, y - 13, x + w * 0.7, y, shade)
            g.box(x, y, x + w, base, shade)
            g.poly(
                [(x + w, y), (x + w + 9, y - 3), (x + w + 9, base), (x + w, base)],
                ["#b1847c", "#785e60"][layer],
            )
            if layer and i % 3 == 0:
                for k in range(2, int(w) - 3, 10):
                    g.line([(x + k, y + 10), (x + k, base - 7)], "#ad8780", 1)
    g.poly([(0, 452), (1280, 446), (1280, 720), (0, 720)], "#394856")
    for k in range(-3, 11):
        x = k * 195 - (t * 44) % 195
        g.poly([(x, 588), (x + 79, 588), (x + 109, 593), (x + 24, 593)], "#d4be97")
    g.line([(0, 475), (1280, 463)], "#e3bd93", 3)
    g.poly([(0, 638), (1280, 622), (1280, 720), (0, 720)], "#e7be91")
    g.line([(0, 643), (1280, 627)], "#725d59", 3)


def beat(starts, i, t, d=0.9):
    return ease((t - starts[i]) / d)


def opening(f, t, st, dur):
    g = Page("#fcdfaa", "#df9980")
    city(g, t)
    v = f.v
    g.tab(1, "NEW YORK CITY    /    JANUARY 2024")
    g.text(65, 98, "How long", 105, "roman")
    g.text(64, 196, "to get there?", 111, "italic")
    g.text(70, 330, "A FIELD STUDY IN TAXI ARRIVAL TIMES", 16, "mono")
    x = mix(170, 835, ease(t / 3.4)) + 35 * math.sin(min(1, t / dur) * math.pi / 2)
    cab(g, x, 570, 1.70 + 0.12 * ease(t / 5), t)
    if t > st[1]:
        g.text(66, 663, "At pickup   /   Destination zone known", 21, "sans")
        g.text(1216, 665, "ADVENT OF TABPFN-4", 15, "mono", INK, "r")
    return g.im


def paper_stack(g, x, base, w, height, tone, depth=32):
    dy = depth * 0.56
    top = base - height
    g.poly([(x, top), (x + w, top), (x + w, base), (x, base)], tone)
    g.poly(
        [
            (x + w, top),
            (x + w + depth, top - dy),
            (x + w + depth, base - dy),
            (x + w, base),
        ],
        "#9f725e",
    )
    g.poly(
        [(x, top), (x + depth, top - dy), (x + w + depth, top - dy), (x + w, top)],
        "#fff1d2",
    )
    for yy in np.arange(base - 5, top, -7):
        g.line([(x, yy), (x + w, yy), (x + w + depth, yy - dy)], "#bf9b80", 0.7)
    g.line([(x + 4, top + 1), (x + w, top + 1)], INK, 1)


def history(f, t, st, dur):
    v = f.v
    g = Page("#87acbc", "#fcddba")
    g.tab(2, "TRIP HISTORY    /    TABPFN-4")
    g.text(63, 95, "A city of receipts.", 82, "roman")
    g.text(68, 192, f"{v['test']:,} held-out trips   ·   January 25–31", 22)
    # Paper piles illustrate history size. Error is printed as a number above each stack.
    floor = 594
    xs = [435, 726, 1030]
    ws = 126
    base = 575
    g.poly([(0, 545), (1280, 442), (1280, 720), (0, 720)], "#e6c39e")
    for i in range(-4, 14):
        g.line([(510 + i * 86, 490), (i * 220, 720)], "#c8aa90", 1)
    anchors = [st[0] + 0.4, st[1] + 0.17, st[1] + 1.05]
    runs = [v["small"], v["mid"], v["full"]]
    for i, (x, r, at) in enumerate(zip(xs, runs, anchors)):
        a = ease((t - at) / 1.05)
        h = (40 + 147 * math.log10(r.train_rows / 1e5 + 1)) * a
        g.poly(
            [
                (x, base),
                (x + ws + 78, base - 26),
                (x + ws + 108, base - 17),
                (x + 18, base + 7),
            ],
            "#baa58e",
        )
        paper_stack(g, x, base, ws, max(2, h), "#f8dfba")
        g.text(x + 73, floor + 6, ["100k", "1M", "2.21M"][i], 28, "bold", INK, "m")
        if a > 0.85:
            g.text(x + ws * 0.5, base - h - 54, f"{r.rmse:.3f}", 32, "bold", INK, "m")
    g.text(68, 300, "Forecast error", 32, "italic")
    g.text(69, 345, "RMSE, minutes", 18, "mono")
    # Error curve has its own scale, separately from the piles of training receipts.
    grid = [(105 + 100 * i, 522 - (r.rmse - 5.1) * 440) for i, r in enumerate(runs)]
    for val in [5.1, 5.4]:
        yy = 522 - (val - 5.1) * 440
        g.line([(105, yy), (311, yy)], "#9a998e", 1)
        g.text(96, yy - 7, f"{val:.1f}", 13, "mono", INK, "r")
    for j, (xx, yy) in enumerate(grid):
        progress = ease((t - anchors[j]) / 0.95)
        if progress > 0:
            if j:
                lx, ly = grid[j - 1]
                g.line(
                    [(lx, ly), (mix(lx, xx, progress), mix(ly, yy, progress))], BLUE, 3
                )
            if progress > 0.86:
                g.oval(xx, yy, 5, 5, BLUE)
    g.text(70, 558, "Lower is better", 18, "sans")
    g.text(68, 660, "Training trips supplied to the hosted model", 18, "sans")
    return g.im


def receipt(g, x, y, w, h):
    g.poly(
        [
            (x + 10, y + 10),
            (x + w + 18, y + 15),
            (x + w + 10, y + h + 13),
            (x + 7, y + h + 6),
        ],
        "#bc8a73",
    )
    edge = [(x + w - j * w / 34, y + h + (5 if j % 2 else 0)) for j in range(35)]
    g.poly([(x, y), (x + w, y)] + edge, PAPER)
    for idx in range(20):
        bx = x + 20 + idx * (w - 38) / 20
        g.line([(bx, y + 58), (bx + 10, y + 58)], "#af9b85", 1.3)


def crossings(f, t, st, dur):
    v = f.v
    g = Page("#ffb69b", "#ea947d")
    g.tab(3, "PASSENGER RECEIPT    /    FIVE-MINUTE MARGIN")
    g.text(57, 99, "Who crossed", 80, "roman")
    g.text(59, 182, "the line?", 88, "italic")
    g.text(65, 315, "100k trips → full history", 24)
    g.line([(65, 368), (530, 368)], INK, 1)
    for j, (n, l, c) in enumerate(
        [(v["win"], "moved inside", BLUE), (v["loss"], "moved outside", RED)]
    ):
        at = st[j + 1]
        a = ease((t - at) / 0.8)
        if a > 0:
            g.text(65 + 12 * (1 - a), 399 + j * 85, f"{n:,}", 48, "bold", c)
            g.text(205, 417 + j * 85, l, 24, "sans", INK)
    y = 88 + 62 * (1 - ease(t / 1.2)) + 2 * math.sin(t * 0.6)
    x = 655
    receipt(g, x, y, 526, 520)
    g.text(x + 27, y + 23, "NYC YELLOW CAB", 17, "mono")
    g.text(x + 496, y + 23, "TRIP COPY", 16, "mono", INK, "r")
    g.text(x + 34, y + 95, "Net change", 27, "italic")
    pos = beat(st, 3, t, 0.65)
    amount = f"{v['net']:,}" if pos > 0 else "—"
    g.text(x + 30, y + 157 + 12 * (1 - pos), amount, 129, "bold", BLUE)
    g.text(x + 35, y + 312, "fewer misses", 37, "roman")
    g.text(x + 38, y + 365, "outside ±5 minutes", 20, "sans")
    g.line([(x + 35, y + 421), (x + 486, y + 421)], INK, 1)
    for k in range(80):
        xx = x + 37 + k * 2.2
        g.box(xx, y + 447, xx + (2 if k % 3 == 0 else 1), y + 478, INK)
    g.text(x + 485, y + 457, f"N = {v['test']:,}", 17, "mono", INK, "r")
    return g.im


def ink_route(g, x, y, w, h, t, seed, dense):
    rng = np.random.default_rng(seed)
    for k in range(30 if dense else 8):
        xx = x + rng.uniform(0, w * 0.85)
        yy = y + rng.uniform(0, h * 0.75)
        dx = rng.uniform(12, 48)
        dy = rng.uniform(7, 15)
        col = "#71938f"
        g.line(
            [
                (xx, yy),
                (xx + dx * 0.45, yy - dy),
                (xx + dx, yy),
                (xx + dx * 1.5, yy - 2 * dy),
            ],
            col,
            1,
        )
    pts = [
        (x + 10, y + h * 0.84),
        (x + w * 0.23, y + h * 0.56),
        (x + w * 0.36, y + h * 0.69),
        (x + w * 0.54, y + h * 0.43),
        (x + w * 0.63, y + h * 0.5),
        (x + w * 0.93, y + h * 0.12),
    ]
    for a, b in zip(pts, pts[1:]):
        g.line([a, b], MINT, 2)
    phase = clamp(t) * 5
    k = min(4, int(phase))
    a, b = pts[k : k + 2]
    u = min(1, phase - k)
    cx, cy = mix(a[0], b[0], u), mix(a[1], b[1], u)
    g.oval(cx, cy, 6, 6, YELLOW)
    g.oval(*pts[0], 4, 4, PAPER)
    g.oval(*pts[-1], 4, 4, PAPER)


def routes(f, t, st, dur):
    v = f.v
    g = Page("#122f37", "#234b48")
    g.tab(4, "ROUTE FREQUENCY    /    MEAN ABSOLUTE ERROR", PAPER)
    g.text(63, 94, "Where history helps.", 77, "roman", PAPER)
    g.text(68, 189, "Reduction in average error per ride", 22, "sans", MINT)
    g.line([(638, 255), (638, 613)], "#678985", 1)
    for i, (xx, tag, val, unit, n, act) in enumerate(
        [
            (69, "FREQUENT ROUTES", v["common"], "seconds", v["common_n"], 0),
            (690, "RARE ROUTES", v["rare"], "minutes", v["rare_n"], 1),
        ]
    ):
        k = ease((t - st[act]) / 0.9)
        label = "100+ trips in history" if i == 0 else "1–9 trips in history"
        g.text(xx, 264, tag, 16, "mono", YELLOW if i else MINT)
        ink_route(g, xx + 258, 284, 230, 113, t / dur, 23 + i, not i)
        g.text(
            xx,
            331,
            format(val, ".2f" if i else ".1f") if k > 0.15 else "—",
            83,
            "bold",
            PAPER,
        )
        g.text(xx + 3, 439, unit + " saved", 31, "italic", MINT if i == 0 else YELLOW)
        g.text(xx, 527, label, 21, "sans", PAPER)
        g.text(xx, 566, f"{n:,} test rides", 17, "mono", "#b3cebd")
    g.text(
        69,
        657,
        "Full training history compared with a random sample of 100,000 trips.",
        17,
        "sans",
        "#c3dbd2",
    )
    return g.im


def meter(g, x, y, w, h):
    g.poly(
        [
            (x + 10, y + 10),
            (x + w + 10, y + 4),
            (x + w + 20, y + h + 13),
            (x + 15, y + h + 19),
        ],
        "#a97230",
    )
    g.d.rounded_rectangle(
        points([(x, y), (x + w, y + h)]),
        radius=round(19 * SCALE),
        fill="#283333",
        outline="#423b2b",
        width=4,
    )
    g.d.rounded_rectangle(
        points([(x + 16, y + 16), (x + w - 16, y + h - 16)]),
        radius=round(12 * SCALE),
        fill="#162326",
        outline="#59615a",
        width=2,
    )
    for a, b in [
        (x + 9, y + 11),
        (x + w - 9, y + 11),
        (x + 9, y + h - 12),
        (x + w - 9, y + h - 12),
    ]:
        g.oval(a, b, 2, 2, "#ac9e7d")


def meter_scene(f, t, st, dur):
    v = f.v
    g = Page("#ffd465", "#e9a039")
    g.tab(5, "ON THE METER    /    ONE MILLION TRAINING TRIPS")
    g.text(61, 93, "Same rides. Two clocks.", 74, "roman")
    g.text(66, 190, "Fit + prediction for the entire test batch", 22)
    meter(g, 59, 263, 1160, 287)
    left, right = 125, 1155
    for i, (r, name, hue) in enumerate(
        [(v["mid"], "TabPFN-4", YELLOW), (v["old"], "TabPFN-3.5", "#ace1cb")]
    ):
        y = 315 + 120 * i
        at = st[0] if i == 0 else st[1]
        pr = ease((t - at) / 1.35)
        g.text(left, y, name, 25, "bold", PAPER)
        g.text(
            left + 275,
            y - 5,
            f"{r.seconds:.1f} s" if pr > 0.18 else "—",
            39,
            "mono",
            hue,
        )
        g.line([(left, y + 67), (right, y + 67)], "#455653", 4)
        endpoint = left + (right - left) * (r.seconds / v["old"].seconds) * pr
        g.line([(left, y + 67), (endpoint, y + 67)], hue, 6)
        g.oval(endpoint, y + 67, 6, 6, hue)
        if pr > 0.95:
            g.text(right, y + 2, f"{r.rmse:.2f} min RMSE", 22, "mono", PAPER, "r")
    if t > st[2]:
        a = beat(st, 2, t, 0.65)
        g.text(70, 604 + 11 * (1 - a), f"{v['speed']:.1f}× faster", 45, "italic")
        g.text(1207, 620, f"{v['cost']:.0f}× the measured tokens", 23, "sans", INK, "r")
    return g.im


@lru_cache(maxsize=1)
def tree_sites():
    rng = np.random.default_rng(48)
    trees = []
    for i in range(105):
        x = rng.uniform(500, 1450)
        y = rng.uniform(260, 740)
        r = 8 + (y - 260) / 27 + rng.uniform(0, 12)
        trees.append((x, y, r, i))
    return sorted(trees, key=lambda item: item[1])


def tree(g, x, y, r, i):
    # Each canopy has a lit and a shaded side.
    light = ["#568367", "#356856", "#6c8e65", "#42775c"][i % 4]
    dark = ["#2b584a", "#244b44", "#436b53", "#315c4f"][i % 4]
    g.poly(
        [
            (x - 1, y),
            (x + r * 1.25, y - r * 0.33),
            (x + r * 0.93, y - r * 0.44),
            (x - 4, y - 5),
        ],
        "#8f9c79",
    )
    g.poly(
        [(x - 1, y), (x - 1, y - r * 0.63), (x + 2, y - r * 0.63), (x + 2, y)],
        "#644f39",
    )
    for j in range(3):
        y0 = y - r * 0.20 - r * j * 0.32
        rad = r * (0.47 - 0.085 * j)
        top = y0 - r * (0.79 - 0.12 * j)
        g.poly([(x - rad, y0 - r * 0.07), (x, top), (x + 0.5, y0)], light)
        g.poly([(x, top), (x + rad, y0 - r * 0.1), (x, y0)], dark)


def forest(f, t, st, dur):
    v = f.v
    g = Page("#e7e0be", "#c2cdb0")
    g.tab(6, "SECOND DATASET    /    UCI COVERTYPE", FOREST)
    drift = 18 * ease(t / dur)
    g.poly(
        [(535, 720), (660, 442), (830, 313), (1060, 243), (1280, 185), (1280, 720)],
        "#a4b594",
    )
    for i in range(13):
        path = []
        for xx in range(460, 1301, 8):
            yy = (
                643
                + i * 13
                - 0.40 * (xx - 470)
                + 26 * math.sin((xx + i * 19 + drift) / 106)
                + 10 * math.sin((xx + i * 8) / 62)
            )
            path.append((xx, yy))
        g.line(path, "#91a58a", 1)
    for x, y, r, i in tree_sites():
        if x > 730 + 0.44 * (500 - y):
            tree(g, x - drift * (0.3 + max(0, y - 260) / 400), y, r, i)
    g.text(63, 100, "From taxis", 82, "roman", FOREST)
    g.text(64, 185, "to trees.", 87, "italic", FOREST)
    g.text(68, 321, "Forest cover type  /  7 classes", 21, "sans", FOREST)
    a, b = v["first"], v["last"]
    g.text(66, 403, f"{100 * a.accuracy:.2f}%", 56, "bold", FOREST)
    g.text(68, 479, "100k training rows", 18, "mono", FOREST)
    if t > st[1]:
        p = beat(st, 1, t)
        g.text(345, 419, "→", 42, "sans", FOREST)
        g.text(415, 403 + 12 * (1 - p), f"{100 * b.accuracy:.2f}%", 56, "bold", FOREST)
        g.text(419, 479, "Full history", 18, "mono", FOREST)
    if t > st[2]:
        g.line([(67, 555), (580, 555)], FOREST, 1)
        g.text(
            68,
            587,
            f"{v['errors1'] - v['errors2']:,} fewer errors",
            39,
            "italic",
            FOREST,
        )
        g.text(69, 645, f"{b.test_rows:,} held-out examples", 16, "mono", FOREST)
    return g.im


def end_scene(f, t, st, dur):
    g = Page("#d4b2aa", "#efb67e")
    city(g, t, True)
    g.tab(7, "FIELD NOTES    /    JANUARY 2024")
    g.text(64, 98, "How much history?", 86, "roman")
    g.text(68, 212, "Look at the route.", 66, "italic", BLUE)
    g.text(69, 326, "NYC Yellow Taxi    ×    UCI Covertype", 20, "sans")
    progress = ease(t / dur)
    cab(
        g,
        mix(225, 1340, progress),
        mix(580, 509, progress),
        mix(1.46, 0.64, progress),
        t,
    )
    g.text(67, 663, "Data, code and measured costs in the repository.", 19, "sans")
    g.text(1210, 664, "DAY 01  /  END", 15, "mono", INK, "r")
    return g.im


SCENES = (opening, history, crossings, routes, meter_scene, forest, end_scene)


def draw_scene(f, i, t, st, dur):
    image = SCENES[i](f, t, st, dur)
    # On quieter holds a restrained dolly keeps the print layers moving together.
    if i in (1, 2, 3, 4, 5):
        z = 0.011 * ease(t / dur)
        w, h = image.size
        dx, dy = w * z * 0.54, h * z * 0.48
        image = image.resize(
            SIZE,
            Image.Resampling.BILINEAR,
            box=(dx, dy, w - (w * z - dx), h - (h * z - dy)),
        )
    return image


@lru_cache(maxsize=1)
def edge_noise():
    rng = np.random.default_rng(44)
    return rng.uniform(-1, 1, 50)


def render_frame(film, chapter_index, local_seconds, sentence_starts, chapter_seconds):
    """Object-motivated cuts: cab window iris, printed edge, route line and page flaps."""
    i = chapter_index
    t = local_seconds
    dur = chapter_seconds
    image = draw_scene(film, i, t, sentence_starts, dur)
    if i == len(SCENES) - 1:
        return image
    transition = 0.74
    if t <= dur - transition:
        return image
    p = ease((t - dur + transition) / transition)
    # Use the literal incoming frame. The cut at the chapter boundary is continuous.
    next_frame = draw_scene(
        film, i + 1, 0, [0.25 + 5 * j for j in range(len(film.script[i + 1]))], 15
    )
    w, h = image.size
    mask = Image.new("L", SIZE)
    d = ImageDraw.Draw(mask)
    if i in (0, 4):
        x, y, r = (
            (0.67 * w, 0.64 * h, 1.1 * w) if i == 0 else (0.51 * w, 0.51 * h, 1.12 * w)
        )
        # Widening ellipse echoes the side window and the face of the clock.
        rx, ry = max(1, r * p), max(1, r * p * 0.8)
        d.ellipse((x - rx, y - ry, x + rx, y + ry), fill=255)
    elif i == 1:
        y = mix(h + 50, -55, p)
        edge = [
            (j * w / 48, y + 17 * math.sin(j * 1.6) + 9 * edge_noise()[j])
            for j in range(49)
        ]
        d.polygon(edge + [(w, h), (0, h)], fill=255)
    elif i in (2, 5):
        x = mix(-0.28 * w, 1.04 * w, p)
        d.polygon([(0, 0), (x, 0), (x + 0.24 * w, h), (0, h)], fill=255)
    else:
        for j in range(8):
            a = ease((p - j * 0.036) / 0.74)
            x0 = j * w / 8
            d.rectangle((x0, 0, x0 + w / 8, max(0, h * a)), fill=255)
    return Image.composite(next_frame, image, mask)
