"""Render the three COMS 4705 figures from the regenerated communication tables."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as F
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--tables",
    type=Path,
    default=ROOT / "communication/build",
    help="Directory written by communication/reproduce.py",
)
parser.add_argument("--output", type=Path, default=ROOT / "build/figures")
args = parser.parse_args()
D = args.tables
OUT = args.output
OUT.mkdir(exist_ok=True, parents=True)
if not (D / "table3_workflow.csv").is_file():
    parser.error(
        "First run python3 communication/reproduce.py from the repository root."
    )
for a, b in [("r", ""), ("b", "-Bold")]:
    F.registerFont(
        TTFont(a, mpl.get_data_path() + "/fonts/ttf/DejaVuSans" + b + ".ttf")
    )
ink = "#172B43"
muted = "#41556C"
white = "#FFFFFF"
red = "#A33221"
peach = "#FFF0E6"
teal = "#066458"
mint = "#E2F6EF"
blue = "#D8E9FF"
yellow = "#FFCA5C"
grey = "#EEF3F9"
dark = "#164878"


def start(name, w, h):
    global c, H
    H = h
    c = Canvas(str(OUT / (name + ".pdf")), pagesize=(w, h), invariant=1)
    c.setTitle("CommShift")
    c.setLineCap(1)
    c.setLineJoin(1)


def color(f, s=None, t=1):
    c.setFillColor(HexColor(f))
    if s:
        c.setStrokeColor(HexColor(s))
        c.setLineWidth(t)


def box(x, y, w, h, f, r=0, s=None, t=1):
    color(f, s, t)
    c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=bool(s))


def txt(x, y, a, size=18, b=False, col=ink, mid=False):
    color(col)
    c.setFont("b" if b else "r", size)
    (c.drawCentredString if mid else c.drawString)(x, H - y, a)


def line(x, y, x1, y1, col=ink, t=2):
    color(col, col, t)
    c.line(x, H - y, x1, H - y1)


def circle(x, y, r, f, s=None, t=2):
    color(f, s, t)
    c.circle(x, H - y, r, fill=1, stroke=bool(s))


def poly(points, f, s=None, t=2):
    color(f, s, t)
    p = c.beginPath()
    p.moveTo(points[0][0], H - points[0][1])
    for x, y in points[1:]:
        p.lineTo(x, H - y)
    p.close()
    c.drawPath(p, stroke=bool(s), fill=1)


def arrow(x, y, x1, col=muted):
    line(x, y, x1 - 9, y, col, 2.7)
    poly([(x1 - 10, y - 6), (x1, y), (x1 - 10, y + 6)], col)


def bot(x, y, f=blue, edit=False):
    line(x, y - 24, x, y - 33, ink, 3)
    circle(x, y - 34, 4, yellow, ink)
    box(x - 32, y - 8, 64, 17, ink, 5)
    box(x - 27, y - 23, 54, 46, f, 13, ink, 2.8)
    box(x - 20, y - 13, 40, 23, ink, 9)
    for a in [-9, 9]:
        box(x + a - 2, y - 7, 4, 10, white, 2)
    line(x - 5, y + 15, x + 5, y + 15, ink, 2)
    if edit:
        poly(
            [
                (x + 13, y + 22),
                (x + 19, y + 9),
                (x + 35, y - 7),
                (x + 42, y),
                (x + 26, y + 16),
            ],
            yellow,
            ink,
        )
        line(x + 19, y + 9, x + 26, y + 16, ink)


def person(x, y):
    box(x - 28, y + 9, 56, 26, yellow, 11, ink, 2.4)
    circle(x, y - 7, 25, "#F7C69C", ink, 2.4)
    circle(x - 19, y - 25, 12, ink)
    circle(x - 6, y - 30, 13, ink)
    circle(x + 8, y - 30, 10, ink)
    circle(x + 20, y - 25, 8, ink)
    circle(x - 7, y - 7, 2.4, ink)
    circle(x + 12, y - 7, 2.4, ink)
    line(x, y + 3, x + 7, y + 2, ink, 2)
    box(x + 17, y + 2, 23, 38, white, 5, ink, 2.5)
    box(x + 21, y + 7, 15, 24, blue, 2)
    circle(x + 29, y + 35, 1.7, ink)
    for i in range(3):
        line(x + 41 + i * 6, y - 7, x + 41 + i * 6, y - 10 - i * 5, teal, 3.4)


def records(f):
    with (D / f).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def pick(f, **q):
    rs = [r for r in records(f) if all(r[k] == v for k, v in q.items())]
    assert len(rs) == 1, (f, q, len(rs))
    return rs[0]


def right(x, y, a, size=18, b=False, col=ink):
    color(col)
    c.setFont("b" if b else "r", size)
    c.drawRightString(x, H - y, a)


def botmini(x, y, f=blue, edit=False, s=0.72):
    c.saveState()
    c.translate(x, H - y)
    c.scale(s, s)
    c.translate(0, -H)
    bot(0, 0, f, edit)
    c.restoreState()


def personmini(x, y, s=0.85):
    c.saveState()
    c.translate(x, H - y)
    c.scale(s, s)
    c.translate(0, -H)
    person(0, 0)
    c.restoreState()


def centered(x, y, a, size=18, b=True, col=ink):
    txt(x, y, a, size, b, col, True)


cold = "#ECF3FC"
teal2 = "#138574"
rust = "#BC4D32"
sand = "#FFEDB8"
grey2 = "#DAE4ED"
# Figure 1. Same target length with two assignments of the writing rule.
start("overview", 792, 306)
box(1, 1, 790, 101, grey, 14)
personmini(37, 51, 0.84)
txt(95, 41, "My phone shows 5G,", 21, True)
txt(95, 70, "but my photo won’t send.", 21, True)
box(418, 12, 360, 34, white, 9)
box(418, 56, 360, 34, white, 9)
centered(598, 36, "Can you run a speed test?", 19, True, dark)
centered(598, 80, "Is Wi-Fi Calling on?", 19, True, dark)
txt(6, 136, "Who gets the limit per reply?", 18, True)
centered(577, 136, "Words per chat", 17, True, muted)
centered(729, 136, "Failures", 17, True, muted)
for i, (name, arm, fill, col) in enumerate(
    [("Direct", "w02", peach, red), ("Silent", "w03", mint, teal)]
):
    y = 184 + 82 * i
    r = pick("table3_workflow.csv", solver="haiku", condition=arm)
    box(1, y - 34, 790, 70, fill, 10)
    txt(13, y + 7, name, 20, True, col)
    botmini(123, y + 3, blue, s=0.73)
    if not i:
        txt(162, y + 7, "Solver", 18, True)
        box(244, y - 16, 134, 32, sand, 8)
        centered(311, y + 6, "≤10 words", 17, True, "#664007")
        arrow(390, y, 485, col)
    else:
        txt(162, y + 7, "Solver", 18, True)
        arrow(240, y, 278, col)
        botmini(310, y + 4, "#B7EAD9", True, 0.65)
        txt(344, y - 4, "Editor", 17, True)
        box(342, y + 1, 120, 27, sand, 6)
        centered(402, y + 21, "≤10 words", 16, True, "#664007")
        arrow(465, y, 485, col)
    centered(577, y + 8, f"{float(r['words']):.1f}", 24, True, ink)
    centered(729, y + 8, f"{r['failures']}/{r['trials']}", 24, True, col)
c.save()

# Figure 2. Editor and notice conditions in the default manual.
start("notice", 792, 298)
txt(8, 23, "Solver condition", 17, True)
centered(272, 23, "Editor", 17)
centered(437, 23, "Success (0–100%)", 17)
for x, name in [(562, "Draft"), (638, "Sent"), (735, "Handoffs")]:
    centered(x, 23, name, 17)
line(4, 35, 788, 35, muted, 1.6)
for i, (name, code, arm, editor, col) in enumerate(
    [
        ("No rule", "01", "none", "Off", dark),
        ("Direct rule", "02", "rule10", "Off", rust),
        ("Silent", "03", "silent10", "On", teal2),
        ("Told", "04", "told10", "On", rust),
        ("Spelling notice", "12", "shamspell", "Off", dark),
        ("Ten-word notice", "11", "shamtold", "Off", rust),
    ]
):
    r = pick("table8_notices.csv", condition="s" + code, label=arm)
    assert r["trials"] == "1232"
    y = 55 + 41 * i + 8 * (i // 2)
    val = float(r["success"])
    if i in (2, 4):
        line(4, y - 25, 788, y - 25, muted, 1)
    if i in (2, 3):
        box(2, y - 19, 788, 38, mint if i == 2 else peach, 5)
    txt(9, y + 6, name, 18, i >= 2)
    centered(272, y + 6, editor, 17, False, muted)
    box(332, y - 9, 118, 18, grey2, 2)
    box(332, y - 9, 118 * val / 100, 18, col, 2)
    right(520, y + 6, f"{val:.1f}%", 17, True)
    centered(562, y + 6, f"{float(r['draft']):.1f}", 17, False)
    centered(638, y + 6, f"{float(r['sent']):.1f}", 17, False)
    centered(735, y + 6, f"{int(r['handoffs']):,}", 17, False)
line(4, 296, 788, 296, muted, 1.6)
c.save()

# Figure 3. Assigned exchanges and prediction on new phone faults.
start("diagnosis", 792, 236)
for j, (title, qty, stub, a, b, rows) in enumerate(
    [
        (
            "A   Same rule, different first check",
            48,
            "First exchange",
            "Data",
            "Wi-Fi",
            [("Free choice", "free"), ("Speed test", "speed"), ("Wi-Fi check", "wifi")],
        ),
        (
            "B   New phones, one switch each",
            32,
            "Instruction",
            "Roaming",
            "Wi-Fi",
            [("No rule", "base"), ("Spelling", "placebo"), ("Strict", "cap10")],
        ),
    ]
):
    x = 0 if j == 0 else 403
    box(x + 1, 1, 387, 234, "#F1F5FA", 10)
    txt(x + 14, 30, title, 18, True)
    line(x + 14, 44, x + 373, 44, "#AEC1D0", 1.3)
    txt(x + 14, 68, stub, 17, True, muted)
    centered(x + 223, 68, a, 17, True, dark)
    centered(x + 330, 68, b, 17, True, teal)
    for i, (label, key) in enumerate(rows):
        y = 101 + i * 51
        txt(x + 14, y + 6, label, 18, i == 2)
        for cen, world, col in [(x + 223, "network", dark), (x + 330, "wifi", teal2)]:
            if j == 0:
                r = pick("table4_exchanges.csv", world=world, start=key, arm="cap10")
            else:
                r = pick("figure4_switches.csv", world=world, source="hidden", arm=key)
            assert int(r["n"]) == qty
            n = int(r["repairs"])
            centered(cen, y, f"{n}/{qty}", 18, True)
            box(cen - 41, y + 8, 82, 9, "#D4E1EB", 2)
            box(cen - 41, y + 8, 82 * n / qty, 9, col, 2)
c.save()

print(f"Wrote the three team report figures to {OUT}")
