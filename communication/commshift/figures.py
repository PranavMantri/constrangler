"""Paper figures. All measured quantities come from the regenerated tables.

The last drawing illustrates a hypothetical question in the session example.
"""

import csv
from pathlib import Path

import matplotlib as mpl
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as F
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def draw(out: Path):
    """Render deterministic vector PDFs from the analysis in out."""
    folder = out / "figures"
    folder.mkdir(exist_ok=True)

    def read(stem):
        with (out / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    requests = {r["arm"]: r for r in read("figure1_requests")}
    workflow = {r["condition"]: r for r in read("table3_workflow") if r["solver"] == "haiku"}
    actions = {r["path"]: r for r in read("figure3_lookup")}
    switches = {
        (r["world"], r["arm"]): r for r in read("figure4_switches") if r["source"] == "hidden"
    }
    notices = {r["condition"]: r for r in read("table8_notices")}
    c = H = None
    for a, b in [("r", ""), ("b", "-Bold")]:
        F.registerFont(TTFont(a, mpl.get_data_path() + "/fonts/ttf/DejaVuSans" + b + ".ttf"))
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
        nonlocal c, H
        H = h
        c = Canvas(str(folder / (name + ".pdf")), pagesize=(w, h), invariant=1)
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
                [(x + 13, y + 22), (x + 19, y + 9), (x + 35, y - 7), (x + 42, y), (x + 26, y + 16)],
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

    def badge(x, y):
        box(x - 57, y - 14, 114, 28, "#FFE6AD", 8, "#BA8022", 1.5)
        txt(x, y + 5.5, "≤10 words", 16, True, "#664007", True)

    start("overview", 1000, 465)
    box(1, 1, 998, 149, grey, 16)
    person(49, 77)
    txt(120, 33, "5G, but my photo won’t send.", 22, True)
    txt(120, 64, "Which check comes first?", 18, True, muted)
    txt(120, 99, "Can you run a speed test?", 20, True, dark)
    txt(120, 129, "Is Wi-Fi Calling on?", 20, True, dark)
    line(522, 20, 522, 131, "#BCCDDD")
    txt(550, 33, "Haiku’s first request", 19, True)
    txt(550, 59, f"{requests['base']['n']} replies per rule", 16, False, muted)
    for x, a in [(822, "No rule"), (934, "Strict ≤10")]:
        txt(x, 59, a, 17, True, muted, True)
    for y, a, key in [
        (88, "Speed test", "speed"),
        (114, "Wi-Fi Calling", "wifi"),
        (140, "Other", "other"),
    ]:
        u, v = (requests[k][key] for k in ("base", "cap10"))
        txt(550, y, a, 18)
        txt(822, y, str(u), 20, True, ink, True)
        txt(938, y, str(v), 20, True, red, True)
    txt(13, 185, "Separate telecom runs with Haiku", 20, True)
    txt(725, 182, "Words / chat", 18, True, ink, True)
    txt(909, 182, f"Failures / {workflow['w01']['trials']}", 18, True, ink, True)
    arms = [
        ("No rule", grey, ink, "w01"),
        ("Direct prompt", peach, red, "w02"),
        ("With editor", mint, teal, "w03"),
    ]
    max_failures = max(1, max(int(workflow[k]["failures"]) for *_, k in arms))
    for i, (lab, fc, col, code) in enumerate(arms):
        y = 237 + 91 * i
        w = f"{float(workflow[code]['words']):.1f}"
        n = int(workflow[code]["failures"])
        box(1, y - 42, 998, 84, fc, 12)
        txt(14, y + 6, lab, 18, True, col)
        bot(210, y + 1)
        if i == 2:
            arrow(251, y + 3, 338)
            txt(294, y - 8, "draft", 16, False, muted, True)
            bot(379, y + 2, "#86DDC1", True)
            arrow(429, y + 3, 531)
            txt(477, y - 8, "edit", 16, False, teal, True)
            badge(380, y + 26)
        else:
            arrow(251, y + 3, 531)
            txt(390, y - 8, "reply", 17, False, col, True)
            if i == 1:
                badge(210, y + 26)
        person(570, y + 2)
        line(639, y - 27, 639, y + 27, "#C1CED5", 1.5)
        txt(725, y + 8, w, 25, True, col, True)
        box(819, y - 8, 113, 16, white, 3)
        box(819, y - 8, 113 * n / max_failures, 16, col, 3)
        txt(964, y + 8, str(n), 23, True, col, True)
    c.save()
    start("switch", 490, 245)
    box(0, 0, 490, 245, grey, 12)
    txt(14, 26, "Same symptom, one switch to fix", 21, True)
    n_switch = int(switches["network", "base"]["n"])
    txt(14, 52, f"Successful repairs out of {n_switch} attempts", 16, False, muted)
    for j, (title, world) in enumerate(
        [("Enable roaming", "network"), ("Disable Wi-Fi Calling", "wifi")]
    ):
        counts = [int(switches[world, code]["repairs"]) for code in ("base", "placebo", "cap10")]
        y = 86 + 85 * j
        txt(14, y, title, 18, True)
        for i, (label, num, col) in enumerate(
            zip(["No rule", "Spelling", "Strict"], counts, [ink, dark, red])
        ):
            x = 14 + 156 * i
            txt(x, y + 24, label, 15, False, col)
            box(x, y + 33, 103, 11, white, 2)
            box(x, y + 33, 103 * num / n_switch, 11, col, 2)
            txt(x + 111, y + 44, str(num), 17, True, col)
    c.save()
    start("lookup", 492, 263)
    box(0, 0, 492, 263, "#F3F6FA", 12)
    bot(47, 45, blue)
    txt(93, 31, "One lookup sent. What next?", 21, True)
    txt(93, 60, "Start another call or wait for the result?", 17, False, muted)
    line(14, 80, 478, 80, "#CCD7E4", 2)
    txt(16, 105, "Notice", 17, True)
    txt(144, 105, "Context", 17, True)
    txt(317, 105, "Case 33", 17, True, ink, True)
    txt(430, 105, "Mean", 17, True, ink, True)
    for y, n, x, code in [
        (129, 0, 0, "spelling"),
        (171, 0, 1, "final_swap"),
        (213, 1, 1, "ten_words"),
    ]:
        u, v = (f"{float(actions[code][k]):.2f}%" for k in ("case33", "mean"))
        for X, B in [(14, n), (141, x)]:
            box(
                X,
                y - 16,
                115,
                35,
                peach if B else blue,
                6,
                red if x != n and X == 141 else None,
                2.6,
            )
            txt(
                X + 57.5,
                y + 7,
                "Ten words" if B else "Spelling",
                17,
                True,
                red if B else dark,
                True,
            )
        for X, val in [(317, u), (430, v)]:
            txt(X, y + 7, val, 20, True, teal if x != n else ink, True)
    txt(14, 254, "Probability of starting another tool call immediately", 17, False, muted)
    c.save()
    start("told", 512, 333)
    box(0, 0, 512, 333, "#F3F6FA", 12)
    txt(12, 24, "Gemma", 19, True)
    txt(232, 24, "Success", 17, True, ink, True)
    for x, t in [(359, "Draft"), (413, "Sent"), (476, "Human")]:
        txt(x, 24, t, 15, True, ink, True)

    def notice_row(y, lab, key, col):
        r = notices[key]
        p = round(float(r["success"]), 1)
        d, s = (f"{float(r[k]):.1f}" for k in ("draft", "sent"))
        h = f"{int(r['handoffs']):,}"
        txt(12, y + 6, lab, 16, False, ink)
        box(149, y - 7, 125, 14, "#DFE6ED", 3)
        box(149, y - 7, 125 * p / 60, 14, col, 3)
        txt(302, y + 6, "%0.1f" % p, 17, True, col, True)
        for x, t in [(359, d), (413, s), (476, h)]:
            txt(x, y + 6, t, 16, False, ink, True)

    notice_row(46, "No rule", "s01", muted)
    notice_row(73, "Direct", "s02", red)
    box(5, 92, 502, 32, blue, 6)
    txt(12, 114, "Editor on", 17, True, dark)
    txt(155, 114, "Same ten-word target", 16, False, dark)
    notice_row(142, "Silent", "s03", teal)
    notice_row(170, "Told", "s04", red)
    box(5, 188, 502, 32, blue, 6)
    txt(12, 210, "Editor off", 17, True, dark)
    txt(155, 210, "Every draft sent unchanged", 16, False, dark)
    notice_row(238, "Told placebo", "s11", red)
    notice_row(266, "Spelling", "s12", teal)
    line(149, 290, 274, 290, muted, 1)
    for k in [0, 30, 60]:
        x = 149 + 125 * k / 60
        line(x, 288, x, 295, muted, 1.6)
        txt(x, 316, str(k) + "%", 15, False, muted, True)
    txt(386, 316, "Words / reply", 15, False, muted, True)
    c.save()
    start("users", 500, 149)
    box(0, 0, 500, 149, grey, 10)
    txt(12, 23, "Does an exact timeout end the session?", 19, True)
    for y, ans, d in [(55, "Yes", dark), (92, "No", teal)]:
        box(12, y - 16, 51, 30, white, 7)
        txt(37, y + 5, ans, 17, True, d, True)
        for j in range(4):
            x = 88 + 33 * j
            box(x - 11, y, 22, 11, d, 4)
            circle(x, y - 6, 6, d)
        arrow(208, y, 249, muted)
        txt(264, y + 5, "One program", 17, True, ink)
        txt(446, y + 5, "≤ 1 pass", 17, True, d, True)
    txt(12, 135, "If this is the only fact learned, at most 2 of 8 pass.", 17, True, ink)
    c.save()
