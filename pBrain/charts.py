"""Dependency-free SVG plots with text equivalents in screen.md."""

import math

PALETTE = ["#12567a", "#cb5414", "#7f4296", "#137466", "#a32c4c"]


def plot(items, cache=False):
    title = (
        "Live state by consumed tokens"
        if cache
        else "Exact answers and warm request latency"
    )
    subtitle = (
        "Batch one  /  FP32  /  log scales"
        if cache
        else "One CPU thread  /  200 commands  /  upper left is better"
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 440" role="img"><title>{title}</title>',
        '<rect width="840" height="440" fill="#fafbfc"/><g font-family="system-ui, sans-serif" fill="#1a3343">',
    ]

    def label(x, y, s, size=13, anchor="start", color="#1a3343", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{s}</text>'
        )

    def line(x, y, X, Y):
        svg.append(f'<path d="M{x} {y} L{X} {Y}" stroke="#d4dfe4"/>')

    label(32, 37, title, 23, weight=700)
    label(32, 62, subtitle, 14, color="#4b6776")
    xvals = [32, 128, 512, 2048] if cache else list(range(14, 24))
    yvals = (
        [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
        if cache
        else [10, 20, 30, 40, 50]
    )

    def x(v):
        return 90 + (math.log2(v / 32) * 90 if cache else (v - 14) * 76)

    def y(v):
        return 369 - (math.log2(v * 16) * 27 if cache else (v - 10) * 6.6)

    for v in yvals:
        line(90, y(v), x(xvals[-1]), y(v))
        label(78, y(v) + 4, f"{v:g}", 12, "end")
    for v in xvals:
        line(x(v), 99, x(v), 369)
        label(x(v), 391, str(v), 12, "middle")
    label(90, 87, "Live MiB" if cache else "Exact (%)", 12)
    label(
        360 if cache else 432,
        420,
        "Prefix tokens" if cache else "Median request time (ms)",
        14,
        "middle",
    )
    for item, color in zip(items, PALETTE, strict=True):
        r = item["row"]
        if cache:
            pts = [
                (x(v["length"]), y(v["primary"]["live_bytes"] / 2**20))
                for v in item["fixed"]
                if v["threads"] == 1
            ]
            points = " ".join(f"{a},{b}" for a, b in pts)
            svg.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="2.6" fill="none"/>'
            )
            dy = {"hybrid": -9, "conv_mqa": 12}.get(r["model"], 4)
            label(646, pts[-1][1] + dy, r["model"], 14, color=color, weight=650)
        else:
            pts = [(x(r["p50_ms"]), y(r["exact"] / 2))]
            a, b = pts[0]
            label(a + 11, b + 4, r["model"], 15, color=color, weight=650)
        for a, b in pts:
            svg.append(
                f'<circle cx="{a}" cy="{b}" r="{4 if cache else 6}" fill="{color}" stroke="white" stroke-width="1.4"/>'
            )
    return "".join(svg + ["</g></svg>"]).encode()
