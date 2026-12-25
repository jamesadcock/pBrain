"""Small, dependency-free plot of the six measured rates per model and split."""

from html import escape


def plot(data, names):
    selected = data["decision"]["overall"]["selected"]
    width, height = 1000, 696
    ink, muted, rule = "#183447", "#476072", "#d7e2ea"
    colours = ("#006991", "#a7460a")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">pBrain exact matches and false calls by seed</title>',
        '<desc id="desc">Each row shows three seeds and their mean. '
        'Validation appears above the held-out results. Both axes span zero to '
        '100 percent. Exact matches should be high and false calls low.</desc>',
        '<rect width="100%" height="100%" fill="#fcfdff"/>',
        f'<g font-family="system-ui,sans-serif" fill="{ink}">',
    ]

    def label(x, y, text, size=14, fill=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    def line(x1, y1, x2, y2, colour, thickness=1):
        svg.append(
            f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{colour}" '
            f'stroke-width="{thickness}"/>'
        )

    label(28, 39, "pBrain   /   Three-seed confirmation", 23, weight=700)
    label(28, 66, "Dots show seeds 17, 29 and 43 from top to bottom. Each dark line and printed value show the mean.", 15, muted)
    label(188, 109, "Exact matches  ·  higher is better", 16, colours[0], 700)
    label(601, 109, "False calls  ·  lower is better", 16, colours[1], 700)
    for i, split in enumerate(("val", "test")):
        top = 150 + i * 255
        label(28, top, ("Validation", "Final test")[i], 17, weight=700)
        for j, name in enumerate(names):
            y = top + 31 + 41 * j
            if name == selected:
                svg.append(f'<rect x="15" y="{y - 19}" width="970" height="38" rx="5" fill="#e9f2f8"/>')
            label(28, y + 5, name, 15, weight=700 if name == selected else 500)
        for k, (x0, metric) in enumerate(((188, "exact_pct"), (601, "false_pct"))):
            for tick in range(0, 101, 25):
                x = x0 + 3 * tick
                label(x, top, str(tick) + "%", 12, muted, anchor="middle")
                line(x, top + 12, x, top + 214, rule)
            for j, name in enumerate(names):
                y = top + 31 + j * 41
                stat = data[split]["summary"][name]["stats"][metric]
                x = x0 + stat["mean"] * 3
                line(x0, y, x0 + 300, y, rule)
                line(x, y - 13, x, y + 13, ink, 2)
                for offset, val in zip((-8, 0, 8), stat["values"], strict=True):
                    svg.append(
                        f'<circle cx="{x0 + val * 3}" cy="{y + offset}" r="4.2" '
                        f'fill="{colours[k]}" stroke="white" stroke-width="1"/>'
                    )
                label(x0 + 65 + 300, y + 5, f'{stat["mean"]:.1f}%', 15, colours[k], 650, "end")
    line(28, 630, 972, 630, rule)
    label(28, 655, f"Shading marks {selected}, chosen on validation before test scoring.", 14, weight=600)
    label(28, 678, "Per seed and split, exact rates use all 1,000 requests. False-call rates use the 250 requests requiring clarification or refusal.", 13, muted)
    return "\n".join(svg + ["</g></svg>"]) + "\n"
