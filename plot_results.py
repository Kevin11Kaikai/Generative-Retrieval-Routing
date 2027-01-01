"""Write the README figure from the released 2017 paired estimates. Standard library only."""
from check_results import comparisons, EVIDENCE

WIDTH, HEIGHT = 1000, 358
NAVY, SILVER, INK = "#142D40", "#d8e3ed", "#445e71"
BLUE, ORANGE = "#006a9c", "#af4913"


def x(value):
    return 498 + 14.5 * value


def build():
    image = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">Learned routing compared with two baselines in 2017</title>',
        '<desc id="desc">Routing beats random calls under all three snapshots. '
        'Only the original graph gains from routing compared with no calls. '
        'Lines show paired 95% bootstrap intervals.</desc>',
        '<rect width="100%" height="100%" rx="9" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(px, py, label, color=INK, size=16, weight=400, anchor="start"):
        image.append(f'<text x="{px}" y="{py}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        image.append(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" '
                     f'stroke="{color}" stroke-width="{width}"/>')

    def mark(px, py, kind):
        if kind == 0:
            image.append(f'<circle cx="{px:.2f}" cy="{py}" r="6" fill="{BLUE}"/>')
        else:
            image.append(f'<path d="M{px:.2f} {py-7}l7 7 -7 7 -7 -7Z" fill="{ORANGE}"/>')

    text(24, 34, "Change in NDCG@10 × 100,000", NAVY, 22, 700)
    mark(453, 28, 0)
    text(468, 34, "vs. random routing", BLUE, 17, 700)
    mark(697, 28, 1)
    text(713, 34, "vs. graph alone", ORANGE, 17, 700)
    line(24, 53, 974, 53, SILVER)
    for tick in range(-20, 31, 10):
        line(x(tick), 65, x(tick), 284, SILVER if tick else "#708496", 1 if tick else 2)
        text(x(tick), 306, f"{tick:+d}" if tick else "0", anchor="middle")
    sources = [c for c in comparisons() if c.window == "future"]
    labels = [("Original graph", "2014 catalog"), ("Updated graph", "2014 catalog"),
              ("Updated graph", "Expanded catalog")]
    for i, (c, names) in enumerate(zip(sources, labels, strict=True)):
        y = 98 + 76 * i
        text(24, y-3, names[0], NAVY, 18, 700)
        text(24, y+18, names[1], INK, 16)
        if i:
            line(24, y-38, 974, y-38, "#e8eef3")
        for j, (base, bounds, color) in enumerate((
            (c.random, c.interval_random, BLUE), (c.graph, c.interval_graph, ORANGE)
        )):
            row = y - 13 + j*26
            effect = (c.routed-base)*1e5
            lo, hi = (x(b*1e5) for b in bounds)
            line(lo, row, hi, row, color, 2.5)
            for cap in (lo, hi):
                line(cap, row-5, cap, row+5, color, 2)
            mark(x(effect), row, j)
            text(round(hi+12), row+6, f"{effect:+.2f}", color, 17, 700)
    text(24, 338, "2017 · Toys and Sports weighted equally · 50% call rate · 95% paired bootstrap intervals", INK, 16)
    return "\n".join(image + ["</g>", "</svg>"]) + "\n"


if __name__ == "__main__":
    (EVIDENCE / "routing.svg").write_text(build(), encoding="utf-8")
