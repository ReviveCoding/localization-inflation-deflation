"""Draw the three stages of the synthetic example in a common coordinate system."""

from pathlib import Path
from lild.demo import example


def draw():
    sample, cap, boxes, covered = example()
    anchor = sample["baseline"]
    chosen = boxes[6]
    slate, blue, green = "#253753", "#1b5cbd", "#04765b"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="344" viewBox="0 0 1110 344" role="img" aria-labelledby="title description">',
        '<title id="title">Detector box, search region and final box</title>',
        '<desc id="description">The search region covers 95 of 100 simulated expansions. The final box extends past the detector on three sides and moves inward at the top.</desc>',
        '<rect width="1110" height="344" rx="16" fill="#f3f6fb"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def line(x, y, text, size, color=slate, bold=False):
        weight = 700 if bold else 400
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{text}</text>'
        )

    def box(b, color, width=2, dash="none", fill="none"):
        x, y, r, t = b[:4]
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{r-x:.2f}" height="{t-y:.2f}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    for k, (name, desc) in enumerate(
        [
            ("Detector output", "Detector box and three proposals"),
            ("Inflation", f"{covered} of 100 scenarios covered"),
            ("Deflation", f"Top edge moves inward by {chosen[1] - anchor[1]:.2f} pixels"),
        ]
    ):
        parts.append(f'<g transform="translate({23+370*k},0)">')
        line(0, 36, name, 21, [slate, blue, green][k], True)
        parts.append('<g transform="translate(0,52)">')
        box([0, 0, 320, 200], "#d6dfec", 1, fill="#ffffff")
        for i in range(20, 320, 20):
            parts.append(f'<path d="M{i} 1v198" stroke="#eff3f8"/>')
        for i in range(20, 200, 20):
            parts.append(f'<path d="M1 {i}h318" stroke="#eff3f8"/>')
        if k:
            box(cap, blue, 2.4 if k == 1 else 1.9, "none" if k == 1 else "6 4", fill="#eaf2ff")
        if k == 0:
            for b in sample["candidates"]:
                box(b, "#8c9eb8", 1.6, "3 3")
        if k == 2:
            box(chosen, green, 3, fill="#d2f7e9")
        box(
            anchor,
            slate if k == 0 else "#66788f",
            2.6 if k == 0 else 1.5,
            "none" if k == 0 else "4 5",
        )
        parts.append("</g>")
        line(0, 279, desc, 15)
        parts.append("</g>")
    line(
        23,
        321,
        "Synthetic example. Each panel shows the same 320 × 200 image.",
        15,
        "#465e7a",
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    (Path(__file__).resolve().parents[1] / "docs" / "example.svg").write_text(
        draw(), encoding="utf-8"
    )
