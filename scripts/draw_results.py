"""Plot overlap and loss counts from the study summary."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, TEAL, BLUE, GREY = "#162741", "#435875", "#00765F", "#205DAD", "#8B9CB6"


def chart():
    with (ROOT / "results" / "summary.csv").open(encoding="utf-8") as f:
        lookup = {(r["sample"], r["system"]): r for r in csv.DictReader(f)}
    art = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="378" viewBox="0 0 1140 378" role="img" aria-labelledby="title desc">',
        '<title id="title">Localization of matched cars on Open Images</title>',
        '<desc id="desc">The left panel compares high-overlap counts for YOLOv5s and robust LD. The right panel compares large losses with and without gain calibration.</desc>',
        '<rect width="1140" height="378" fill="#F4F7FB" rx="18"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        '<path d="M570 28 V350" stroke="#D4DFEC" stroke-width="2"/>',
    ]

    def label(x, y, value, size, color=INK, bold=False, end=False):
        art.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{"end" if end else "start"}">{escape(value)}</text>'
        )

    panels = [
        (
            "Boxes with IoU ≥ 0.95",
            "Fraction of matched cars",
            "J_ge95",
            30,
            TEAL,
            [("Original", "YOLOv5s"), ("D/A/M07", "Robust LD")],
        ),
        (
            "IoU losses above 2 percentage points",
            "Change measured from the detector box",
            "J_loss_gt2pp",
            10,
            BLUE,
            [("D/C09", "Uncalibrated"), ("D/ConstrainedJoint/M06", "Calibrated")],
        ),
    ]
    for i, (title, subtitle, col, limit, color, methods) in enumerate(panels):
        x = 30 + i * 570
        label(x, 43, title, 26, INK, True)
        label(x, 71, subtitle, 19, MUTED)
        for j, (sample, name) in enumerate(
            [("validation", "Validation"), ("test", "Exploratory replication")]
        ):
            y = 110 + j * 118
            n = int(lookup[sample, "Original"]["n"])
            label(x, y, f"{name} ({n:,} cars)", 18, MUTED, True)
            for h, (key, system) in enumerate(methods):
                pos = y + 31 + 32 * h
                c = int(lookup[sample, key][col])
                percent = 100 * c / n
                assert 0 <= percent <= limit
                label(x, pos, system, 17, INK, h == 1)
                for width, fill in [
                    (232, "#E0E8F1"),
                    (232 * percent / limit, color if h else GREY),
                ]:
                    art.append(
                        f'<rect x="{x+125}" y="{pos-15}" width="{width:.3f}" height="17" rx="4" fill="{fill}"/>'
                    )
                label(
                    x + 514, pos, f"{c}  ({percent:.1f}%)", 18, color if h else MUTED, h == 1, True
                )
        label(
            x,
            345,
            [
                "Robust LD uses the LI Raw search region.",
                "Both searches use the same outer limits.",
            ][i],
            16,
            MUTED,
        )
        label(x + 514, 345, f"0 to {limit}%", 15, MUTED, False, True)
    return "\n".join(art + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "docs" / "results.svg").write_text(chart(), encoding="utf-8")
