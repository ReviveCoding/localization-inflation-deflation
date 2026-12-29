"""Write static manuscript panels from the digest-checked public aggregate release."""

from pathlib import Path

from study import (
    A,
    J95,
    S,
    bounds,
    check,
    cnt,
    control,
    control_names,
    decomposition,
    devpos,
    diff,
    fmt,
    geom,
    main,
    mets,
    mo,
    orig,
    regnames,
    rows,
    utility,
)

here = Path(__file__).resolve().parent
path = here / "tables"
path.mkdir(exist_ok=True)
panels = []


def tab(id, header, sub, fields, lines, fmt_, transitions=()):
    assert len(lines) > 0 and len(fields) == len(fmt_)
    panels.append(id)
    out = [
        r"\begingroup",
        r"\par\medskip\noindent\textbf{" + header + r"}\par\nobreak\smallskip",
        r"\noindent\begin{minipage}{\linewidth}\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.13}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + fmt_ + r"@{}}\toprule",
        " & ".join(fields) + r" \\ \midrule",
    ]
    for j, r in enumerate(lines):
        assert len(r) == len(fields), (id, r)
        if j in transitions:
            out.append(r"\midrule")
        out.append(" & ".join(r) + r" \\")
    out.extend(
        [
            r"\bottomrule\end{tabular*}\par\smallskip",
            r"\footnotesize " + sub + r"\par\end{minipage}\par\medskip",
            r"\endgroup",
        ]
    )
    (path / (id + ".tex")).write_text("\n".join(out) + "\n", encoding="utf8")


def tex(v):
    return "$" + fmt(v).replace("−", "-") + "$"


def triple(k, y=main):
    return [tex(x) for i in (0, 1) for x in diff(i, k, y)]


hd = ["Comparator", "V R", "V P", "V IoU", "Rpl R", "Rpl P", "Rpl IoU"]
ordnames = [
    "YOLOv5s unchanged",
    "Vertical + residual",
    "KNN + decision",
    "Vertical, refitted",
    "KNN, refitted",
    "Selected control",
    "Candidates only",
    "Image strips only",
    "Adapted transfer",
]
cap = "V denotes validation and Rpl denotes separate replication. R is region recall and P is region precision. "
tab(
    "t02a",
    "2A. LI Raw with target-trained robust LD",
    cap
    + "Values in pp subtract each comparator from the same prespecified model. Component bounds appear in panel 14.",
    hd,
    [[n] + triple(k) for n, k in zip(ordnames, regnames)],
    "lrrrrrr",
    [3, 6, 8],
)
older = [
    ("Uniform tightening", "1.0/UniformDeflation"),
    ("Weighted fusion, internal", "1.0/WeightedFusion"),
    ("Direct edge regression", "1.0/DirectEdge"),
    ("Direct center prediction", "1.0/DirectCenter"),
    ("Clipped direct prediction", "1.0/DirectClip"),
    ("Free joint prediction", "1.0/FreeJoint"),
    ("Multitask prediction", "1.0/MultitaskDirect"),
    ("ABC, refitted", "1.0/ABC_refit"),
    ("Raw, 98th statistic", "1.0/Raw98"),
    ("LI v1.1, 98th statistic", "1.0/V1198"),
    ("Direct Pareto rule", "1.1/Direct Pareto Optimization"),
    ("Quantile + learned gate", "1.1/Quantile + Learned Gate"),
    ("Joint end-to-end rule", "1.1/Joint End-to-End Optimization"),
    ("Gain rule, original limits", "1.1/B0/LD Gain-Optimized"),
]
tab(
    "t02b",
    "2B. Differences from earlier systems",
    cap
    + "LI Raw with robust LD minus each recorded configuration in pp. Weighted fusion denotes the internal control. These observed differences do not isolate individual components.",
    hd,
    [[n] + triple(k) for n, k in older],
    "lrrrrrr",
    [10],
)
tab(
    "t02c",
    "2C. Decision controls under the Constrained Joint search limit",
    cap
    + "Target training throughout. Compare robust LD to controls 1 to 8, calibrated gain to uncalibrated search and joint risk to the risk-neutral control. Values are changes in pp.",
    hd,
    [[nm] + triple(*control(j + 1)) for j, nm in enumerate(control_names)],
    "lrrrrrr",
    [8, 9],
)
liorder = [
    "A",
    "B0",
    "B1",
    "B3",
    "B5",
    "B7",
    "B10",
    "LI10",
    "V",
    "V12",
    "B13",
    "CompetitiveJoint",
    "ConstrainedJoint",
    "TreeRank",
    "LIrank",
]


def LI(z):
    g = [geom(i, z) for i in [0, 1]]
    n = {
        "B0": "Original-box limit",
        "B3": "Envelope + margin",
        "B5": "Nearest neighbors",
        "B10": "ExtraTrees",
        "ConstrainedJoint": "Constrained Joint",
    }.get(z, A[0][z]["inflation"])
    return (
        [n]
        + [f"{v[0]:.3f}" for v in g]
        + [f"{v[1]:.2f}" for v in g]
        + [f"{v[4]:,}" for v in g]
    )


tab(
    "t02d",
    "2D. Alternative search regions with robust LD",
    "V denotes validation and Rpl denotes separate replication. Area is a mean multiple of the detector box area. FCR is full capture in percent before LD. Same counts final boxes matching LI Raw among 1,196 and 319 cars.",
    ["Limit", "V area", "Rpl area", "V FCR", "Rpl FCR", "V same", "Rpl same"],
    [LI(z) for z in liorder],
    "lrrrrrr",
    [7, 13],
)
named = [
    (orig, "YOLOv5s"),
    (main, "Robust LD"),
    (mo("A/M06"), "Calibrated gain"),
    (mo("A/M10"), "Joint risk"),
]
r13 = []
for i in range(2):
    for k, name in named:
        r13.append(
            [["Validation", "Replication"][i], name]
            + [f"{a:.3f}" for a in mets(i, k)]
            + [str(cnt(i, k, "J_ge95"))]
            + (
                ["n/a", "n/a"]
                if k == orig
                else [str(cnt(i, k, q)) for q in ["J_gain_gt2pp", "J_loss_gt2pp"]]
            )
        )
tab(
    "t13",
    "13. Localization of matched cars on Open Images",
    r"R, P and IoU are per-object means in percent. The final three columns count cars at IoU $\geq 0.95$ and those gaining or losing more than two IoU points relative to YOLOv5s. All three LD rules use LI Raw.",
    ["Sample", "Method", "R", "P", "IoU", r"$\geq .95$", "Gains", "Losses"],
    r13,
    "llrrrrrr",
    [4],
)
tab(
    "t14",
    "14. Simultaneous one-sided component lower bounds",
    cap
    + "Bonferroni lower bounds in pp use 84 components per sample. The separate Holm procedure tests all required endpoints within a claim, then adjusts for the ten claims. Only direct target training versus transfer passed in both samples.",
    hd,
    [
        [n] + [tex(v) for i in range(2) for v in bounds(i, k)]
        for k, n in zip(regnames, ordnames)
    ],
    "lrrrrrr",
    [3, 6, 8],
)
r15 = []
for i, s in enumerate(S):
    for r in J95:
        if r["sample"] == s and r["method"] == "A/M07" and r["metric"] == "J":
            r15.append(
                [["Validation", "Replication"][i], f"{float(r['cutoff']):.2f}"]
                + [r[x] for x in ["pre", "post", "inbound", "outbound"]]
                + [tex(float(r["change_pp"]))]
            )
tab(
    "t15",
    "15. Movement across IoU thresholds",
    "The original match defines cohort membership. In and out refer to crossing the specified IoU threshold after refinement by LI Raw and robust LD. The net rate change in pp uses all matched cars in that sample.",
    ["Sample", "Threshold", "Original", "Refined", "In", "Out", "Net (pp)"],
    r15,
    "lrrrrrr",
    [6],
)
r16 = []
for j in (9, 10):
    for k, nm in zip(
        control(j),
        (
            ["Uncalibrated search", "Calibrated gain"]
            if j == 9
            else ["Risk-neutral Pareto", "Joint risk"]
        ),
    ):
        r16.append(
            [nm]
            + [str(cnt(i, k, f)) for i in range(2) for f in ("J_gain_gt2pp", "J_loss_gt2pp")]
        )
tab(
    "t16",
    "16. Large corrections under the same search limit",
    "Counts use changes strictly greater than two IoU points in the indicated direction relative to YOLOv5s. Both pairs use the Constrained Joint region and target training.",
    ["Decision rule", "V gains", "V losses", "Rpl gains", "Rpl losses"],
    r16,
    "lrrrr",
    [2],
)
tab(
    "t17",
    "17. Decomposition of the IoU shortfall",
    r"Let $S$ denote the inflated region, $B$ the final box inside $S$ and $G$ the annotation. The terms are $1-R(S,G)$, $R(S,G)-R(B,G)$ and $R(B,G)-J(B,G)$ in pp. The equality holds before rounding.",
    ["Sample", "Outside region", "Lost in LD", "Excess area", "Total"],
    [
        [s] + [f"{x:.3f}" for x in decomposition(i)]
        for i, s in enumerate(["Validation", "Replication"])
    ],
    "lrrrr",
)
edge = rows("diagnostics/05_four_edges")


def side(i, ed):
    return float(
        next(
            r
            for r in edge
            if r["sample"] == S[i]
            and r["method"] == "A/M07"
            and r["stratum"] == "all"
            and r["edge"] == ed
        )["dJ_pp"]
    )


for i in range(2):
    check(sum(side(i, z) for z in "LTRB"), diff(i, orig)[2])
tab(
    "t18",
    "18. Incremental IoU change by edge",
    "For each car, average the increment from moving a side across all 24 orders. Sum before rounding. This is an accounting of box changes in pp, without causal attribution.",
    ["Sample", "Left", "Top", "Right", "Bottom", "Sum"],
    [
        [s] + [tex(side(i, z)) for z in "LTRB"] + [tex(diff(i, orig)[2])]
        for i, s in enumerate(["Validation", "Replication"])
    ],
    "lrrrrr",
)
stability = rows("diagnostics/27_dev_seeds_and_independent")


def devrow(m, n):
    r = next(z for z in stability if z["key"] == "A/" + m and z["route"] == "D")
    return (
        [n]
        + [str(v) for v in devpos(m)]
        + [r["wins_all_seeds_and_ensemble"], r["wins_J_all_seeds_and_ensemble"]]
    )


tab(
    "t19",
    "19. Improvements across 25 development conditions",
    "The first four counts describe the ensemble versus the original detector. The last two require every seed and the ensemble to improve on all three metrics or on IoU alone. Sixteen VOC settings overlap.",
    ["Method", "R", "P", "IoU", "All three", "All, stable", "IoU, stable"],
    [devrow(k[-3:], n) for k, n in named[1:]],
    "lrrrrrr",
)
tab(
    "t20",
    "20. Sensitivity to the cost of an IoU loss",
    r"Utility is the mean positive part of the IoU change minus $\lambda$ times the mean negative magnitude, with zeros included. The column suffix is $\lambda$. The unchanged detector has zero utility. Values in pp are descriptive.",
    ["Method", "V 1", "V 2", "V 3", "Rpl 1", "Rpl 2", "Rpl 3"],
    [
        [nm]
        + [
            tex(g - w * l)
            for i in range(2)
            for g, l in [utility(i, k[-3:])]
            for w in [1, 2, 3]
        ]
        for k, nm in named[1:]
    ],
    "lrrrrrr",
)
for p in panels:
    assert (path / (p + ".tex")).is_file()
print(f"Built and checked {len(panels)} panels.")
