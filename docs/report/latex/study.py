"""Read the frozen v0.2.1 data. The calculations here only summarize recorded estimates."""

import csv
import hashlib
import io
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("LILD_RESULTS", ROOT / "lild-results-v0.2.1.zip"))
DIGEST = "fcba8dcc43290ea88330eb7626b51a041c7a068cc447d264d16b0a6b37cdc338"
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
    raise ValueError(
        "Expected the unmodified v0.2.1 results archive. Its SHA-256 does not match."
    )
Z = zipfile.ZipFile(ARCHIVE)


def data(path):
    return Z.read("lild-results-v0.2.1/" + path).decode("utf-8-sig")


def rows(path):
    return list(csv.DictReader(io.StringIO(data(path + ".csv"))))


def check(v, w, eps=1e-9):
    assert abs(v - w) < eps, (v, w)


S = ["validation", "test"]
N = [1196, 319]
main = "1.2/D/A/M07"
orig = "1.0/Original"


def mo(u):
    return "1.2/D/" + u


def key(r):
    return r["system_id"]


F = [{key(r): r for r in rows("tables/" + s + "_2691")} for s in S]
counts = rows("tables/all_5382_object_counts")
C = [{key(r): r for r in counts if r["sample"] == s} for s in S]


def mets(i, x):
    return [float(F[i][x][t]) * 100 for t in "RPJ"]


def diff(i, x, y=main):
    """Return evaluated system y minus comparator x in percentage points."""
    return [a - b for a, b in zip(mets(i, y), mets(i, x))]


def cnt(i, x, k):
    return int(C[i][x][k])


def fmt(v, n=3, signed=True):
    if abs(v) < 0.5 * 10**-n:
        v = 0.0
    return (f"{v:+.{n}f}" if signed and v else f"{v:.{n}f}").replace("-", "−")


regnames = {
    orig: ("Unchanged YOLOv5s", "Original"),
    "1.0/Vfix/Residual": ("Vertical expansion + residual correction", "Vfix/Residual"),
    "1.0/B5/Decision": ("Nearest neighbors + decision rule", "B5/Decision"),
    mo("vertical_refit"): ("Refitted vertical expansion", "D/vertical_refit"),
    mo("knn_refit"): ("Refitted nearest neighbors", "D/knn_refit"),
    mo("dev_selected_control"): ("Development-selected control", "D/dev_selected_control"),
    mo("candidate_only"): ("Candidate features only", "D/candidate_only"),
    mo("vision_only"): ("Image strips only", "D/vision_only"),
    "1.2/T/A/M07": ("Source training + target adaptation", "T/A/M07"),
}
control_names = [
    "Single expert",
    "Whole-box gate",
    "Coordinate mean",
    "Directional median",
    "Signed regression",
    "Original + residual",
    "Translation at fixed area",
    "Reshaping at fixed area",
    "Uncalibrated search",
    "Risk-neutral Pareto",
]


def control(j, route="D"):
    """Return a control and its paired policy under the same search limit."""
    return f"1.2/{route}/C{j:02d}", f"1.2/{route}/ConstrainedJoint/M" + (
        "06" if j == 9 else "10" if j == 10 else "07"
    )


G = rows("tables/independent_LI_to_LD")
A = [
    {
        r["li_id"]: r
        for r in G
        if r["route"] == "D" and r["sample"] == s and r["key"].endswith("/M07")
    }
    for s in S
]


def geom(i, z):
    r = A[i][z]
    return [
        1 + float(r["LI_added_area"]),
        100 * float(r["LI_FCR"]),
        100 * float(r["LI_R"]),
        100 * float(r["J"]),
        int(r["same_as_raw_n"]),
    ]


def decomposition(i):
    r, p, j = mets(i, main)
    cap = geom(i, "A")[2]
    return [100 - cap, cap - r, r - j, 100 - j]


effects = [rows("inference/" + s + "/primary_effects") for s in S]


def bounds(i, x):
    """Read the three simultaneous lower bounds, checking repeated endpoints."""
    nm = regnames[x][1]
    b = [r for r in effects[i] if r["candidate"] == "D/A/M07" and r["reference"] == nm]
    a = []
    for k, v in zip("RPJ", diff(i, x)):
        z = [r for r in b if r["metric"] == k]
        assert len(z) and len(set(r["lower_bonf"] for r in z)) == 1
        check(v, float(z[0]["delta"]) * 100)
        a.append(float(z[0]["lower_bonf"]) * 100)
    return a


dev = rows("diagnostics/12_dev_matched_33500")
dv = {
    m: [r for r in dev if r["route"] == "D" and r["key"] == "A/" + m]
    for m in ["M06", "M07", "M10"]
}


def devpos(m):
    return [sum(float(r["d" + c + "_pp"]) > 0 for r in dv[m]) for c in "RPJ"] + [
        sum(r["win3"] == "True" for r in dv[m])
    ]


D = [{r["condition"]: r for r in dv[m]} for m in ["M07", "M06", "M10"]]
classes = [r["condition"] for r in rows("registry/conditions")]
claims = [rows("inference/" + s + "/primary") for s in S]
J95 = rows("diagnostics/08_threshold_transitions")
risk = rows("diagnostics/26_loss_scenarios")


def utility(i, m):
    t = next(
        r
        for r in risk
        if r["sample"] == S[i] and r["method"] == "A/" + m and float(r["lambda_loss"]) == 1
    )
    return [float(t[k]) for k in ["mean_gain_pp", "mean_loss_pp"]]


hist = [k for k in F[0] if F[0][k]["kind"] == "historical"]


def checkstudy():
    """Cross-check the archived configurations, headline counts and deltas."""
    assert len(hist) == 1341 and len(G) == 2640
    assert F[0].keys() == F[1].keys() == C[0].keys() == C[1].keys()
    assert len(dev) == 33500 and len(classes) == 25 and all(set(i) == set(classes) for i in D)
    assert sum(all(min(diff(i, k)) > 0 for i in range(2)) for k in hist) == 448
    assert all(diff(i, k)[2] > 0 for i in range(2) for k in hist)
    for i in range(2):
        assert len(F[i]) == 2691 and len(effects[i]) == 84 and len(A[i]) == 66
        assert [r["id"] for r in claims[i] if r["reject"] == "True"] == ["H2_D-T"]
        for k in F[i]:
            for c in "RPJ":
                check(float(F[i][k][c]), float(C[i][k][c]))
            assert int(C[i][k]["n"]) == N[i]
            assert all(
                F[i][k][h] == F[0][k][h]
                for h in ["kind", "route", "key", "inflation", "deflation"]
            )
        for z in A[i]:
            check(mets(i, mo(z + "/M07"))[2], geom(i, z)[3])
        for m in ["M06", "M07", "M10"]:
            g, l = utility(i, m)
            check(g - l, diff(i, orig, mo("A/" + m))[2])
        a, b, c, z = decomposition(i)
        check(a + b + c, z)
        for k in regnames:
            bounds(i, k)
        v = next(
            r
            for r in J95
            if r["method"] == "A/M07"
            and r["metric"] == "J"
            and r["sample"] == S[i]
            and float(r["cutoff"]) == 0.95
        )
        assert int(v["pre"]) == cnt(i, orig, "J_ge95") and int(v["post"]) == cnt(
            i, main, "J_ge95"
        )
        assert int(v["inbound"]) - int(v["outbound"]) == int(v["post"]) - int(v["pre"])
    assert [k for k in regnames if all(min(bounds(i, k)) > 0 for i in range(2))] == [
        "1.0/B5/Decision",
        mo("vertical_refit"),
    ]


checkstudy()
