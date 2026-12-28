"""Check the release tables without data downloads or third-party dependencies."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = (ROOT / "table_index.csv").is_file()
R = ROOT / ("registry" if FULL else "results")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(flag, what):
    if not flag:
        raise ValueError(what)


def close(a, b):
    require(math.isclose(float(a), float(b), rel_tol=0, abs_tol=2e-10), f"{a} differs from {b}")


def check_manifest():
    index = ROOT / "SHA256SUMS.txt" if FULL else R / "SHA256SUMS.txt"
    covered = set()
    for item in index.read_text().splitlines():
        expected, name = item.split("  ", 1)
        path = (index.parent / name).resolve()
        require(path.is_relative_to(index.parent) and path.is_file(), name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
        covered.add(path)
    expected = [p.resolve() for p in index.parent.rglob("*") if p.suffix in (".csv", ".json")]
    require(set(expected).issubset(covered), "Incomplete hash list")


def check_claims(path):
    primary = rows(path)
    require(len(primary) == 10 and len({r["id"] for r in primary}) == 10, "Claim count")
    running = 0.0
    for rank, row in enumerate(sorted(primary, key=lambda x: float(x["p"]))):
        running = min(1.0, max(running, (len(primary) - rank) * float(row["p"])))
        close(running, row["p_holm"])
        require((running < float(row["alpha"])) == (row["reject"] == "True"), row["id"])
    require([x["id"] for x in primary if x["reject"] == "True"] == ["H2_D-T"], "Claim decision")


def check_split(co, meta):
    data = [x for x in rows(R / "summary.csv") if x["sample"] == co]
    require(len(data) == 16 and len({x["system"] for x in data}) == 16, "Highlighted rows")
    u = {x["system"]: x for x in data}
    n = meta["counts"]["n"]
    for x in data:
        require(int(x["n"]) == n and int(x["J_up"]) + int(x["J_down"]) <= n, "Sample counts")
        for m in "RPJ":
            close((float(x[m]) - float(u["Original"][m])) * 100, x["d" + m + "_vs_original_pp"])
    robust = u["D/A/M07"]
    expected = {"validation": (194, 287, 106, 14, 202, 99), "test": (59, 86, 30, 3, 50, 27)}
    counts = tuple(
        int(u[key][field])
        for field, names in [
            ("J_ge95", ["Original", "D/A/M07"]),
            ("J_loss_gt2pp", ["D/C09", "D/ConstrainedJoint/M06"]),
            ("J_gain_gt2pp", ["D/C09", "D/ConstrainedJoint/M06"]),
        ]
        for key in names
    )
    require(counts == expected[co], "Reported high-overlap and gain/loss counts")
    for metric in "RPJ":
        require(float(robust[metric]) > float(u["T/A/M07"][metric]), "D vs T")
    check_claims(R / (co + "_claims.csv"))
    effects = [x for x in rows(R / "intervals.csv") if x["sample"] == co]
    require({x["metric"] for x in effects} == set("RPJ"), "Interval table")
    for e in effects:
        close(
            float(u[e["candidate"]][e["metric"]]) - float(u[e["reference"]][e["metric"]]),
            e["delta"],
        )
        require((float(e["lower_bonf"]) > 0) == (e["metric"] != "P"), "Simultaneous lower bound")
    require(meta["panel"]["claims"] == 2680 and meta["panel"]["rejected"] == 0, "Panel")
    if FULL:
        t = rows(ROOT / "tables" / (co + "_2691.csv"))
        lookup = {x["system"]: x for x in t}
        require(len(lookup) == len(t) == 2691, "Model coverage")
        hist = [x for x in t if x["kind"] == "historical"]
        require(len(hist) == 1341, "Historical models")
        for key, r in u.items():
            for m in "RPJ":
                close(r[m], lookup[key][m])
        for route in "DT":
            require(
                sum(x["route"] == route and x["kind"] == "proposal" for x in t) == 660, "LI by LD"
            )
            require(
                sum(x["route"] == route and x["kind"] == "control" for x in t) == 10, "Controls"
            )
        fx = rows(ROOT / "inference" / co / "primary_effects.csv")
        require(len(fx) == 84, "Components")
        for e in fx:
            m = e["metric"]
            close(float(lookup[e["candidate"]][m]) - float(lookup[e["reference"]][m]), e["delta"])
        require(
            rows(ROOT / "inference" / co / "primary.csv") == rows(R / (co + "_claims.csv")),
            "Inference summary",
        )
        counts = rows(ROOT / "tables" / "all_5382_object_counts.csv")
        keyed = {x["system"]: x for x in counts if x["sample"] == co}
        require(set(lookup) == set(keyed), "Object counts")
        for k, r in keyed.items():
            close(
                float(r["mean_nonnegative_delta_J"]) + float(r["mean_nonpositive_delta_J"]),
                float(lookup[k]["J"]) - float(u["Original"]["J"]),
            )
        for k in u:
            for col in ["J_gain_gt2pp", "J_loss_gt2pp", "J_loss_gt5pp", "J_ge95"]:
                close(u[k][col], keyed[k][col])
        a = u["D/A/M07"]
        dominated = {
            x["system_id"] for x in hist if all(float(a[m]) - float(x[m]) > 1e-12 for m in "RPJ")
        }
        require(max(float(x["J"]) for x in hist) < float(a["J"]), "Historical IoU")
    else:
        dominated = set()
    diff = [float(u["D/A/M07"]["d" + m + "_vs_original_pp"]) for m in "RPJ"]
    print(co, n, "matched cars. Changes in pp (R, P, IoU)", *[f"{v:+.3f}" for v in diff])
    return dominated


def main():
    check_manifest()
    study = json.loads((R / "study.json").read_text())
    policies = rows(R / "policies.csv")
    require(len({x["key"] for x in policies}) == len(policies) == 670, "Policy registry")
    require(
        len(rows(R / "conditions.csv")) == 25 and len(rows(R / "claims.csv")) == 10,
        "Study registry",
    )
    dev = rows(R / "development.csv")
    require(
        len({(x["condition"], x["route"], x["key"]) for x in dev}) == len(dev) == 250,
        "Development subset",
    )
    for method, count in [("A/M06", 24), ("A/M07", 4), ("A/M10", 7)]:
        block = [x for x in dev if x["key"] == method and x["route"] == "D"]
        if method == "A/M07":
            require(
                len(block) == 25
                and all(float(x["dJ_pp"]) > 0 and float(x["dR_pp"]) > 0 for x in block),
                "IoU and recall by condition",
            )
        require(
            sum(min(float(x["d" + m + "_pp"]) for m in "RPJ") > 1e-10 for x in block) == count,
            method,
        )
    matches = [check_split(co, study["samples"][co]) for co in ["validation", "test"]]
    if FULL:
        require(len(matches[0] & matches[1]) == 448, "Shared historical comparisons")
        files = rows(ROOT / "table_index.csv")
        require(len(files) == 55 and len({x["file"] for x in files}) == 55, "Table count")
        for spec in files:
            name = (ROOT / spec["file"]).resolve()
            require(name.is_relative_to(ROOT), "Invalid table name")
            require(len(rows(name)) == int(spec["rows"]), spec["file"])

        def diag(index):
            return rows(next((ROOT / "diagnostics").glob(index + "_*.csv")))

        for co, n, missed, recovered, same in [
            ("validation", 1196, 468, 434, 1190),
            ("test", 319, 122, 116, 318),
        ]:
            env = {r["prefix"]: r for r in diag("01") if r["sample"] == co}
            require(n - int(env["32"]["full"]) == missed, "Candidate envelope")
            require(int(env["LI Raw L4"]["H_partial_to_complete"]) == recovered, "Outer recovery")
            li = {
                x["key"]: x
                for x in rows(ROOT / "tables" / "independent_LI_to_LD.csv")
                if x["sample"] == co and x["route"] == "D"
            }
            require(int(li["TreeRank/M07"]["same_as_raw_n"]) == same, "Final box agreement")
            change = 1 - (1 + float(li["A/M07"]["LI_added_area"])) / (
                1 + float(li["TreeRank/M07"]["LI_added_area"])
            )
            require(
                round(100 * change, 2) == (24.61 if co == "validation" else 30.35), "Search area"
            )
        for x in diag("02"):
            close(
                float(x["recovered_in_H_pp"])
                + float(x["recovered_outside_H_pp"])
                - float(x["lost_pp"]),
                x["net_pp"],
            )
        for x in diag("08"):
            close(int(x["pre"]) + int(x["inbound"]) - int(x["outbound"]), x["post"])
        grid = diag("12")
        require(
            len({(x["route"], x["condition"], x["key"]) for x in grid}) == 33500,
            "Development coverage",
        )
        y = diag("27")
        vals = [float(x["minimum_over_27_pp"]) for x in y]
        require(
            len(vals) == 1340
            and [sum(a > h for a in vals) for h in [1e-10, 0.001, 0.01, 0.025, 0.05]]
            == [45, 41, 9, 1, 0],
            "Sensitivity",
        )
        print("55 indexed tables and both 84-component claim sets checked.")
    print("Stored aggregates verified. This check does not rerun detection or fit a model.")


if __name__ == "__main__":
    main()
