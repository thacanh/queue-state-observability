"""Verify paired records and rebuild the two supplementary diagnostics."""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[2] / "results/revision/archive_summaries"


def rows(filename):
    with (base / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[k] for k in ("bank", "contrast", "metric"))


def match(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-12), (a, b)


def signs(folder):
    day_records = collections.defaultdict(dict)
    day_seed = collections.defaultdict(list)
    for x in rows("contrasts_by_day_seed.csv"):
        day_seed[key(x), x["day"]].append(x)
    for x in rows("contrasts_by_day.csv"):
        block = day_seed[key(x), x["day"]]
        assert len({b["seed"] for b in block}) == len(block) == 5
        count = sum(int(b["pairs"]) for b in block)
        match(count, x["pairs"])
        diff = math.fsum(float(b["delta"]) * int(b["pairs"]) for b in block) / count
        match(diff, x["delta"])
        assert x["day"] not in day_records[key(x)]
        day_records[key(x)][x["day"]] = (diff, count)
    result = []
    for x in rows("contrasts_summary.csv"):
        block = day_records[key(x)]
        days = sorted(block)
        n = len(block)
        assert n == int(x["source_groups"]) and n in [2, 3]
        d = [block[day][0] for day in days]
        theta = math.fsum(d) / n
        match(theta, x["equal_day_delta"])
        match(
            math.fsum(diff * c for diff, c in block.values()) / int(x["pairs"]),
            x["delta"],
        )
        extreme = sum(
            abs(math.fsum(v * s for v, s in zip(d, signs))) >= abs(math.fsum(d)) - 1e-12
            for signs in itertools.product([-1, 1], repeat=n)
        )
        pv = extreme / 2**n
        match(pv, x["day_sign_flip_p_descriptive"])
        result.append(
            dict(
                bank=x["bank"],
                contrast=x["contrast"],
                metric=x["metric"],
                unit=x["unit"],
                day_deltas=" | ".join(f"{day} {block[day][0]:+.8f}" for day in days),
                days=n,
                pairs=x["pairs"],
                replay_weighted=x["delta"],
                equal_day=theta,
                extreme=extreme,
                patterns=2**n,
                p_two_sided_conditional=pv,
            )
        )
    assert len(set(map(key, result))) == len(result) == len(day_records)

    with (folder / "paired_check.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def summarize(run, folder):
    read = lambda path: json.loads(path.read_text())
    fingerprint = lambda obj: hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    plan = read(run / "protocol.json")
    token = plan.pop("protocol_sha256")
    assert fingerprint(plan) == token
    for file, h in read(run / "execution.json")["outputs"].items():
        assert hashlib.sha256((run / file).read_bytes()).hexdigest() == h
    items = []
    seen = set()
    for key, tasks in plan["tasks"].items():
        block = read(run / "shards" / (key + ".json"))
        assert (
            block["protocol_sha256"] == token
            and fingerprint(block["rows"]) == block["rows_sha256"]
        )
        assert len(tasks) == len(block["rows"])
        for r, task in zip(block["rows"], tasks):
            t = r["training"]
            seed = r["seed"]
            a = r["default"]
            assert [r[k] for k in ("load", "training", "seed", "treatment")] == task
            assert (
                r["key"] == key
                and a["model_sha256"]
                == r["model_sha256"]
                == plan["checkpoints"][f"{t}/{seed}"]
            )
            assert (
                r["trace_sha256"] == a["trace_sha256"] == plan["traces"][key]["load60"]
            )
            assert (
                a["n"] == r["n"]
                and sum(s["routed"] for s in r["route_by_function_server"]) == r["n"]
            )
            assert (
                sum(s["misses"] for s in r["route_by_function_server"])
                == r["violations"]
            )
            for row in (r, a):
                assert abs(row["violations"] / row["n"] - row["violation_rate"]) < 1e-12
                assert row["met_budget"] == (row["violation_rate"] <= 0.005)
            if r["treatment"] == "baseline_witness":
                for k, v in a.items():
                    if isinstance(v, (int, float)):
                        assert abs(v - r[k]) < 1e-6, (k, v, r[k])
                seen.add(key)
                continue
            rec = dict(
                key=key,
                day=key[:3],
                bank="Original" if key[:3] in ["d08", "d09"] else "Later",
                training=t,
                seed=seed,
                lookups=r["active_wait_lookups"],
                fallback=r["fallback_lookups"],
            )
            for k in [
                "n",
                "violations",
                "violation_rate",
                "met_budget",
                "wait_MAE_ms",
                "wait_bias_ms",
                "p95_ms",
                "brier",
                "override_rate",
            ]:
                rec["full_" + k] = a[k]
                rec["small_" + k] = r[k]
            rec.update(
                miss_pp=100 * (r["violation_rate"] - a["violation_rate"]),
                P95=r["p95_ms"] - a["p95_ms"],
                MAE=r["wait_MAE_ms"] - a["wait_MAE_ms"],
                gain=int(r["met_budget"] and not a["met_budget"]),
                loss=int(a["met_budget"] and not r["met_budget"]),
            )
            items.append(rec)
    data = pd.DataFrame(items)
    assert (
        len(seen) == 2
        and len(data) == 40
        and not data.duplicated(["key", "training", "seed"]).any()
    )
    other = pd.read_csv(run / "paired.csv").query('reference=="default"')
    merged = data.merge(other, on=["key", "training", "seed"], validate="1:1")
    assert len(merged) == 40 and np.allclose(
        merged.miss_pp, merged.miss_delta_pp, atol=1e-11
    )
    data.to_csv(folder / "matched.csv", index=False)
    for col in ["bank", "day"]:
        agg = []
        for (label, training), f in data.groupby([col, "training"], sort=False):
            agg.append(
                dict(
                    group=label,
                    training=training,
                    n=len(f),
                    miss_pp=f.miss_pp.mean(),
                    P95=f.P95.mean(),
                    MAE=f.MAE.mean(),
                    maeFull=f.full_wait_MAE_ms.mean(),
                    maeSmall=f.small_wait_MAE_ms.mean(),
                    baseline=f.full_met_budget.sum(),
                    passes=f.small_met_budget.sum(),
                    gain=f.gain.sum(),
                    loss=f.loss.sum(),
                    fallback=f.fallback.sum(),
                    queries=f.lookups.sum(),
                    pct=100 * f.fallback.sum() / f.lookups.sum(),
                )
            )
        out = pd.DataFrame(agg)
        print(out.round(6).to_string(index=False))
        out.to_csv(folder / (col + ".csv"), index=False)
    print("witnesses", seen)
    print(data.groupby("bank")[["fallback", "lookups"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=base.parent / "estimator/runs")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires enabled assertions")
    args.output.mkdir(parents=True, exist_ok=False)
    signs(args.output)
    summarize(args.runs, args.output)
