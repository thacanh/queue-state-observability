"""Independently verify the completed guard phases and summarize the paired data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision_paths import GUARD_RUNS, GUARD_ANALYSIS, REPLAYS, REPO


HERE = REPO / "configs" / "revision"
RUNS = GUARD_RUNS
OUT = GUARD_ANALYSIS
METRICS = ("miss_delta_pp", "p95_delta_ms", "brier_delta")


def override_count(row):
    if "overrides" in row:
        return row["overrides"]
    estimated_count = row["override_rate"] * row["n"]
    count = round(estimated_count)
    assert abs(estimated_count - count) < 1e-8
    return count


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def verify(phase, planned):
    folder = RUNS / phase
    protocol = read(folder / "protocol.json")
    protocol_id = protocol.pop("protocol_sha256")
    assert protocol == planned, phase
    assert protocol_id == identity(protocol)
    execution, supervisor = (read(folder / (name + ".json")) for name in ("execution", "supervisor"))
    assert execution["status"] == supervisor["status"] == "COMPLETE", phase
    assert supervisor["wall_s"] <= supervisor["budget_s"] + 1
    assert execution["protocol_sha256"] == protocol_id
    for name, hash_ in execution["outputs"].items():
        assert digest(folder / name) == hash_, name
    rows = []
    for key, cases in protocol["tasks"].items():
        shard = read(folder / "shards" / (key + ".json"))
        assert shard["protocol_sha256"] == protocol_id
        assert shard["rows_sha256"] == identity(shard["rows"])
        assert cases == [[r["load"], r["training"], r["seed"], r["treatment"]] for r in shard["rows"]]
        for row in shard["rows"]:
            assert row["key"] == key
            assert row["trace_sha256"] == protocol["traces"][key][row["load"]]
            assert row["model_sha256"] == protocol["checkpoints"][f'{row["training"]}/{row["seed"]}']
            assert row["met_budget"] == (row["violations"] / row["n"] <= .005)
            assert abs(row["violation_rate"] - row["violations"] / row["n"]) < 1e-12
            assert 0 <= row["fallback_lookups"] <= row["active_wait_lookups"]
            assert sum(r["misses"] for r in row["route_by_function_server"]) == row["violations"]
            assert sum(r["routed"] for r in row["route_by_function_server"]) == row["n"]
            assert sum(r[0] for r in row["reliability"]) == row["n"]
            for reference in ("default", "off"):
                ref = row[reference]
                assert (row["trace_sha256"], row["model_sha256"], row["n"]) == (
                    ref["trace_sha256"], ref["model_sha256"], ref["n"]
                )
            if row["treatment"] in ("baseline_witness", "snapshot"):
                for name in ("n", "violations", "met_budget", "p95_ms"):
                    assert np.isclose(row[name], row["default"][name], rtol=0., atol=1e-6), name
                assert override_count(row) == override_count(row["default"])
            rows.append(row)
    assert execution["executions"] == len(rows) == protocol["executions"]
    return rows, {
        "protocol_sha256": protocol_id, "rows": len(rows),
        "supervisor_wall_s": supervisor["wall_s"], "worker_wall_s": execution["wall_s"],
        "cpu_s": execution["cpu_s"], "peak_rss_bytes": execution["peak_rss_bytes"],
        "witnesses": sum(r["treatment"] in ("baseline_witness", "snapshot") for r in rows),
    }


def contrasts(rows):
    items = {(r["key"], r["load"], r["training"], r["seed"], r["treatment"]): r for r in rows}
    result = []
    for case, treatment in items.items():
        if treatment["treatment"] in ("baseline_witness", "snapshot"):
            continue
        comparisons = {"default": treatment["default"], "off": treatment["off"]}
        if treatment["treatment"] == "integrated":
            comparisons["sampled_mean"] = items[(*case[:-1], "sampled_mean")]
        for name, reference in comparisons.items():
            result.append({
                **{col: treatment[col] for col in ("key", "day", "load", "training", "seed", "treatment")},
                "reference": name,
                "miss_delta_pp": 100 * (treatment["violation_rate"] - reference["violation_rate"]),
                "p95_delta_ms": treatment["p95_ms"] - reference["p95_ms"],
                "brier_delta": treatment["brier"] - reference["brier"],
                "passes_variant": treatment["met_budget"],
                "passes_reference": reference["met_budget"],
                "fail_to_pass": not reference["met_budget"] and treatment["met_budget"],
                "pass_to_fail": reference["met_budget"] and not treatment["met_budget"],
                "candidate_vetoes": treatment["candidate_overrides_vetoed"],
                "overrides_variant": treatment["overrides"], "overrides_reference": override_count(reference),
                "fallback_lookups": treatment["fallback_lookups"], "active_wait_lookups": treatment["active_wait_lookups"],
            })
    return pd.DataFrame(result)


def fixed_day_intervals(frame):
    """Resample workload and seed labels within the locked observed day bank."""
    rng = np.random.default_rng(63577)
    seeds = sorted(frame.seed.unique())
    data = frame.pivot(index=["day", "key"], columns="seed", values=list(METRICS))
    assert not data.isna().any().any()
    assert data.shape[0] == 2 * frame.day.nunique()
    samples = np.zeros((4000, len(METRICS)))
    sampled_seed = rng.integers(0, len(seeds), (4000, len(seeds)))
    for _, day in data.groupby(level="day"):
        vals = np.stack([day[key][seeds].to_numpy() for key in METRICS], axis=-1)
        sampled_rows = rng.integers(0, 2, (4000, 2))
        samples += vals[sampled_rows[:, :, None], sampled_seed[:, None, :]].mean(axis=(1, 2))
    samples /= frame.day.nunique()
    quantiles = np.quantile(samples, [.025, .975], axis=0)
    return {f"{key}_{side}": float(quantiles[i, k])
            for k, key in enumerate(METRICS) for i, side in enumerate(("lo", "hi"))}


def summarize(frame, grouping, intervals):
    result = []
    for name, chunk in frame.groupby(grouping):
        fields = dict(zip(grouping, name))
        fields["pairs"] = len(chunk)
        for col in METRICS:
            fields[col] = float(chunk[col].mean())
            fields[f"{col}_lower_count"] = int((chunk[col] < 0).sum())
            fields[f"{col}_higher_count"] = int((chunk[col] > 0).sum())
        for col in ("passes_variant", "passes_reference", "fail_to_pass", "pass_to_fail", "candidate_vetoes",
                    "overrides_variant", "overrides_reference", "fallback_lookups", "active_wait_lookups"):
            fields[col] = int(chunk[col].sum())
        if intervals:
            fields.update(fixed_day_intervals(chunk))
        result.append(fields)
    return pd.DataFrame(result)


def transfer_bounds():
    capped = pd.read_csv(RUNS / "cap" / "replays.csv").query("treatment == 'size_cap' and load == 'load60'")
    witnesses = capped.sort_values(["violation_rate", "day", "seed", "training"]).drop_duplicates("day")
    prior = pd.read_csv(REPLAYS / "J5" / "strongest_observed_brackets.csv").sort_values("day")
    brackets = prior.merge(
        witnesses[["day", "violation_rate", "seed", "training", "trace_sha256", "n"]],
        on=["day", "trace_sha256", "n"], validate="one_to_one",
    ).rename(columns={
        "violation_rate": "best_capped_miss_rate",
        "seed_x": "original_seed",
        "seed_y": "cap_seed",
    })
    brackets["updated_upper_bound"] = brackets[["best_witness_miss_rate", "best_capped_miss_rate"]].min(axis=1)
    assert len(brackets) == 7 and brackets.updated_upper_bound.ge(brackets.pooled_floor - 1e-12).all()
    return brackets


def main():
    planned = read(HERE / "candidate_protocols.json")["plans"]
    OUT.mkdir(exist_ok=True)
    runtime, snapshots, executed = {}, [], {}
    for phase in planned:
        if not (RUNS / phase / "supervisor.json").exists():
            continue
        rows, info = verify(phase, planned[phase])
        executed[phase] = rows
        runtime[phase] = info
        frame = contrasts(rows)
        frame.to_csv(OUT / (phase + "_paired.csv"), index=False)
        for r in rows:
            if "matched_snapshot_brier" in r:
                ref = r["matched_snapshot_brier"]
                assert abs(ref["default"] - r["brier"]) < 1e-12
                snapshots.append({"key": r["key"], "seed": r["seed"], "requests": r["n"], **ref,
                                  "integrated_minus_plugin": ref["integrated"] - ref["sampled_mean"]})
        if phase in ("cdf", "uncertainty"):
            frame["bank"] = np.where(frame.day.isin(["d08", "d09"]), "original", "later")
        else:
            frame["bank"] = "2021" if phase == "cap" else "pilot"
        group = ["bank", "load", "training", "treatment", "reference"]
        summarize(frame, group, phase in ("cdf", "uncertainty")).to_csv(OUT / (phase + "_summary.csv"), index=False)
        summarize(frame, ["day", *group], False).to_csv(OUT / (phase + "_day_summary.csv"), index=False)
    if {"uncertainty-probe", "uncertainty"} <= executed.keys():
        full = {(r["key"], r["seed"], r["training"], r["treatment"]): r for r in executed["uncertainty"]}
        repeated = 0
        for r in executed["uncertainty-probe"]:
            if r["treatment"] == "snapshot":
                continue
            match = full[r["key"], r["seed"], r["training"], r["treatment"]]
            assert {k: v for k, v in r.items() if k != "seconds_in_replay_and_summary"} == {
                k: v for k, v in match.items() if k != "seconds_in_replay_and_summary"
            }
            repeated += 1
        assert repeated == 4
        runtime["uncertainty"]["matching_pilot_repetitions"] = repeated
    if "cap" in executed:
        transfer_bounds().to_csv(OUT / "transfer_bounds_after_cap.csv", index=False)
    if snapshots:
        pd.DataFrame(snapshots).to_csv(OUT / "fixed_route_brier.csv", index=False)
    (OUT / "runtime_verified.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(runtime, indent=2))


if __name__ == "__main__":
    main()
