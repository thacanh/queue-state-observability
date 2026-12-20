"""Verify and summarize the revision phases from committed workload shards."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision_paths import INPUTS, REPLAYS, REPO


OUT = REPLAYS
TEMP = INPUTS / "temporal_evaluation"
REL = INPUTS / "queue-state-observability/results"
KEYS = ["key", "seed"]
METRICS = ["n", "violations", "violation_rate", "p95_ms", "met_budget"]
SCALED = np.array([100., 1., 100.])
SUMMARY_METRICS = ["violation_rate", "p95_ms", "met_budget"]
CROSSED = {
    "Policy E–O with guard off": ("E-", "O-"),
    "Policy E–O with oracle guard": ("EO", "OO"),
    "Policy E–O with estimated guard": ("EE", "OE"),
    "Guard E–O with oracle policy": ("OE", "OO"),
    "Guard E–O with estimated policy": ("EE", "EO"),
    "Joint EE–OO": ("EE", "OO"),
    "Policy-by-guard interaction": ("EE", "EO", "OE", "OO"),
}
TRAINING = {
    "Estimate FT–oracle FT with guard on": ("estimated_EE", "oracle_EE"),
    "Estimate FT–oracle FT with guard off": ("estimated_E-", "oracle_E-"),
    "Guard on–off, estimate FT": ("estimated_EE", "estimated_E-"),
    "Guard on–off, oracle FT": ("oracle_EE", "oracle_E-"),
    "Training-by-guard interaction": ("estimated_EE", "estimated_E-", "oracle_EE", "oracle_E-"),
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(df, folder, filename):
    path = folder / filename
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def verified(phase):
    folder = OUT / phase
    exec_record = read(folder / "execution.json")
    protocol = read(folder / "protocol.json")
    identifier = protocol.pop("protocol_sha256")
    assert exec_record["status"] == "COMPLETE" and identifier == exec_record["protocol_sha256"] == stable_hash(protocol)
    assert set(exec_record["shards"]) == {key + ".json" for key in protocol["workload_tasks"]}
    for name, hash_ in exec_record["shards"].items():
        path = folder / "shards" / name
        assert sha(path) == hash_
        shard = read(path)
        assert identifier == shard["identity"] and stable_hash(shard["rows"]) == shard["rows_sha256"]
    for name, hash_ in exec_record["output_sha256"].items():
        assert sha(folder / name) == hash_
    df = pd.read_csv(folder / "replays.csv")
    assert len(df) == exec_record["rows_checked"] == sum(map(len, protocol["workload_tasks"].values()))
    assert np.allclose(df.violation_rate, df.violations / df.n, rtol=1e-12)
    assert np.array_equal(df.met_budget, df.violation_rate.le(.005))
    return folder, df


def archives():
    ref = {}
    for bank, bpath, dpath in [
        ("initial", REL / "finetuning_comparison/reference/results/paired.csv",
         REL / "baseline/crossed_observations/factorial_pairs.csv"),
        ("later", TEMP / "B/replays.csv", TEMP / "D/replays.csv"),
    ]:
        b, d = pd.read_csv(bpath), pd.read_csv(dpath)
        if bank == "initial":
            for df in (b, d):
                df["key"] = df.day + "_" + df.reconstruction_seed.astype(str)
            b["training"] = b.policy_training.replace("estimated_fine_tuning", "estimated")
            b["view"] = np.where(b.guard, "EE", "E-")
            d["view"] = d.policy_obs + d.guard_obs
        else:
            b["training"] = b.arm.str.split("_").str[0]
            b["view"] = np.where(b.arm.str.endswith("_on"), "EE", "E-")
            d["view"] = d.arm
        d["training"] = "oracle"
        ref[bank] = b, d
    return ref


def contrast(frame, definitions, arm_label, keys=("key", "seed")):
    out = []
    source = frame[["day", *keys]].drop_duplicates().set_index(list(keys)).day
    pivot = frame.pivot(index=list(keys), columns=arm_label, values=SUMMARY_METRICS).astype(float)
    for label, arms in definitions.items():
        assert all((metric, arm) in pivot for metric, arm in product(SUMMARY_METRICS, arms))
        row = pd.DataFrame({"day": source}, index=pivot.index)
        row["contrast"] = label
        for metric, scale in zip(SUMMARY_METRICS, SCALED):
            a, b = pivot[metric, arms[0]], pivot[metric, arms[1]]
            delta = a - b
            if len(arms) == 4:
                delta -= pivot[metric, arms[2]] - pivot[metric, arms[3]]
            else:
                row[f"{metric}_reference"] = b * scale
                row[f"{metric}_candidate"] = a * scale
            row[f"{metric}_delta"] = delta * scale
        assert row[[f"{m}_delta" for m in SUMMARY_METRICS]].notna().all().all()
        out.append(row.reset_index())
    return pd.concat(out, ignore_index=True)


def descriptive_ci(frame, n=4000):
    """Joint reconstruction resampling across sampled seeds, conditional on source days."""
    if frame.day.nunique() < 2 or not frame.key.str.startswith("d").all():
        return {}
    matrix = frame.pivot(index=["day", "key"], columns="seed",
                         values=[m + "_delta" for m in SUMMARY_METRICS])
    if matrix.isna().any().any():
        return {}
    blocks = [group.to_numpy().reshape(len(group), 3, frame.seed.nunique()).transpose(0, 2, 1)
              for _, group in matrix.groupby(level=0)]
    rng = np.random.default_rng(20261217)
    day_draws = rng.integers(len(blocks), size=(n, len(blocks)))
    seed_draws = rng.integers(blocks[0].shape[1], size=(n, blocks[0].shape[1]))
    numer = np.zeros((n, 3))
    denom = np.zeros(n)
    for column in range(len(blocks)):
        for d, block in enumerate(blocks):
            keep = np.flatnonzero(day_draws[:, column] == d)
            reconstruction = rng.integers(len(block), size=(len(keep), len(block)))
            sampled = block[reconstruction[:, :, None], seed_draws[keep, None, :]]
            numer[keep] += sampled.sum(axis=(1, 2))
            denom[keep] += sampled.shape[1] * sampled.shape[2]
    cuts = np.quantile(numer / denom[:, None], [.025, .975], axis=0)
    return {f"{m}_delta_p{suffix}": value for m, (lower, upper) in zip(SUMMARY_METRICS, cuts.T)
            for suffix, value in (("025", lower), ("975", upper))}


def summaries(paired, folder, name):
    save(paired, folder, name + "_pairs.csv")
    records = []
    for contrast_keys, group in paired.groupby(["bank", "setting", "contrast"]):
        for day, rows in [("all", group), *group.groupby("day")]:
            out = dict(zip(("bank", "setting", "contrast"), contrast_keys)) | {
                "day": day, "pairs": len(rows), "source_days": rows.day.nunique(), "seeds": rows.seed.nunique()}
            for metric in SUMMARY_METRICS:
                d = rows[metric + "_delta"]
                out.update({metric + "_delta": d.mean(), metric + "_sd_across_seed": d.groupby(rows.seed).mean().std(),
                            metric + "_negative_pairs": int((d < 0).sum()), metric + "_positive_pairs": int((d > 0).sum())})
                if metric + "_reference" in rows and rows[metric + "_reference"].notna().all():
                    a, b = rows[metric + "_candidate"], rows[metric + "_reference"]
                    out.update({metric + "_candidate": a.mean(), metric + "_reference": b.mean()})
                    if metric == "met_budget":
                        out.update(reference_passes=int(b.sum() / 100), candidate_passes=int(a.sum() / 100),
                                   fail_to_pass=int((d > 0).sum()), pass_to_fail=int((d < 0).sum()))
                    else:
                        out[metric + "_relative_pct"] = 100 * (a.mean() / b.mean() - 1) if b.mean() else np.nan
            if day == "all":
                out.update(descriptive_ci(rows))
            records.append(out)
    save(pd.DataFrame(records), folder, name + "_summary.csv")


def analysis_j2(folder, new, old):
    assert len(new) == 175
    parts = []
    for bank, (b, _) in old.items():
        candidate = new[new.bank.eq(bank) & new.training.eq("estimated")]
        anchor = b[b.training.eq("estimated") & b.key.isin(candidate.key)]
        assert len(anchor) == 2 * len(candidate)
        for view, sub in anchor.groupby("view"):
            merged = candidate.merge(sub, on=KEYS, validate="one_to_one")
            assert np.array_equal(merged.parent_trace_sha256, merged.trace_sha256)
            assert np.array_equal(merged.model_sha256_x, merged.model_sha256_y)
        pooled = pd.concat([candidate, anchor], ignore_index=True)
        parts.append(contrast(pooled, {"Guard E–O with estimate FT": ("EE", "EO"),
                                       "Oracle guard on–off with estimate FT": ("EO", "E-"),
                                       "Estimated guard on–off with estimate FT": ("EE", "E-")}, "view"
                              ).assign(bank=bank, setting="estimated policy"))
    summaries(pd.concat(parts, ignore_index=True), folder, "estimated_guard_contrasts")

    details = pd.read_csv(folder / "route_details.csv")
    replays = new[new.training.eq("oracle")]
    assert len(replays) == 50
    integrity = details.groupby(["key", "seed", "view"])[["routed", "misses"]].sum().reset_index()
    integrity = integrity.merge(replays, on=["key", "seed", "view"], validate="one_to_one")
    assert np.array_equal(integrity.routed, integrity.n)
    assert np.array_equal(integrity.misses, integrity.violations)
    route = details.groupby(["key", "seed", "view", "server"], as_index=False)[
        ["routed", "misses", "demand_s"]].sum()
    route["routing_share"] = route.routed / route.groupby(["key", "seed", "view"]).routed.transform("sum")
    save(route, folder, "d13_routing_by_server.csv")
    fn = details.groupby(["key", "seed", "view", "function_index"], as_index=False)[["routed", "misses"]].sum()
    pair = fn[fn.view.eq("E-")].merge(fn[fn.view.eq("O-")], on=["key", "seed", "function_index"],
                                     suffixes=("_estimated", "_oracle"), validate="one_to_one")
    assert np.array_equal(pair.routed_estimated, pair.routed_oracle)
    pair["delta_misses"] = pair.misses_estimated - pair.misses_oracle
    save(pair, folder, "d13_paired_function_misses.csv")
    totals = pair.groupby("function_index", as_index=False).agg(
        requests=("routed_oracle", "sum"), misses_oracle=("misses_oracle", "sum"),
        misses_estimated=("misses_estimated", "sum"), delta_misses=("delta_misses", "sum"))
    functions = np.asarray(read(REPO / "configs" / "revision" / "function_order.json"))
    totals["function_id"] = functions[totals.function_index.to_numpy()]
    totals["delta_pp_within_function"] = 100 * totals.delta_misses / totals.requests
    save(totals.sort_values("delta_misses"), folder, "d13_function_summary.csv")


def alteration_views(phase, folder, new, old):
    transformation = "corrected" if phase == "J1" else "wider bounded demand"
    parts, dispersions = [], []
    for bank, (b, d) in old.items():
        candidate = new[new.bank.eq(bank)]
        for kind, archive, mapping in [("fine-tuning", b, TRAINING), ("crossed", d, CROSSED)]:
            subset = archive[archive.key.isin(candidate.key) & archive.seed.isin(candidate.seed)].copy()
            changed = subset.merge(candidate, on=[*KEYS, "training", "view"], validate="one_to_one",
                                   suffixes=("_old", "_new"))
            assert np.array_equal(changed.trace_sha256, changed.parent_trace_sha256)
            assert np.array_equal(changed.model_sha256_old, changed.model_sha256_new)
            expected_changes = len(subset)
            if kind == "crossed" and phase == "J1":
                expected_changes -= subset.view.isin(["OO", "O-"]).sum()
            assert len(changed) == expected_changes
            treatment = subset.merge(candidate[["key", "seed", "training", "view", *SUMMARY_METRICS]],
                                     how="left", on=["key", "seed", "training", "view"], validate="one_to_one",
                                     suffixes=("", "_new"))
            for m in SUMMARY_METRICS:
                replacement = treatment.pop(m + "_new")
                treatment[m] = replacement.where(replacement.notna(), treatment[m])
            for setting, frame in [("archived", subset), (transformation, treatment)]:
                if kind == "fine-tuning":
                    frame = frame.assign(config=frame.training + "_" + frame.view)
                else:
                    frame = frame.assign(config=frame.view)
                parts.append(contrast(frame, mapping, "config").assign(bank=bank, setting=f"{kind} {setting}"))
            for config, pair in changed.groupby(["training", "view"]):
                comp = pd.concat([pair[["day_old", *KEYS, *[m + suffix for m in SUMMARY_METRICS]]].rename(
                    columns={"day_old": "day", **{m + suffix: m for m in SUMMARY_METRICS}}).assign(config=state)
                                  for suffix, state in (("_old", "archived"), ("_new", "modified"))])
                dispersions.append(contrast(comp, {f"{config[0]} {config[1]}": ("modified", "archived")}, "config"
                                            ).assign(bank=bank, setting=f"{kind} {transformation} vs archive"))
    summaries(pd.concat(parts, ignore_index=True), folder, "observability_and_training")
    summaries(pd.concat(dispersions, ignore_index=True), folder, "intervention_by_arm")
    if phase == "J3":
        fields = [c for c in new if c.startswith(("base_", "new_", "eligible_", "changed_", "variant_"))]
        workload = new[["key", "day", "n", *fields]].drop_duplicates()
        assert len(workload) == 10 and workload.changed_request_count.gt(0).all()
        save(workload, folder, "demand_perturbation_by_trace.csv")


def analysis_j4(folder, new):
    reserved = pd.read_csv(TEMP / "transfer/replays.csv")
    historical = pd.read_csv(REL / "finetuning_comparison/results/transfer_paired.csv")
    heuristic = pd.read_csv(REL / "baseline/guard_evaluation/external/paired_2021.csv")
    reserved[["training", "flag"]] = reserved.arm.str.split("_", expand=True)
    reserved["view"] = np.where(reserved.flag.eq("on"), "EE", "E-")
    historical["view"] = np.where(historical.guard, "EE", "E-")
    historical["key"] = historical.day.map(lambda day: f"elapsed{day:02d}")
    heur = heuristic[heuristic.seed.eq(-1) & heuristic.observation.eq("estimated")].copy()
    heur["training"], heur["view"] = heur.method, np.where(
        heur.method.str.endswith("+Guard") | heur.method.eq("RiskOnly"), "EE", "E-")
    heur["key"] = heur.day.map(lambda day: f"elapsed{day:02d}")
    references = pd.concat([historical, reserved, heur, new[new.load.eq("load60")]])
    unscaled = new[new.load.eq("natural")]
    identity = ["key", "seed", "training", "view"]
    check = references.merge(unscaled, on=identity, validate="one_to_one")
    assert len(check) == 189
    assert np.array_equal(check.n_x, check.n_y)
    assert check.loc[check.seed.ge(0), "model_sha256_x"].equals(check.loc[check.seed.ge(0), "model_sha256_y"])
    trace_manifest = read(OUT / "2021_inputs/manifest.json")["workloads"]
    for row in check.itertuples():
        assert row.trace_sha256_x == trace_manifest[row.key]["archived_trace_sha256"]
        assert row.trace_sha256_y == trace_manifest[row.key]["natural_trace_sha256"]
    both = pd.concat([references.assign(load="load60"), unscaled])
    both["configuration"] = both.training + "_" + both.view
    descriptive = both.groupby(["day", "load", "configuration"], as_index=False).agg(
        n=("n", "first"), replays=("seed", "size"), miss_rate=("violation_rate", "mean"),
        mean_workload_p95_ms=("p95_ms", "mean"), passes=("met_budget", "sum"))
    save(descriptive, folder, "transfer_all_windows_by_arm.csv")
    parts = [contrast(g, TRAINING, "configuration").assign(bank="transfer", setting=load)
             for load, g in both[both.seed.ge(0)].groupby("load")]
    for config, group in both.groupby("configuration"):
        parts.append(contrast(group, {config: ("natural", "load60")}, "load").assign(
            bank="transfer", setting="change in arrival placement"))
    summaries(pd.concat(parts, ignore_index=True), folder, "natural_transfer")


def analysis_j5(folder, new):
    assert len(new) == 14 and new.groupby("day").size().eq(2).all()
    winner = new.sort_values(["violation_rate", "p95_ms", "training"]).drop_duplicates("day").sort_values("day")
    verdict = np.where(winner.pooled_floor > .005, "ruled out by necessary bound",
                      np.where(winner.violation_rate <= .005, "feasible in same model by exhibited schedule", "undecided"))
    save(winner.assign(feasibility_at_budget=verdict), folder, "feasibility_brackets.csv")

    ext = pd.read_csv(REL / "baseline/guard_evaluation/external/paired_2021.csv")
    original = pd.read_csv(REL / "finetuning_comparison/results/transfer_paired.csv")
    reserved = pd.read_csv(TEMP / "transfer/replays.csv")
    j4 = pd.read_csv(OUT / "J4/replays.csv").query("load == 'load60'").copy()
    columns = ["day", "trace_sha256", "seed", "n", "violations", "violation_rate", "candidate", "source"]
    candidates = pd.concat([
        ext.assign(candidate=ext.observation + ":" + ext.method, source="archived baseline")[columns],
        original.assign(candidate=original.training + ":guard=" + original.guard.astype(str),
                        source="archived fine-tuning")[columns],
        reserved.assign(candidate=reserved.arm, source="archived reserved transfer")[columns],
        j4.assign(candidate=j4.training, source="new reserved heuristic")[columns],
        new.assign(candidate=new.training, source="new clairvoyant schedule")[columns],
    ], ignore_index=True)
    windows = read(OUT / "2021_inputs/manifest.json")["workloads"]
    for row in candidates.itertuples():
        trace = windows[f"elapsed{row.day:02d}"]
        assert row.trace_sha256 == trace["archived_trace_sha256"] and row.n == trace["n"]
    assert np.allclose(candidates.violation_rate, candidates.violations / candidates.n, rtol=1e-12)
    best = candidates.sort_values(["day", "violations", "source", "candidate", "seed"]).drop_duplicates("day")
    best = best.rename(columns={"violation_rate": "best_witness_miss_rate"}).merge(
        winner[["day", "pooled_floor", "intrinsic_floor", "violation_rate"]].rename(
            columns={"violation_rate": "best_clairvoyant_miss_rate"}), on="day", validate="one_to_one")
    assert best.best_witness_miss_rate.ge(best.pooled_floor - 1e-12).all()
    assert best.best_witness_miss_rate.le(best.best_clairvoyant_miss_rate + 1e-12).all()
    best["feasibility_at_budget"] = np.where(best.pooled_floor > .005, "ruled out by necessary bound",
        np.where(best.best_witness_miss_rate <= .005, "feasible in same model by exhibited schedule", "undecided"))
    save(best, folder, "strongest_observed_brackets.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phases", nargs="+", choices=["J1", "J2", "J3", "J4", "J5"])
    args = p.parse_args()
    old = archives()
    for phase in args.phases:
        folder, data = verified(phase)
        if phase == "J2":
            analysis_j2(folder, data, old)
        elif phase in ("J1", "J3"):
            alteration_views(phase, folder, data, old)
        elif phase == "J4":
            analysis_j4(folder, data)
        else:
            analysis_j5(folder, data)
        hashes = {path.name: sha(path) for path in sorted(folder.glob("*.csv"))}
        write_to = folder / "analysis_manifest.json"
        write_to.write_text(json.dumps({"analysis_sha256": sha(Path(__file__)),
                                         "execution_sha256": sha(folder / "execution.json"),
                                         "csv_sha256": hashes}, indent=2) + "\n", encoding="utf-8")
        print(phase, "verified and analyzed", flush=True)


if __name__ == "__main__":
    main()
