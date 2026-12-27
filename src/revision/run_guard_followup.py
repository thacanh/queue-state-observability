"""Prepare or execute one named, frozen CPU-only guard comparison."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import os
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
import run_replays as core
from revision_paths import GUARD_RUNS

import numpy as np
import pandas as pd
import psutil
from numba import typeof
from threadpoolctl import threadpool_limits

from guard_kernel import (
    build_kernel, size_cap, smaller_cdf, CAP_QUANTILE, CDF_LIMIT, CDF_SEED,
    DEFAULT, SIZE_CAP, CDF_ONLY, DRAW_COUNT, SAMPLED_MEAN, INTEGRATED, SNAPSHOT,
)
from revision_inputs import DAYS, STAGED, hash_arrays
from replay_io import BINS, results


OUT = GUARD_RUNS
TRAINING = ("oracle", "estimated")
SUBSET = ("d08_10675309", "d08_10675319", "d09_10675310", "d09_10675311",
          "d12_r00", "d12_r01", "d13_r00", "d13_r01", "d14_r00", "d14_r01")
PROBE = ("d08_10675309", "d12_r00")
VARIANTS = {
    "estimator_512": DEFAULT, "baseline_witness": DEFAULT, "size_cap": SIZE_CAP, "cdf_512": CDF_ONLY,
    "sampled_mean": SAMPLED_MEAN, "integrated": INTEGRATED, "snapshot": SNAPSHOT,
}
BUDGET_LIMIT = {"estimator": 240, "cap": 180, "cdf": 240, "uncertainty-probe": 240, "uncertainty": 1500}
RAM_LIMIT = 4_000_000_000


def cases(phase):
    if phase == "estimator":
        for key, tasks in cases("cdf"):
            yield key, [(load, mode, seed, "estimator_512" if arm == "cdf_512" else arm)
                        for load, mode, seed, arm in tasks]
    elif phase == "cap":
        for day in DAYS:
            key = f"elapsed{day:02d}"
            runs = list(product(("natural", "load60"), TRAINING, range(42, 47), ("size_cap",)))
            if day in (7, 8):
                runs += [(timing, "estimated", 42, "baseline_witness") for timing in ("natural", "load60")]
            yield key, runs
    elif phase == "uncertainty-probe":
        for key in PROBE:
            yield key, [("load60", "estimated", 42, name) for name in ("snapshot", "sampled_mean", "integrated")]
    else:
        names = ("cdf_512",) if phase == "cdf" else ("sampled_mean", "integrated")
        for key in SUBSET:
            runs = list(product(("load60",), TRAINING, (42, 43), names))
            if phase == "cdf" and key in PROBE:
                runs.append(("load60", "estimated", 42, "baseline_witness"))
            yield key, runs


def archived_transfer():
    raw = core.ROOT / "ieee_access_resubmission_review/replays/J4/replays.csv"
    original = core.REL / "finetuning_comparison/results/transfer_paired.csv"
    reserved = core.TEMP / "transfer/replays.csv"
    natural, known, held = (pd.read_csv(path) for path in (raw, original, reserved))
    known["key"] = known.day.map(lambda day: f"elapsed{day:02d}")
    known["view"] = np.where(known.guard, "EE", "E-")
    held[["training", "flag"]] = held.arm.str.split("_", expand=True)
    held["view"] = np.where(held.flag.eq("on"), "EE", "E-")
    ref = pd.concat([natural.query("load == 'natural' and seed >= 0"), known.assign(load="load60"), held.assign(load="load60")])
    fields = core.METRICS + ("trace_sha256", "model_sha256")
    return core.ref_map(ref, ["key", "load", "training", "seed", "view"], fields), (raw, original, reserved)


class Setup:
    def __init__(self, phase):
        self.phase = phase
        self.tasks = dict(cases(phase))
        self.source = core.Inputs2019()
        self.inputs_2021 = phase == "cap"
        if self.inputs_2021:
            self.transfer_manifest = core.load(STAGED / "manifest.json")
            path = STAGED / "prefix_bank.npz"
            assert core.digest(path) == self.transfer_manifest["files"][path.name]
            with np.load(path, allow_pickle=False) as data:
                self.bank = tuple(data[k] for k in ("bank", "offsets", "prefix", "means"))
            self.archive, self.reference_paths = archived_transfer()
        else:
            path = self.source.bankfile
            self.bank = self.source.bank
            self.reference_paths = tuple(self.source.refpaths.values())
            assert all(key in self.source.crossed_keys[self.source.bank_label(key)] for key in self.tasks)
        self.bank_path = path
        self.bank_sha256 = core.digest(path)
        bank, offsets, _, means = self.bank
        self.scores, self.limit = size_cap(bank, offsets)
        self.cdf = smaller_cdf(bank, offsets) if phase == "cdf" else (bank, offsets)
        if phase == "estimator":
            sample, ends = smaller_cdf(bank, offsets)
            if not np.all(np.diff(ends) == CDF_LIMIT):
                raise ValueError("Insufficient history for the fixed-size estimator")
            prefix = np.r_[0., np.cumsum(sample, dtype=np.float64)]
            means = np.array([sample[i:j].mean() for i, j in zip(ends, ends[1:])])
            self.estimator = sample, ends, prefix, means
        self.variances = np.array([np.var(bank[left:right]) for left, right in zip(offsets[:-1], offsets[1:])])
        assert np.isfinite(means).all() and np.isfinite(self.variances).all()
        self.model_pairs = sorted({(mode, seed) for group in self.tasks.values() for _, mode, seed, _ in group})

    def trace_spec(self, key):
        if self.inputs_2021:
            record = self.transfer_manifest["workloads"][key]
            return {
                "natural": record["natural_trace_sha256"], "load60": record["archived_trace_sha256"],
                "file_sha256": self.transfer_manifest["files"][f"{key}.npz"],
            }
        record = self.source.record(key)
        return {"load60": record["trace_sha256"], "file_sha256": record["file_sha256"]}

    def references(self, key, timing, mode, seed, trace_hash, ck_hash):
        if self.inputs_2021:
            guard_on, guard_off = [self.archive[key, timing, mode, seed, view] for view in ("EE", "E-")]
        else:
            guard_on, guard_off = [self.source.reference(key, mode, seed, view, "B") for view in ("EE", "E-")]
        for expected in (guard_on, guard_off):
            assert expected["model_sha256"] == ck_hash and expected["trace_sha256"] == trace_hash
        return guard_on, guard_off

    def plan(self):
        model_hashes = {
            f"{mode}/{seed}": self.source.parent["models"][f"{mode}/{seed}"]["sha256"]
            for mode, seed in self.model_pairs
        }
        traces = {key: self.trace_spec(key) for key in self.tasks}
        for key, group in self.tasks.items():
            for timing, mode, seed, _ in group:
                self.references(key, timing, mode, seed, traces[key][timing], model_hashes[f"{mode}/{seed}"])
        plan = {
            "phase": self.phase, "workers": 4, "native_threads": 1, "ram_target_bytes": RAM_LIMIT,
            "bank_sha256": self.bank_sha256,
            "checkpoints": model_hashes, "traces": traces,
            "reference_sha256": {file.relative_to(core.ROOT).as_posix(): core.digest(file) for file in self.reference_paths},
            "runner_sha256": core.digest(Path(__file__)),
            "guard_kernel_sha256": core.digest(HERE / "guard_kernel.py"),
            "archived_kernel_sha256": core.digest(Path(core.replay.py_func.__code__.co_filename)),
            "tasks": self.tasks, "executions": sum(map(len, self.tasks.values())),
            "trigger": .005, "minimum_risk_reduction": .005, "miss_budget": .005,
            "policy_input": "estimated", "wait_multiplier": 1.,
            "cap_prefix_weighted_quantile": CAP_QUANTILE, "cap_work_seconds": self.limit,
            "cdfs": {"max_per_function": CDF_LIMIT if self.phase == "cdf" else None,
                     "seed": CDF_SEED, "sample_sizes": np.diff(self.cdf[1]).tolist(),
                     "sample_sha256": hash_arrays(*self.cdf)},
            "wait_draws": DRAW_COUNT, "protocol_note": "No tuning on evaluation outcomes, no training.",
        }

        if self.phase == "estimator":
            archived = core.load(HERE.parents[1] / "results/revision/estimator/runs/protocol.json")
            plan["cdfs"]["seed"] = None
            plan["draw_seed"] = CDF_SEED
            plan["samples_per_function"] = CDF_LIMIT
            plan["subset_sha256"] = hash_arrays(*self.estimator[:2])
            plan["estimator_sample_sha256"] = core.stable_hash(
                [plan["subset_sha256"], hash_arrays(*self.estimator[2:])]
            )
            for field in ("tasks", "traces", "checkpoints", "bank_sha256", "reference_sha256",
                          "draw_seed", "samples_per_function", "subset_sha256", "estimator_sample_sha256",
                          "trigger", "minimum_risk_reduction", "miss_budget", "policy_input", "cdfs"):
                if json.loads(json.dumps(plan[field])) != archived[field]:
                    raise ValueError(f"Archived estimator protocol mismatch: {field}")
        return plan

    def input_data(self, key):
        if not self.inputs_2021:
            return {"load60": self.source.workload(key)}
        path = STAGED / f"{key}.npz"
        expected = self.trace_spec(key)
        assert core.digest(path) == expected["file_sha256"]
        with np.load(path, allow_pickle=False) as data:
            out = {timing: (data[name], data["ids"], data["p50"])
                   for timing, name in (("load60", "x60"), ("natural", "natural"))}
        for timing, (x, ids, _) in out.items():
            assert hash_arrays(x, ids) == expected[timing]
        return out

    def arguments(self, workload, mode, seed, treatment):
        history = self.estimator if treatment == "estimator_512" else self.bank
        return (*workload, core.SPEED, core.WORKERS, *self.source.models[mode, seed][:2],
                0, True, True, 1., *history, .005, .005, VARIANTS[treatment], self.scores,
                self.limit, *self.cdf, self.variances, seed, DRAW_COUNT)

    def run_one(self, kernel, key, data, case):
        timing, mode, seed, treatment = case
        x, ids, prediction = data[timing]
        model_hash = self.source.models[mode, seed][2]
        trace_hash = self.trace_spec(key)[timing]
        default, off = self.references(key, timing, mode, seed, trace_hash, model_hash)
        tick = time.perf_counter()
        outcome = kernel(*self.arguments((x, ids, prediction), mode, seed, treatment))
        stats, reliability = results(x, np.ascontiguousarray(outcome[:, :10]))
        if treatment in ("baseline_witness", "snapshot"):
            core.check_outcome(stats, default)
        active_lookups = int(outcome[:, 13].sum())
        fallback_lookups = int(outcome[:, 14].sum())
        assert 0 <= fallback_lookups <= active_lookups
        row = {
            "key": key, "day": key[-2:] if self.inputs_2021 else key[:3], "load": timing,
            "training": mode, "seed": seed, "treatment": treatment, "trace_sha256": trace_hash,
            "model_sha256": model_hash, **stats, "candidate_overrides_vetoed": int(outcome[:, 10].sum()),
            "active_wait_lookups": active_lookups, "fallback_lookups": fallback_lookups,
            "fallback_fraction": fallback_lookups / active_lookups if active_lookups else None,
            "seconds_in_replay_and_summary": time.perf_counter() - tick, "reliability": reliability,
            "default": default, "off": off, "route_by_function_server": core.route_details((x, ids, prediction), outcome),
        }
        if treatment == "snapshot":
            realized_miss = outcome[:, 0] > x[:, 4]
            row["matched_snapshot_brier"] = {
                label: float(np.square(outcome[:, col] - realized_miss).mean())
                for label, col in (("default", 3), ("sampled_mean", 11), ("integrated", 12))
            }
        if self.inputs_2021:
            info = self.transfer_manifest["workloads"][key]
            floor = info["natural_bounds" if timing == "natural" else "compressed_bounds"]["pooled_floor"]
            assert row["violation_rate"] >= floor - 1e-12
        assert row["n"] == default["n"] == off["n"]
        return row


def signs(reference, treatment):
    return {"miss_delta_pp": 100 * (treatment["violation_rate"] - reference["violation_rate"]),
            "p95_delta_ms": treatment["p95_ms"] - reference["p95_ms"],
            "brier_delta": treatment["brier"] - reference["brier"],
            "fail_to_pass": bool(not reference["met_budget"] and treatment["met_budget"]),
            "pass_to_fail": bool(reference["met_budget"] and not treatment["met_budget"])}


def report(folder, rows):
    nested = {"default", "off", "reliability", "route_by_function_server", "matched_snapshot_brier"}
    flat = pd.DataFrame([{key: val for key, val in rec.items() if key not in nested} for rec in rows])
    index = {(r["key"], r["load"], r["training"], r["seed"], r["treatment"]): r for r in rows}
    assert len(index) == len(rows)
    pairs = []
    for identity, row in index.items():
        if row["treatment"] in ("snapshot", "baseline_witness"):
            continue
        for label in ("default", "off", "sampled_mean"):
            if label == "sampled_mean":
                if row["treatment"] != "integrated":
                    continue
                ref = index[(*identity[:-1], label)]
                assert row["model_sha256"] == ref["model_sha256"] and row["trace_sha256"] == ref["trace_sha256"]
            else:
                ref = row[label]
            pairs.append({col: row[col] for col in ("key", "day", "load", "training", "seed", "treatment")}
                         | {"reference": label} | signs(ref, row))
    pairs = pd.DataFrame(pairs)
    group = ["day", "load", "training", "treatment", "reference"]
    summary = pairs.groupby(group, as_index=False).agg(
        pairs=("seed", "size"), mean_miss_delta_pp=("miss_delta_pp", "mean"),
        mean_p95_delta_ms=("p95_delta_ms", "mean"), mean_brier_delta=("brier_delta", "mean"),
        fail_to_pass=("fail_to_pass", "sum"), pass_to_fail=("pass_to_fail", "sum"),
    )
    for name, frame in (("replays", flat), ("paired", pairs), ("day_summary", summary)):
        draft = folder / (name + ".tmp")
        frame.to_csv(draft, index=False)
        draft.replace(folder / (name + ".csv"))
    core.save(folder / "telemetry.json", {
        "risk_bins": BINS.tolist(),
        "rows": [{k: row[k] for k in nested | {"key", "load", "training", "seed", "treatment"} if k in row} for row in rows],
    })


def execute(phase, folder):
    started, cpu_started = time.perf_counter(), time.process_time()
    core.torch.set_num_threads(1)
    core.torch.set_num_interop_threads(1)
    setup = Setup(phase)
    plan = setup.plan()
    # Normalize tuples to their serialized representation for a stable resume identity.
    token = core.lock(folder / "protocol.json", json.loads(json.dumps(plan, allow_nan=False)))
    for mode, seed in setup.model_pairs:
        setup.source.checkpoint(mode, seed)
    kernel = build_kernel(separate_estimator=phase == "estimator")
    arr = np.array([[0., .02, .05, .02, .1]], dtype=np.float64)
    mode, seed = setup.model_pairs[0]
    fixture = setup.arguments((arr, np.array([0], np.int64), arr[:, 1].copy()), mode, seed, "baseline_witness")
    rows, resumed = [], 0
    shard_dir = folder / "shards"
    shard_dir.mkdir(exist_ok=True)
    proc = psutil.Process()
    with threadpool_limits(limits=1):
        if any(pool["num_threads"] != 1 for pool in core.threadpool_info()):
            raise RuntimeError("Unexpected native thread limit")
        if any(not (shard_dir / f"{key}.json").exists() for key in setup.tasks):
            kernel.compile(tuple(typeof(arg) for arg in fixture))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for key, work in setup.tasks.items():
                if proc.memory_info().rss >= RAM_LIMIT:
                    raise MemoryError("Stopped at a workload boundary")
                shard = shard_dir / f"{key}.json"
                if shard.exists():
                    old = core.load(shard)
                    assert old["protocol_sha256"] == token and core.stable_hash(old["rows"]) == old["rows_sha256"]
                    current = old["rows"]
                    assert len(current) == len(work)
                    resumed += len(current)
                else:
                    data = setup.input_data(key)
                    current = list(pool.map(lambda task: setup.run_one(kernel, key, data, task), work))
                    core.save(shard, {"protocol_sha256": token, "rows_sha256": core.stable_hash(current), "rows": current})
                rows.extend(current)
                print(f"{key}: {len(rows)}/{plan['executions']} committed", flush=True)
    report(folder, rows)
    memory = proc.memory_info()
    core.save(folder / "execution.json", {
        "protocol_sha256": token, "status": "COMPLETE", "executions": len(rows), "resumed": resumed,
        "wall_s": time.perf_counter() - started, "cpu_s": time.process_time() - cpu_started,
        "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss),
        "outputs": {p.name: core.digest(p) for p in sorted(folder.glob("*.csv")) + [folder / "telemetry.json"]},
    })


def supervise(phase, budget):
    folder = OUT / phase
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt
    with (folder / ".runner.lock").open("a+b") as handle:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        start = time.perf_counter()
        try:
            with (folder / "run.log").open("a", encoding="utf-8") as log:
                log.write(f"=== {core.utc()} ===\n")
                log.flush()
                subprocess.run([sys.executable, "-u", str(Path(__file__)), phase, "--worker",
                                "--budget-seconds", str(budget)],
                               stdout=log, stderr=subprocess.STDOUT, timeout=budget, check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            core.save(folder / "supervisor.json", {
                "status": type(error).__name__, "budget_s": budget, "wall_s": time.perf_counter() - start,
                "committed_shards": sorted(p.name for p in (folder / "shards").glob("*.json")),
            })
            raise
        core.save(folder / "supervisor.json", {
            "status": "COMPLETE", "budget_s": budget, "wall_s": time.perf_counter() - start,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=BUDGET_LIMIT)
    parser.add_argument("--inventory", action="store_true", help="Verify case identities without replaying them")
    parser.add_argument("--budget-seconds", type=int)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inventory:
        print(json.dumps(Setup(args.phase).plan(), indent=2, allow_nan=False))
    elif not args.budget_seconds or not 0 < args.budget_seconds <= BUDGET_LIMIT[args.phase]:
        parser.error(f"Provide a time budget from 1 to {BUDGET_LIMIT[args.phase]} seconds")
    elif args.worker:
        execute(args.phase, OUT / args.phase)
    else:
        supervise(args.phase, args.budget_seconds)
