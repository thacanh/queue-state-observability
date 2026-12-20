"""Preserve workload identity while building revision demand and load interventions."""

import hashlib
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit, typeof
import psutil

import run_replays as core
from replay_transfer import prepare, day_workload, DAY
from risk_feasibility import risk_mark_bins, risk_deadline_necessary_bound


KEYS = ["HashOwner", "HashApp", "HashFunction"]
DAYS = tuple(range(7, 14))
STAGED = core.OUT / "2021_inputs"
RAW2021 = core.EXT / "AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt"


def hash_arrays(x, ids):
    return hashlib.sha256(x.tobytes() + ids.tobytes()).hexdigest()


def stretch(x, low, high):
    """Double deviations from the group mean, clipped and recentered at fixed work."""
    mean = x.mean()
    candidate = mean + 2. * (x - mean)
    lo, hi = low - candidate.max(), high - candidate.min()
    for _ in range(60):
        middle = (lo + hi) / 2.
        if np.clip(candidate + middle, low, high).mean() < mean:
            lo = middle
        else:
            hi = middle
    result = np.clip(candidate + (lo + hi) / 2., low, high)
    np.testing.assert_allclose(result.mean(), mean, rtol=1e-12, atol=1e-14)
    return result


class TailWorkloads:
    def __init__(self, source):
        available = source.crossed_keys["initial"] + source.crossed_keys["later"]
        self.days = ("d08", "d09", "d12", "d13", "d14")
        self.keys = [key for day in self.days for key in sorted(k for k in available if k.startswith(day + "_"))[:2]]
        assert len(self.keys) == 10
        cohort = core.LEGACY / "processed/selected_functions_d01_v2.csv"
        groups = pd.read_csv(cohort, usecols=KEYS + ["func_id"]).drop_duplicates(KEYS).head(30)
        assert set(groups.func_id.astype(str)) == set(source.names)
        groups["index"] = groups.func_id.astype(str).map(source.names)
        self.extrema = {}
        paths = {}
        for day in self.days:
            base = core.LEGACY if day in ("d08", "d09") else core.TEMP / "inputs/azure2019_source"
            file = base / "data" / f"function_durations_percentiles.anon.{day}.csv"
            paths[day] = core.digest(file)
            raw = pd.read_csv(file, usecols=KEYS + ["Minimum", "Maximum"], low_memory=False)
            matching = groups.merge(raw, on=KEYS, how="inner")
            for col in ("Minimum", "Maximum"):
                matching[col] = pd.to_numeric(matching[col], errors="coerce")
            matching = matching[np.isfinite(matching.Minimum) & np.isfinite(matching.Maximum)
                                & matching.Minimum.ge(0) & matching.Maximum.ge(matching.Minimum)]
            q = matching.groupby("index").agg(lo=("Minimum", "min"), hi=("Maximum", "max")) / 1000
            self.extrema[day] = {int(index): tuple(row) for index, row in q.iterrows()}
        # These fixtures exercise the mean preservation, clipping and rank ordering of the intervention.
        fixture = np.array([.1, .15, .2, 1.])
        assert np.var(stretch(fixture, .01, 2.)) > np.var(fixture)
        assert np.diff(stretch(fixture, .09, 1.01)).min() >= 0
        self.spec = {"question": "Does larger invocation-level demand dispersion change the observation contrasts?",
                     "selection": "First two crossed-bank reconstruction keys per each of d08,d09,d12-d14",
                     "source_extrema_sha256": paths, "source_cohort_sha256": core.digest(cohort),
                     "input_adapter_sha256": core.digest(Path(__file__)),
                     "intervention": "Within each source trace and function, double deviations from archived demand mean, clip to true daily min/max and recenter with a scalar offset preserving the original function demand sum. Keep baseline for missing or inconsistent extrema. Keep arrivals, deadlines, profiles, estimator/guard bank, weights and scale unchanged. This scenario does not identify the invocation distribution."}

    def transform(self, key, inputs):
        x, ids, pred = inputs
        variant = x.copy()
        eligible = 0
        for group in np.unique(ids):
            chosen = ids == group
            current = x[chosen, 3]
            extrema = self.extrema[key[:3]].get(group)
            if extrema is None:
                continue
            low, high = extrema
            low = max(low, 1e-12)
            if low >= high or current.min() < low - 1e-12 or current.max() > high + 1e-12:
                continue
            eligible += int(chosen.sum())
            variant[chosen, 3] = stretch(current, low, high)
        keep = [0, 1, 2, 4]
        assert np.array_equal(x[:, keep], variant[:, keep]) and eligible
        np.testing.assert_allclose(variant[:, 3].sum(), x[:, 3].sum(), rtol=1e-12)
        payload = {"variant_trace_sha256": hash_arrays(variant, ids),
                   "eligible_request_count": eligible,
                   "changed_request_count": int(np.count_nonzero(abs(variant[:, 3] - x[:, 3]) > 1e-12)),
                   "base_demand_sd_s": float(x[:, 3].std()), "new_demand_sd_s": float(variant[:, 3].std()),
                   "base_demand_p99_s": float(np.quantile(x[:, 3], .99)),
                   "new_demand_p99_s": float(np.quantile(variant[:, 3], .99)),
                   "base_intrinsic_misses": int((x[:, 3] / max(core.SPEED) > x[:, 4]).sum()),
                   "new_intrinsic_misses": int((variant[:, 3] / max(core.SPEED) > variant[:, 4]).sum())}
        return (variant, ids, pred), payload


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def bounds(x):
    minimal = pd.DataFrame(x[:, [0, 3, 4]], columns=["arrival", "service_demand", "slo"])
    checks = [risk_deadline_necessary_bound(risk_mark_bins(minimal, n))[0] for n in (30, 180, 720)]
    return {"intrinsic_floor": checks[0]["fastest_intrinsic_misses"] / len(x),
            "pooled_floor": max(r["necessary_violation_floor"] for r in checks)}


def stage_2021():
    start = time.perf_counter()
    STAGED.mkdir(parents=True, exist_ok=True)
    parent = core.load(core.TEMP / "protocol.json")
    reference = core.load(core.TEMP / "inputs/2021_reserved/manifest.json")
    baseline = pd.read_csv(core.EXT / "paired_2021.csv")
    raw_hash = core.digest(RAW2021)
    assert raw_hash == parent["inputs"]["2021_source"]["sha256"]
    record = {"raw_source_sha256": raw_hash,
              "parent": parent["protocol_sha256"], "days": list(DAYS),
              "adapter": core.digest(Path(__file__)),
              "historical_generator": core.digest(core.SIMULATOR / "replay_transfer.py"),
              "definition": "Same earliest busiest 180 minutes and independently hash-verified historical 60% inputs. Preserve recorded start offsets, durations, profiles, deadlines and order for natural loads."}
    token = core.lock(STAGED / "protocol.json", record)
    manifest = STAGED / "manifest.json"
    if manifest.exists():
        items = core.load(manifest)
        assert items["protocol_sha256"] == token
        for name, hash_ in items["files"].items():
            assert core.digest(STAGED / name) == hash_
        return
    norm, names, bank, offsets, prefix, means, profiles, excluded = prepare(RAW2021)
    assert len(names) == reference["cohort_size"] and excluded == reference["excluded_invalid_source_records"]
    with np.load(core.TEMP / "inputs/2021_reserved/prefix_bank.npz", allow_pickle=False) as stored:
        for key, array in zip(("bank", "offsets", "prefix", "means", "profiles"), (bank, offsets, prefix, means, profiles)):
            np.testing.assert_array_equal(stored[key], array)
    normalized = {}
    files = {}
    for day in DAYS:
        key = f"elapsed{day:02d}"
        x, ids, preds, minute = day_workload(norm, day, names, profiles)
        archive_hash = (reference["traces"][key]["trace_sha256"] if day <= 8 else
                        baseline.loc[baseline.day.eq(day), "trace_sha256"].unique().item())
        assert hash_arrays(x, ids) == archive_hash
        pool = norm.loc[(norm.day.eq(day) & norm.id.isin(names))].sort_values("start", kind="stable")
        mins = ((pool.start.to_numpy() - day * DAY) // 60).astype(int)
        window = pool.iloc[np.flatnonzero((mins >= minute) & (mins < minute + 180))]
        np.testing.assert_array_equal(window.id.map(names).to_numpy(np.int64), ids)
        np.testing.assert_array_equal(window.duration.to_numpy(), x[:, 3])
        natural = x.copy()
        arrivals = window.start.to_numpy()
        natural[:, 0] = arrivals - arrivals[0]
        scale = x[-1, 0] / natural[-1, 0]
        np.testing.assert_allclose(natural[:, 0] * scale, x[:, 0], rtol=1e-13, atol=1e-12)
        natural_load = natural[:, 3].sum() / (np.dot(core.SPEED, core.WORKERS) * natural[-1, 0])
        assert 0 < natural_load < .6
        path = STAGED / f"{key}.npz"
        atomic_npz(path, x60=x, natural=natural, ids=ids, **preds)
        files[path.name] = core.digest(path)
        normalized[key] = {"window_start_minute": minute, "n": len(x),
                           "archived_trace_sha256": archive_hash, "natural_trace_sha256": hash_arrays(natural, ids),
                           "natural_offered_load": float(natural_load), "natural_bounds": bounds(natural),
                           "compressed_bounds": bounds(x)}
        print(f"Stage 2021 {key}: hash verified, natural offered load {natural_load:.3%}", flush=True)
    bank_path = STAGED / "prefix_bank.npz"
    atomic_npz(bank_path, bank=bank, offsets=offsets, prefix=prefix, means=means)
    files[bank_path.name] = core.digest(bank_path)
    core.save(manifest, {"protocol_sha256": token, "files": files, "workloads": normalized,
                         "wall_s": time.perf_counter() - start,
                         "peak_rss_bytes": psutil.Process().memory_info().peak_wset})


@njit(nogil=True)
def clairvoyant(x, speeds, workers, prefer_slower_ontime):
    """Choose a destination at arrival using realized incoming work and exact availability."""
    free = np.full((len(speeds), max(workers)), np.inf)
    for j in range(len(speeds)):
        free[j, :workers[j]] = x[0, 0]
    schedule = np.empty((len(x), 4))
    for i in range(len(x)):
        arrival, work, deadline = x[i, 0], x[i, 3], x[i, 4]
        chosen, slot, completion, start_time = -1, -1, np.inf, np.inf
        has_ontime = False
        for j in range(len(speeds)):
            k = np.argmin(free[j, :workers[j]])
            start = max(arrival, free[j, k])
            end = start + work / speeds[j]
            ontime = end - arrival <= deadline
            if prefer_slower_ontime and ontime:
                better = not has_ontime or speeds[j] < speeds[chosen] or (
                    speeds[j] == speeds[chosen] and end < completion)
            elif prefer_slower_ontime and has_ontime:
                better = False
            else:
                better = end < completion
            if better:
                chosen, slot, completion, start_time = j, k, end, start
                has_ontime = ontime
        free[chosen, slot] = completion
        schedule[i, 0], schedule[i, 1], schedule[i, 2], schedule[i, 3] = chosen, slot, start_time, completion
    return schedule


def validate_schedule(x, schedule):
    j, k = schedule[:, 0].astype(int), schedule[:, 1].astype(int)
    start, end = schedule[:, 2], schedule[:, 3]
    assert np.isfinite(schedule).all() and np.all((j >= 0) & (j < len(core.SPEED)))
    assert np.all((k >= 0) & (k < core.WORKERS[j]))
    for server, n_workers in enumerate(core.WORKERS):
        for worker in range(n_workers):
            selected = (j == server) & (k == worker)
            if selected.any():
                previous = np.r_[x[0, 0], end[selected][:-1]]
                np.testing.assert_allclose(start[selected], np.maximum(x[selected, 0], previous), rtol=0, atol=1e-10)
    np.testing.assert_allclose(end, start + x[:, 3] / core.SPEED[j], rtol=0, atol=1e-10)


def setup_transfer(phase, source):
    manifest = core.load(STAGED / "manifest.json")
    prefix = STAGED / "prefix_bank.npz"
    assert core.digest(prefix) == manifest["files"][prefix.name]
    with np.load(prefix, allow_pickle=False) as data:
        bank = tuple(data[k] for k in ("bank", "offsets", "prefix", "means"))
    tasks = {}
    methods = {label: (method, guarded, predictor) for label, method, guarded, predictor in core.METHODS}
    for day in DAYS:
        key = f"elapsed{day:02d}"
        if phase == "J4":
            cases = [("natural", mode, seed, view) for (mode, view), seed in product(core.MODE_VIEWS, core.SEEDS)]
            cases.extend(("natural", m, -1, "EE" if methods[m][1] or methods[m][0] == 2 else "E-") for m in methods)
            if day <= 8:
                cases.extend(("load60", m, -1, "EE" if methods[m][1] or methods[m][0] == 2 else "E-") for m in methods)
        else:
            cases = [("load60", name, -1, "oracle-demand") for name in
                     ("earliest_completion", "slower_ontime_first")]
        tasks[key] = cases
    assert sum(map(len, tasks.values())) == (203 if phase == "J4" else 14)
    if phase == "J4":
        for mode, seed in product(("oracle", "estimated"), core.SEEDS):
            source.checkpoint(mode, seed)
    spec = {"stage_manifest": core.digest(STAGED / "manifest.json"),
            "input_adapter_sha256": core.digest(Path(__file__)), "stage_protocol": manifest["protocol_sha256"],
            "checkpoints": {f"{mode}/{seed}": ck[2] for (mode, seed), ck in source.models.items()},
            "question": "Transfer under original arrival timestamps at fixed capacity" if phase == "J4" else
                        "Achieved miss upper bound from two feasible non-preemptive FIFO dispatch schedules at matched load",
            "baselines": "Existing SED-P50/P95/P99 with and without guard, RiskOnly. All receive E and use prefix-only profiles. Each deterministic baseline counts once per window." if phase == "J4" else
                         "Earliest predicted completion with true demand; if there is an on-time route, second rule uses slowest eligible speed, otherwise earliest completion. Jobs retain arrivals and are never dropped.",
            "capacity": {"speeds": core.SPEED.tolist(), "workers": core.WORKERS.tolist()}}

    def work(key):
        path = STAGED / f"{key}.npz"
        assert core.digest(path) == manifest["files"][path.name]
        record = manifest["workloads"][key]
        with np.load(path, allow_pickle=False) as data:
            loaded = {name: data[name] for name in data.files}
        assert hash_arrays(loaded["x60"], loaded["ids"]) == record["archived_trace_sha256"]
        assert hash_arrays(loaded["natural"], loaded["ids"]) == record["natural_trace_sha256"]
        return loaded, record

    def evaluate(key, workload, case):
        data, record = workload
        load, mode, seed, view = case
        x = data["natural" if load == "natural" else "x60"]
        sha = record["natural_trace_sha256" if load == "natural" else "archived_trace_sha256"]
        floor = record["natural_bounds" if load == "natural" else "compressed_bounds"]
        ck_sha = ""
        if phase == "J4":
            if seed == -1:
                method, guard, profile = methods[mode]
                ck = source.models["oracle", 42]  # Arrays unused by deterministic branches.
            else:
                method, guard, profile = 0, view != "E-", "p50"
                ck = source.models[mode, seed]
                ck_sha = ck[2]
            out = core.replay(x, data["ids"], data[profile], core.SPEED, core.WORKERS, *ck[:2], method, guard, True, 1., *bank, .005, .005)
            stats = core.stats_for(x, out)
        else:
            schedule = clairvoyant(x, core.SPEED, core.WORKERS, mode == "slower_ontime_first")
            validate_schedule(x, schedule)
            lat = schedule[:, 3] - x[:, 0]
            n, miss = len(x), int((lat > x[:, 4]).sum())
            stats = dict(n=n, violations=miss, violation_rate=miss/n, met_budget=(miss/n <= .005),
                         mean_ms=float(lat.mean()*1000.), p95_ms=float(np.quantile(lat, .95)*1000.),
                         p99_ms=float(np.quantile(lat, .99)*1000.), schedule_sha256=hash_arrays(schedule, data["ids"]))
        assert stats["violation_rate"] >= floor["pooled_floor"] - 1e-12
        return {"key": key, "day": int(key[-2:]), "load": load, "training": mode, "seed": seed, "view": view,
                "offered_load": record["natural_offered_load"] if load == "natural" else .6,
                "trace_sha256": sha, "model_sha256": ck_sha, "reference_reused": False, **floor, **stats}

    def warm():
        x = np.array([[0., .02, .05, .02, .1], [.01, .02, .05, .01, .1]], dtype=np.float64)
        if phase == "J5":
            for strategy in (False, True):
                schedule = clairvoyant(x, core.SPEED, core.WORKERS, strategy)
                validate_schedule(x, schedule)
        else:
            model = source.models["oracle", 42]
            sample = (x, np.array([0, 0], np.int64), x[:, 1].copy(), core.SPEED, core.WORKERS,
                      *model[:2], 0, True, True, 1., *bank, .005, .005)
            core.replay.compile(tuple(typeof(v) for v in sample))

    return tasks, spec, work, evaluate, warm, 0


if __name__ == "__main__":
    stage_2021()
