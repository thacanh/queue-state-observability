"""Execute frozen-checkpoint revision comparisons with atomic workload shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from revision_paths import INPUTS, REPLAYS, SIMULATOR, WORKSPACE


HERE = Path(__file__).resolve().parent
OUT = REPLAYS
ROOT = INPUTS
LEGACY = ROOT / "shield_verified/source_data"
TEMP = ROOT / "temporal_evaluation"
BASE = ROOT / "ieee_access_temporal/queue-replay-v1.2-temporal-review"
REL = ROOT / "queue-state-observability/results"
OLD = LEGACY / "runs/deadline_guard_v1/inputs"
CAL = ROOT / "supervisor_strengthening/T3"
EXT = ROOT / "e5/external"
CACHE = WORKSPACE / "numba_cache"
sys.dont_write_bytecode = True
for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", NUMBA_CACHE_DIR=str(CACHE), MKL_THREADING_LAYER="SEQUENTIAL")
CACHE.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(SIMULATOR))

import numpy as np
import pandas as pd
import psutil
import torch
from numba import typeof
from threadpoolctl import threadpool_info, threadpool_limits

from crossed_router import crossed_kernel
from replay_io import METHODS, XCOLS, results
from routing_simulator import replay
from simulation_baselines import SPEED, WORKERS


SEEDS = tuple(range(42, 47))
CAPS = {"J1": 1320, "J2": 240, "J3": 420, "J4": 240, "J5": 120}
RAM = {"J4": 6_000_000_000, "J5": 6_000_000_000}
VIEWS = ("O-", "E-", "OO", "OE", "EO", "EE")
MODE_VIEWS = tuple(product(("oracle", "estimated"), ("E-", "EE")))
BUDGET = .005
METRICS = ("n", "violations", "violation_rate", "met_budget", "mean_ms", "p95_ms", "p99_ms",
           "overrides", "override_rate", "wait_bias_ms", "wait_MAE_ms", "brier", "direct_saves", "direct_losses")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stable_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def lock(path, data):
    complete = data | {"protocol_sha256": stable_hash(data)}
    if path.exists():
        if load(path) != complete:
            raise ValueError(f"Protocol changed: {path}")
    else:
        save(path, complete)
    return complete["protocol_sha256"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def model_file(mode, seed):
    return BASE / f"inputs/checkpoints/{mode}/seed{seed}.pt"


def stats_for(x, out):
    s = results(x, np.ascontiguousarray(out[:, :10]))[0]
    return {key: s[key] for key in METRICS}


def check_outcome(actual, expected):
    for key in METRICS:
        if key not in expected or pd.isna(expected[key]):
            continue
        a, b = actual[key], expected[key]
        if key in ("n", "violations", "met_budget", "overrides", "direct_saves", "direct_losses"):
            if a != b:
                raise AssertionError(f"{key} differs: {a} / {b}")
        elif not np.isclose(a, b, rtol=0, atol=1e-6):
            raise AssertionError(f"{key} differs: {a} / {b}")


def ref_map(frame, idx, cols):
    frame = frame.set_index(idx, verify_integrity=True)
    return frame[[col for col in cols if col in frame]].to_dict(orient="index")


class Inputs2019:
    def __init__(self):
        self.parent = load(TEMP / "protocol.json")
        self.old = load(OLD / "manifest.json")
        self.new = load(TEMP / "inputs/2019_R0/manifest.json")["traces"]
        self.models = {}
        self.bankfile = BASE / "inputs/guard_demand_bank_2019.npz"
        assert digest(self.bankfile) == load(BASE / "package_manifest.json")["files"][
            self.bankfile.relative_to(BASE).as_posix()
        ]["sha256"]
        with np.load(self.bankfile, allow_pickle=False) as data:
            self.bank = tuple(data[k] for k in ("bank", "offsets", "prefix", "means"))
            self.names = {name: index for index, name in enumerate(data["functions"].tolist())}
        self.refpaths = {
            "B_initial": REL / "finetuning_comparison/reference/results/paired.csv",
            "D_initial": REL / "baseline/crossed_observations/factorial_pairs.csv",
            "B_later": TEMP / "B/replays.csv",
            "D_later": TEMP / "D/replays.csv",
        }
        frames = {key: pd.read_csv(path) for key, path in self.refpaths.items()}
        b, d = frames["B_initial"], frames["D_initial"]
        for f in (b, d):
            f["key"] = f.day + "_" + f.reconstruction_seed.astype(str)
        b["mode"] = b.policy_training.replace("estimated_fine_tuning", "estimated")
        b["view"] = np.where(b.guard, "EE", "E-")
        d["view"] = d.policy_obs + d.guard_obs
        d["mode"] = "oracle"
        b, d = frames["B_later"], frames["D_later"]
        b[["mode", "flag"]] = b.arm.str.split("_", expand=True)
        b["view"] = np.where(b.flag.eq("on"), "EE", "E-")
        d["view"], d["mode"] = d.arm, "oracle"
        self.crossed_keys = {
            bank: sorted(frames[f"D_{bank}"].key.unique()) for bank in ("initial", "later")
        }
        self.ft_keys = {
            bank: sorted(frames[f"B_{bank}"].key.unique()) for bank in ("initial", "later")
        }
        assert [len(self.crossed_keys[b]) for b in ("initial", "later")] == [10, 15]
        assert [len(self.ft_keys[b]) for b in ("initial", "later")] == [59, 30]
        self.references = {name: ref_map(frame, ["key", "mode", "seed", "view"],
                                        METRICS + ("trace_sha256", "model_sha256"))
                           for name, frame in frames.items()}

    def reference(self, key, mode, seed, view, group):
        ref = self.references[f"{group}_{self.bank_label(key)}"][key, mode, seed, view]
        assert ref["trace_sha256"] == self.record(key)["trace_sha256"]
        assert ref["model_sha256"] == self.parent["models"][f"{mode}/{seed}"]["sha256"]
        return ref

    def bank_label(self, key):
        return "initial" if key in self.old else "later"

    def record(self, key):
        if key in self.old:
            record = self.old[key]
            return record | {"day": record["meta"]["day"], "trace_sha256": record["frame_sha256"],
                             "file_sha256": record["sha256"], "reconstruction_seed": int(key.split("_")[1])}
        return self.new[key]

    def workload(self, key):
        record = self.record(key)
        folder = OLD if key in self.old else TEMP / "inputs/2019_R0"
        path = folder / record["filename"]
        assert digest(path) == record["file_sha256"]
        frame = pd.read_csv(path, dtype=record["dtypes"], float_precision="round_trip")
        frame_hash = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()
        assert frame_hash == record["trace_sha256"] and len(frame) == record["meta"]["requests"]
        x = np.ascontiguousarray(frame[XCOLS].to_numpy(np.float64))
        ids = frame.func_id.astype(str).map(self.names).to_numpy(np.int64)
        assert (ids >= 0).all() and (ids < len(self.names)).all()
        return x, ids, x[:, 1].copy()

    def checkpoint(self, mode, seed):
        key = (mode, seed)
        if key not in self.models:
            path = model_file(mode, seed)
            spec = self.parent["models"][f"{mode}/{seed}"]
            assert digest(path) == spec["sha256"]
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if "identity" in spec:
                assert ck["identity"] == spec["identity"]
            scales = np.array([ck["scales"][k] for k in ("p50", "p99", "unc", "ia", "res")], np.float64)
            weights = tuple(np.ascontiguousarray(ck["model"][f"net.{layer}.{field}"].numpy(), np.float32)
                            for layer, field in product((0, 2, 4), ("weight", "bias")))
            self.models[key] = (scales, weights, spec["sha256"])
        return self.models[key]


def params(inputs, model, bank, view, scale=1., method=0):
    guarded = view[1] != "-"
    return (*inputs, SPEED, WORKERS, *model[:2], method, guarded, view[0] == "E",
            scale, *bank, (view[1] if guarded else view[0]) == "E", .005, .005)


def route_details(inputs, out):
    x, ids, _ = inputs
    actions = out[:, 1].astype(np.int64)
    assert np.all((actions >= 0) & (actions < 3))
    code = 3 * ids + actions
    totals = np.bincount(code, minlength=90)
    missed = np.bincount(code, weights=(out[:, 0] > x[:, 4]), minlength=90).astype(int)
    work = np.bincount(code, weights=x[:, 3], minlength=90)
    return [{"function_index": i // 3, "server": i % 3 + 1, "routed": int(totals[i]),
             "misses": int(missed[i]), "demand_s": float(work[i])}
            for i in range(len(totals)) if totals[i]]


def setup2019(phase, source):
    kernel = crossed_kernel()
    refs = source.refpaths
    provenance = {"parent": source.parent["protocol_sha256"], "bank": digest(source.bankfile),
                  "reference_csvs": {name: digest(path) for name, path in refs.items()},
                  "source_manifests": {"initial": digest(OLD / "manifest.json"),
                                       "later": digest(TEMP / "inputs/2019_R0/manifest.json")}}
    dkeys = source.crossed_keys["initial"] + source.crossed_keys["later"]
    tasks = {}
    cached = {}
    witness = None
    scale = 1.
    extra = {}
    if phase == "J2":
        for key in dkeys:
            tasks[key] = [("estimated", s, "EO", False) for s in SEEDS]
            if key.startswith("d13"):
                tasks[key] += [("oracle", s, v, True) for s, v in product(SEEDS, ("O-", "E-"))]
        assert sum(map(len, tasks.values())) == 175
        extra = {"question": "EO vs archived EE/E- for estimate FT; d13 frozen O- vs E- diagnostics",
                 "d13_metrics": "Routed count, misses, and realized work by function and destination. Aggregate across pairs; compare per-function denominator."}
    elif phase == "J1":
        scale = load(CAL / "calibration.json")["scale"]
        calibration = pd.read_csv(CAL / "replays.csv")
        calibration["view"] = np.where(calibration.guard, "EE", "E-")
        assert set(calibration[calibration.corrected].scale) == {scale}
        cached = ref_map(calibration[calibration.corrected], ["key", "mode", "seed", "view"],
                         METRICS + ("model_sha256", "trace_sha256"))
        assert len(cached) == 48
        for key in source.ft_keys["initial"] + source.ft_keys["later"]:
            arms = set(MODE_VIEWS)
            if key in dkeys:
                arms.update(("oracle", v) for v in ("EO", "OE"))
            tasks[key] = [(mode, s, v, False) for (mode, v), s in product(sorted(arms), SEEDS)]
        assert sum(map(len, tasks.values())) == 2030
        extra = {"question": "Corrected estimated calendar in every E input, original frozen checkpoints",
                 "scale": scale, "calibration_sha256": digest(CAL / "calibration.json"),
                 "corrected_csv_sha256": digest(CAL / "replays.csv"),
                 "cached_validation": "Each cached reference also matches the uncorrected archive. Re-execute one prospectively selected corrected cached cell as kernel equivalence witness.",
                 "unchanged_crossed_cells": ["O-", "OO"]}
        uncorrected = ref_map(calibration[~calibration.corrected], ["key", "mode", "seed", "view"],
                              METRICS + ("model_sha256", "trace_sha256"))
        for (key, mode, seed, view), row in cached.items():
            reference = source.reference(key, mode, seed, view, "B")
            prior = uncorrected[key, mode, seed, view]
            assert row["model_sha256"] == prior["model_sha256"] == reference["model_sha256"]
            assert row["trace_sha256"] == prior["trace_sha256"] == reference["trace_sha256"]
            check_outcome(prior, reference)
        witness = sorted(cached)[0]
        extra["equivalence_witness"] = list(witness)
    else:
        from revision_inputs import TailWorkloads
        tail = TailWorkloads(source)
        extra = tail.spec
        for key in tail.keys:
            arms = [("oracle", v) for v in VIEWS] + [("estimated", v) for v in ("E-", "EE")]
            tasks[key] = [(mode, s, v, False) for (mode, v), s in product(arms, SEEDS)]
        assert sum(map(len, tasks.values())) == 400

    def work(key):
        inputs = source.workload(key)
        meta = {}
        if phase == "J3":
            inputs, meta = tail.transform(key, inputs)
        return inputs, meta

    def evaluate(key, workload, task):
        inputs, meta = workload
        mode, seed, view, telemetry = task
        model = source.models[mode, seed]
        item = key, mode, seed, view
        reused = item in cached and item != witness
        if reused:
            stats = {k: cached[item][k] for k in METRICS if k in cached[item]}
        else:
            out = kernel(*params(inputs, model, source.bank, view, scale))
            stats = stats_for(inputs[0], out)
            if phase == "J2" and telemetry:
                check_outcome(stats, source.reference(key, mode, seed, view, "D"))
                stats["route_detail"] = route_details(inputs, out)
            if phase == "J1" and item == witness:
                check_outcome(stats, cached[item])
                stats["verified_corrected_witness"] = True
        record = source.record(key)
        return {"key": key, "day": record["day"], "bank": source.bank_label(key), "seed": seed, "training": mode,
                "view": view, "parent_trace_sha256": record["trace_sha256"], "model_sha256": model[2],
                "reference_reused": reused, **meta, **stats}

    # Lower compilation overhead without evaluating an unregistered full workload.
    def warm():
        x = np.array([[0., .02, .05, .02, .1], [.01, .02, .05, .01, .1]], dtype=np.float64)
        sample = params((x, np.array([0, 0], np.int64), x[:, 1].copy()), source.models["oracle", 42],
                        source.bank, "EE", scale)
        kernel.compile(tuple(typeof(v) for v in sample))

    for mode, seed in product(("oracle", "estimated"), SEEDS):
        source.checkpoint(mode, seed)
    provenance["traces"] = {key: {field: source.record(key)[field] for field in ("trace_sha256", "file_sha256")}
                            for key in tasks}
    provenance["checkpoints"] = {f"{mode}/{seed}": ck[2] for (mode, seed), ck in source.models.items()}
    return tasks, provenance | extra, work, evaluate, warm, len(cached) - bool(cached)


def run(phase):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    folder = OUT / phase
    source = Inputs2019()
    if phase in ("J4", "J5"):
        from revision_inputs import setup_transfer
        tasks, spec, work, evaluate, warm, reused = setup_transfer(phase, source)
    else:
        tasks, spec, work, evaluate, warm, reused = setup2019(phase, source)
    identity = lock(folder / "protocol.json", spec | {
        "phase": phase, "cap_seconds": CAPS[phase], "ram_cap_bytes": RAM.get(phase, 4_000_000_000),
        "workers": 4, "native_threads": 1, "no_training": True, "guards": [.005, .005], "budget": BUDGET,
        "provenance": "d12–d14 prior use unverified; elapsed 7–8 reserved in original transfer protocol",
        "runner": digest(Path(__file__)),
        "simulator": {name: digest(SIMULATOR / name) for name in
                      ("routing_simulator.py", "crossed_router.py", "replay_io.py", "simulation_baselines.py")},
        "workload_tasks": {key: [list(case) for case in cases] for key, cases in tasks.items()},
        "metrics": list(METRICS),
        "analysis": "Paired differences on the same checkpoint seed and workload; report every day, arm and sign. No retuning.",
    })
    print(f"{phase} locked {identity}", flush=True)
    shard_dir = folder / "shards"
    shard_dir.mkdir(exist_ok=True)
    cpu = time.process_time()
    proc = psutil.Process()
    rows, resumed = [], 0
    failed = None
    expected = sum(map(len, tasks.values()))
    try:
        with threadpool_limits(limits=1):
            if any(r["num_threads"] != 1 for r in threadpool_info()):
                raise RuntimeError("Unexpected numerical thread count")
            if any(not (shard_dir / (key + ".json")).exists() for key in tasks):
                warm()
            with ThreadPoolExecutor(max_workers=4) as pool:
                for key, cases in tasks.items():
                    path = shard_dir / (key + ".json")
                    if path.exists():
                        old = load(path)
                        assert old["identity"] == identity and stable_hash(old["rows"]) == old["rows_sha256"]
                        assert len(old["rows"]) == len(cases)
                        current = old["rows"]
                        resumed += len(current)
                    else:
                        if time.perf_counter() - started > CAPS[phase] - 5:
                            raise TimeoutError("Stopped at workload boundary")
                        if proc.memory_info().rss >= RAM.get(phase, 4_000_000_000):
                            raise MemoryError("Stopped at workload boundary")
                        workload = work(key)
                        current = list(pool.map(lambda case: evaluate(key, workload, case), cases))
                        save(path, {"identity": identity, "rows_sha256": stable_hash(current), "rows": current})
                    rows.extend(current)
                    print(f"{phase} {key}: {len(rows)}/{expected}", flush=True)
        assert len(rows) == expected and sum(r["reference_reused"] for r in rows) == reused
        detail = [{"key": row["key"], "seed": row["seed"], "view": row["view"], **d}
                  for row in rows for d in row.get("route_detail", [])]
        if detail:
            pd.DataFrame(detail).to_csv(folder / "route_details.tmp", index=False)
            (folder / "route_details.tmp").replace(folder / "route_details.csv")
        pd.DataFrame([{k: v for k, v in row.items() if k != "route_detail"} for row in rows]).to_csv(
            folder / "replays.tmp", index=False)
        (folder / "replays.tmp").replace(folder / "replays.csv")
    except BaseException as exc:
        failed = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        memory = proc.memory_info()
        save(folder / "execution.json", {"phase": phase, "protocol_sha256": identity,
             "status": "FAILED" if failed else "COMPLETE", "error": failed, "completed_utc": utc(),
             "wall_s": time.perf_counter() - started, "cpu_s": time.process_time() - cpu,
             "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss), "rows_checked": len(rows),
             "resumed_rows": resumed, "reference_rows": sum(r["reference_reused"] for r in rows),
             "shards": {p.name: digest(p) for p in sorted(shard_dir.glob("*.json"))},
             "output_sha256": {p.name: digest(p) for p in sorted(folder.glob("*.csv"))} if not failed else {}})


def supervise(phase):
    from contextlib import nullcontext

    folder = OUT / phase
    folder.mkdir(exist_ok=True, parents=True)
    if os.name == "nt":
        import msvcrt
    started = time.perf_counter()
    with (folder / ".runner.lock").open("a+b") if os.name == "nt" else nullcontext() as hold:
        if hold is not None:
            hold.seek(0)
            msvcrt.locking(hold.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            with (folder / "run.log").open("a", encoding="utf-8") as log:
                log.write(f"=== {utc()} ===\n")
                log.flush()
                subprocess.run([sys.executable, "-u", str(Path(__file__)), phase, "--worker"],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=CAPS[phase])
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            save(folder / "supervisor.json", {"phase": phase, "status": type(exc).__name__, "at": utc(),
                 "wall_s": time.perf_counter() - started, "verified_shards_pending_resume": sorted(
                     p.name for p in (folder / "shards").glob("*.json"))})
            raise
        else:
            save(folder / "supervisor.json", {"phase": phase, "status": "COMPLETE", "at": utc(),
                 "wall_s": time.perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=tuple(CAPS))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run(args.phase)
    else:
        supervise(args.phase)
