"""Guard-only interventions implemented on the preserved routing simulator."""

import inspect

import numpy as np
from numba import njit

import routing_simulator as archive
from crossed_router import change


DEFAULT, SIZE_CAP, CDF_ONLY, SAMPLED_MEAN, INTEGRATED, SNAPSHOT = range(6)
DRAW_COUNT = 16
CDF_LIMIT = 512
CDF_SEED = 63577
CAP_QUANTILE = .90


def size_cap(bank, offsets):
    """Calibrate on training function P95, weighted by training invocation count."""
    counts = np.diff(offsets)
    if np.any(counts < 1):
        raise ValueError("The size-cap bank must contain each function")
    scores = np.array([
        np.quantile(bank[left:right], .95) for left, right in zip(offsets[:-1], offsets[1:])
    ])
    order = np.argsort(scores, kind="stable")
    rank = int(np.ceil(CAP_QUANTILE * counts.sum()))
    chosen = np.searchsorted(np.cumsum(counts[order]), rank, side="left")
    return scores, float(scores[order[chosen]])


def smaller_cdf(bank, offsets, limit=CDF_LIMIT):
    """Use a locked training-only subsample in the guard's CDF."""
    rng = np.random.default_rng(CDF_SEED)
    pieces, ends = [], [0]
    for left, right in zip(offsets[:-1], offsets[1:]):
        data = bank[left:right]
        if not len(data):
            raise ValueError("The full bank must contain each function")
        if len(data) > limit:
            data = data[np.sort(rng.choice(len(data), limit, replace=False))]
        pieces.append(data)
        ends.append(ends[-1] + len(data))
    return np.concatenate(pieces), np.array(ends, dtype=offsets.dtype)


@njit
def uniform(seed, request, draw, stream):
    """Counter-keyed uniform variate shared across intervention arms."""
    z = (
        np.uint64(seed)
        + np.uint64(request + 1) * np.uint64(0x9E3779B97F4A7C15)
        + np.uint64(draw + 1) * np.uint64(0xD2B74407B1CE6E93)
        + np.uint64(stream + 1) * np.uint64(0xCA5A826395121157)
    )
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return (float(z >> np.uint64(12)) + .5) / 4503599627370496.


@njit
def conditional_residual(group, elapsed, bank, offsets, means, draw):
    left, right = offsets[group], offsets[group + 1]
    first = left + np.searchsorted(bank[left:right], elapsed, side="right")
    if first == right:
        return means[group]
    return bank[first + int(draw * (right - first))] - elapsed


@njit
def remaining_with_fallback(group, elapsed, bank, offsets, prefix, means):
    left, right = offsets[group], offsets[group + 1]
    first = left + np.searchsorted(bank[left:right], elapsed, side="right")
    if first == right:
        return means[group], 1
    return max(0., (prefix[right] - prefix[first]) / (right - first) - elapsed), 0


@njit
def filled_minimum(residuals, queued):
    ordered = np.sort(residuals)
    level = ordered[0]
    for k in range(1, len(ordered)):
        fill = (ordered[k] - level) * k
        if queued < fill:
            return level + queued / k
        queued -= fill
        level = ordered[k]
    return level + queued / len(ordered)


@njit
def sample_waits(now, request, seed, speeds, workers, heads, begins, ids,
                 pending, pending_variance, bank, offsets, means, out):
    """Condition active samples on elapsed service, then fluid-fill queued work."""
    width = heads.shape[1]
    scratch = np.empty(width)
    for j, speed in enumerate(speeds):
        stream = j * (width + 2)
        sigma = np.sqrt(max(0., pending_variance[j]))
        for draw in range(out.shape[1]):
            for k in range(workers[j]):
                scratch[k] = 0.
                event = heads[j, k]
                if event >= 0 and begins[event] <= now:
                    elapsed = (now - begins[event]) * speed
                    u = uniform(seed, request, draw, stream + k)
                    scratch[k] = conditional_residual(ids[event], elapsed, bank, offsets, means, u) / speed
            queued = max(0., pending[j])
            if sigma > 0.:
                u = uniform(seed, request, draw, stream + width)
                v = uniform(seed, request, draw, stream + width + 1)
                gaussian = np.sqrt(-2. * np.log(u)) * np.cos(2. * np.pi * v)
                queued = max(0., queued + sigma * gaussian)
            out[j, draw] = filled_minimum(scratch[:workers[j]], queued / speed)


@njit
def wait_risk(samples, speed, deadline, point_wait, draws, mode):
    if mode == SAMPLED_MEAN:
        return archive.survival(samples, (deadline - draws.mean()) * speed)
    if mode == INTEGRATED:
        total = 0.
        for wait in draws:
            total += archive.survival(samples, (deadline - wait) * speed)
        return total / len(draws)
    return archive.survival(samples, (deadline - point_wait) * speed)


@njit
def veto_override(choice, proposal, risk, original_risk, score, limit, mode):
    if mode == SIZE_CAP and choice != proposal and score > limit:
        return proposal, original_risk, 1
    return choice, risk, 0


def build_kernel(*, separate_estimator=False):
    """Preserve the archive's routing/calendar code and make only guarded edits."""
    calendar = inspect.getsource(archive.estimated_calendar.py_func).split("\n", 1)[1]
    calendar = change(calendar, "    for j in range(len(workers)):",
                      "    active = 0\n    fallbacks = 0\n    for j in range(len(workers)):")
    calendar = change(
        calendar,
        "                residual[k] = remaining_demand(ids[event], elapsed, bank, offsets,\n"
        "                                               prefix, means) / speeds[j]",
        "                work, fallback = remaining_with_fallback(ids[event], elapsed, bank, offsets, prefix, means)\n"
        "                residual[k] = work / speeds[j]\n"
        "                active += 1\n"
        "                fallbacks += fallback",
    )
    calendar += "\n    return active, fallbacks\n"
    decision = inspect.getsource(archive.decide.py_func).split("\n", 1)[1]
    decision = change(decision, "trigger, reduction):",
                      "trigger, reduction, draws, guard_mode, score, limit):")
    decision = change(decision, "survival(samples, (deadline - wait[proposal]) * speeds[proposal])",
                      "wait_risk(samples, speeds[proposal], deadline, wait[proposal], draws[proposal], guard_mode)")
    decision = change(decision, "survival(samples, (deadline - wait[j]) * speeds[j])",
                      "wait_risk(samples, speeds[j], deadline, wait[j], draws[j], guard_mode)")
    decision = change(
        decision, "    return pick, proposal, risk, original_risk, wait[pick]",
        "    pick, risk, veto = veto_override(pick, proposal, risk, original_risk, score, limit, guard_mode)\n"
        "    return pick, proposal, risk, original_risk, wait[pick], veto",
    )
    scope = {"np": np, "survival": archive.survival, "remaining_with_fallback": remaining_with_fallback,
             "wait_risk": wait_risk, "veto_override": veto_override, "sample_waits": sample_waits,
             "CDF_ONLY": CDF_ONLY, "SAMPLED_MEAN": SAMPLED_MEAN, "INTEGRATED": INTEGRATED, "SNAPSHOT": SNAPSHOT}
    exec(compile(calendar, "<revision calendar telemetry>", "exec"), scope)
    scope["estimated_calendar"] = njit(scope["estimated_calendar"])
    exec(compile(decision, "<revision guard decision>", "exec"), scope)
    scope["decide"] = njit(scope["decide"])

    replay = inspect.getsource(archive.replay.py_func).split("\n", 1)[1]
    replay = change(
        replay, "prefix, means, trigger=.005, reduction=.005):",
        "prefix, means, trigger, reduction, guard_mode, scores, limit, cdf, cdf_offsets, variances, seed, k_draws):",
    )
    if separate_estimator:
        # Keep guard decisions and retrospective risk scoring on the full CDF.
        replay = change(replay, "samples = bank[offsets[group]:offsets[group + 1]]",
                        "samples = cdf[cdf_offsets[group]:cdf_offsets[group + 1]]")
    replay = change(replay, "    out = np.empty((n, 10))",
                    "    out = np.zeros((n, 15))\n"
                    "    pending_variance = np.zeros(m)\n"
                    "    draws = np.zeros((m, k_draws))\n"
                    "    sampled = guard_mode == SAMPLED_MEAN or guard_mode == INTEGRATED or guard_mode == SNAPSHOT")
    replay = change(replay, "                            out[event, 9] = 0.",
                    "                            if sampled:\n"
                    "                                pending_variance[j] -= variances[ids[event]]\n"
                    "                            out[event, 9] = 0.")
    replay = change(
        replay, "            estimated_calendar(now, speeds, workers, head, starts, ids,\n"
                "                               pending, bank, offsets, prefix, means, bias, predicted)",
        "            active, fallback = estimated_calendar(now, speeds, workers, head, starts, ids,\n"
        "                                                    pending, bank, offsets, prefix, means, bias, predicted)\n"
        "            out[i, 13] = active\n"
        "            out[i, 14] = fallback",
    )
    replay = change(
        replay, "        action, proposal, risk, proposal_risk, expected = decide(",
        "        risk_samples = cdf[cdf_offsets[group]:cdf_offsets[group + 1]] if guard_mode == CDF_ONLY else samples\n"
        "        if sampled:\n"
        "            sample_waits(now, i, seed, speeds, workers, head, starts, ids, pending, pending_variance,\n"
        "                         bank, offsets, means, draws)\n"
        "        action, proposal, risk, proposal_risk, expected, veto = decide(",
    )
    replay = change(
        replay, "x[i, 4], samples, avail,\n            speeds, workers, scales, weights, method, guard, trigger, reduction)",
        "x[i, 4], risk_samples, avail,\n"
        "            speeds, workers, scales, weights, method, guard, trigger, reduction,\n"
        "            draws, guard_mode, scores[group], limit)",
    )
    replay = change(replay, "        truth[action, k] = end",
                    "        out[i, 10] = veto\n"
                    "        if guard_mode == SNAPSHOT:\n"
                    "            out[i, 11] = wait_risk(samples, speeds[action], x[i, 4], expected, draws[action], SAMPLED_MEAN)\n"
                    "            out[i, 12] = wait_risk(samples, speeds[action], x[i, 4], expected, draws[action], INTEGRATED)\n"
                    "        truth[action, k] = end")
    replay = change(replay, "                out[i, 9] = 1.",
                    "                if sampled:\n"
                    "                    pending_variance[action] += variances[group]\n"
                    "                out[i, 9] = 1.")
    exec(compile(replay, "<revision guard replay>", "exec"), scope)
    return njit(nogil=True)(scope["replay"])
