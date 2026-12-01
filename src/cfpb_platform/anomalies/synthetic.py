"""Synthetic spike evaluation.

Real anomalies have no labels, so we make some. Into the settled history of
every scored series, inject spikes of known size and duration, score them
with each method, and count what each method catches.

- Size: a multiplier on the day's normal level. A x2 spike adds about one
  normal day's worth of complaints. The added count is Poisson((m - 1) x level),
  where level is that weekday's mean over the previous 4 weeks.
- Duration: 1, 3 or 7 consecutive days.
- Placement: events are spaced at least SPACING days apart, so one event never
  sits inside another's baseline window.

The two methods have different score scales, so comparing them at the same z
would be unfair. Each method's threshold is instead set to give the same
false-positive rate on the clean (uninjected) data, and the methods are then
compared on recall. Clean days can hold real anomalies, so "false positive"
here means "flagged on a day we didn't inject", an upper bound on the true FPR.

Metrics are per series-day:
- recall: injected days flagged / injected days
- precision: flagged injected days / all flagged days in that pass
- fpr: flagged uninjected days / uninjected days
Plus event recall: events with at least one flagged day / events.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .baseline import score

SIZES = (1.5, 2.0, 3.0, 5.0)
DURATIONS = (1, 3, 7)
SPACING = 91          # > the 84-day STL window, so events don't contaminate each other
WARMUP = 84           # first day either method can score
VOLUME_BUCKETS = ((2, 5), (5, 20), (20, 100), (100, 1000), (1000, float("inf")))


def bucket_label(mean_per_day: float) -> str:
    for lo, hi in VOLUME_BUCKETS:
        if lo <= mean_per_day < hi:
            return f"{lo}-{hi}/day" if hi != float("inf") else f"{lo}+/day"
    return f"<{VOLUME_BUCKETS[0][0]}/day"


def weekday_level(y: np.ndarray, t: int, weeks: int = 4) -> float:
    vals = [y[t - 7 * k] for k in range(1, weeks + 1) if t - 7 * k >= 0 and np.isfinite(y[t - 7 * k])]
    return float(np.mean(vals)) if vals else 0.0


def inject(y: np.ndarray, start: int, duration: int, multiplier: float,
           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(spiked copy of y, boolean mask of injected days). Levels use the clean series."""
    out = np.asarray(y, dtype=float).copy()
    mask = np.zeros(len(y), dtype=bool)
    for t in range(start, min(start + duration, len(y))):
        if not np.isfinite(y[t]):
            continue
        extra = rng.poisson(max(multiplier - 1.0, 0.0) * weekday_level(y, t))
        out[t] = y[t] + extra
        mask[t] = True
    return out, mask


def event_starts(n: int, eligible: np.ndarray, duration: int, rng: np.random.Generator) -> list[int]:
    """Spaced event start positions inside the scoreable range."""
    first = WARMUP + int(rng.integers(0, SPACING))
    starts = []
    for s in range(first, n - duration + 1, SPACING):
        if eligible[s:s + duration].all():
            starts.append(s)
    return starts


def threshold_at_fpr(z_clean: list[np.ndarray], fpr: float) -> float:
    """The z above which `fpr` of clean scoreable days fall."""
    allz = np.concatenate([z[np.isfinite(z)] for z in z_clean]) if z_clean else np.array([])
    if allz.size == 0:
        return float("inf")
    return float(np.quantile(allz, 1.0 - fpr))


@dataclass
class Tally:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0
    events: int = 0
    events_hit: int = 0

    def add(self, other: "Tally") -> None:
        for k in ("tp", "fn", "fp", "tn", "events", "events_hit"):
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def metrics(self) -> dict:
        def ratio(a, b):
            return round(a / b, 4) if b else None
        return {"recall": ratio(self.tp, self.tp + self.fn),
                "precision": ratio(self.tp, self.tp + self.fp),
                "fpr": ratio(self.fp, self.fp + self.tn),
                "event_recall": ratio(self.events_hit, self.events),
                "injected_days": self.tp + self.fn, "events": self.events}


def affected(n: int, mask: np.ndarray, window: int = WARMUP) -> np.ndarray:
    """Days whose score can change after injecting `mask`: the days themselves and the next `window`."""
    out = np.zeros(n, dtype=bool)
    for t in np.flatnonzero(mask):
        out[t:min(t + window + 1, n)] = True
    return out


def tally_pass(y_clean: np.ndarray, z_clean: np.ndarray, eligible: np.ndarray, method: str,
               threshold: float, size: float, duration: int, rng: np.random.Generator) -> Tally:
    """Inject one spike config into one series and count hits."""
    n = len(y_clean)
    tally = Tally()
    y = y_clean.copy()
    injected = np.zeros(n, dtype=bool)
    starts = event_starts(n, eligible, duration, rng)
    for s in starts:
        y, m = inject(y, s, duration, size, rng)
        injected |= m
    if not starts:
        return tally

    # Only days near an injection can score differently; everything else reuses the clean score.
    redo = affected(n, injected) & eligible
    _, z_new = score(y, method, only=redo)
    z = np.where(redo, z_new, z_clean)
    scoreable = eligible & np.isfinite(z)
    flagged = scoreable & (z >= threshold)

    tally.tp = int((flagged & injected).sum())
    tally.fn = int((scoreable & injected & ~flagged).sum())
    tally.fp = int((flagged & ~injected).sum())
    tally.tn = int((scoreable & ~injected & ~flagged).sum())
    for s in starts:
        window = slice(s, s + duration)
        if (scoreable[window] & injected[window]).any():
            tally.events += 1
            tally.events_hit += int(flagged[window].any())
    return tally


@dataclass
class EvalResult:
    method: str
    threshold: float
    rows: list[dict] = field(default_factory=list)   # one per (size, duration, bucket) + overall rows


def _clean_scores(args) -> np.ndarray:
    y, eligible, method = args
    _, z = score(y, method, only=eligible)
    return np.where(eligible, z, np.nan)


def _series_tallies(args) -> dict[tuple[float, int], Tally]:
    """Every (size, duration) pass for one series. Seeded per series, so results don't
    depend on how the work is split across processes."""
    y, z_clean, eligible, method, threshold, sizes, durations, seed = args
    rng = np.random.default_rng(seed)
    return {(size, duration): tally_pass(y, z_clean, eligible, method, threshold, size, duration, rng)
            for size in sizes for duration in durations}


def _map(fn, items: list, workers: int) -> list:
    if workers <= 1 or len(items) < 2:
        return [fn(x) for x in items]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (workers * 4))))


def evaluate(series_y: list[np.ndarray], means: list[float], eligible: np.ndarray, method: str,
             target_fpr: float = 0.005, seed: int = 7,
             sizes=SIZES, durations=DURATIONS, workers: int = 1) -> EvalResult:
    """Score `method` on spikes injected into every series. `means` sets each series' volume bucket.

    STL refits once per scored day, so `workers` > 1 spreads series across processes.
    """
    z_clean = _map(_clean_scores, [(y, eligible, method) for y in series_y], workers)
    thr = threshold_at_fpr(z_clean, target_fpr)

    per_series = _map(_series_tallies, [
        (y, zc, eligible, method, thr, tuple(sizes), tuple(durations), seed * 100_003 + i)
        for i, (y, zc) in enumerate(zip(series_y, z_clean))], workers)

    result = EvalResult(method, round(thr, 3))
    for size in sizes:
        for duration in durations:
            by_bucket: dict[str, Tally] = {}
            for tallies, mean in zip(per_series, means):
                by_bucket.setdefault(bucket_label(mean), Tally()).add(tallies[(size, duration)])
            overall = Tally()
            for b, t in sorted(by_bucket.items()):
                overall.add(t)
                result.rows.append({"method": method, "size": size, "duration": duration,
                                    "bucket": b, **t.metrics()})
            result.rows.append({"method": method, "size": size, "duration": duration,
                                "bucket": "all", **overall.metrics()})
    return result
