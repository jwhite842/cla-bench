"""Temporal realism: latency jitter, batch effects, timeouts, monotonic timestamps."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from noise_injection.config import TemporalConfig

Sample = dict[str, Any]

_ISO_FMT = "%Y-%m-%dT%H:%M:%S.%f"


def _parse_ts(ts_str: str) -> datetime:
    ts_str = ts_str.rstrip("Z")
    return datetime.strptime(ts_str, _ISO_FMT).replace(tzinfo=timezone.utc)


def _format_ts(dt: datetime) -> str:
    return dt.strftime(_ISO_FMT)[:-3] + "Z"


def apply_temporal_realism(
    samples: list[Sample],
    rng: np.random.Generator,
    cfg: TemporalConfig,
) -> list[Sample]:
    """Adjust timestamps across the sample list for temporal realism.

    Applies latency jitter, batch-effect spikes, and occasional
    timeout/retry duplicate entries.  Guarantees monotonically
    increasing timestamps.
    """
    if not samples:
        return samples

    base_ts = _parse_ts(samples[0]["timestamp"])
    cursor = base_ts
    enriched: list[Sample] = []

    for idx, sample in enumerate(samples):
        s = copy.deepcopy(sample)

        gap = rng.uniform(cfg.min_gap_seconds, cfg.max_gap_seconds)

        jitter_ms = rng.lognormal(cfg.latency_jitter_mu, cfg.latency_jitter_sigma)
        latency = timedelta(milliseconds=jitter_ms)

        if cfg.batch_effect_period > 0 and idx % cfg.batch_effect_period == 0 and idx > 0:
            latency *= cfg.batch_effect_latency_multiplier

        cursor += timedelta(seconds=gap) + latency
        s["timestamp"] = _format_ts(cursor)
        s.setdefault("_latency_ms", round(jitter_ms, 2))
        enriched.append(s)

        if rng.random() < cfg.timeout_retry_rate:
            retry = copy.deepcopy(s)
            retry_gap = rng.uniform(0.5, 3.0)
            cursor += timedelta(seconds=retry_gap)
            retry["timestamp"] = _format_ts(cursor)
            retry["_is_retry"] = True
            enriched.append(retry)

        if s.get("_retry_storm"):
            n_retries = s.pop("_retry_storm")
            for _ in range(n_retries):
                dup = copy.deepcopy(s)
                storm_gap = rng.uniform(0.2, 1.8)
                cursor += timedelta(seconds=storm_gap)
                dup["timestamp"] = _format_ts(cursor)
                dup["_is_retry_storm"] = True
                enriched.append(dup)

        if s.get("_exact_duplicate"):
            s.pop("_exact_duplicate")
            dup = copy.deepcopy(s)
            dup_gap = rng.uniform(0.5, 10.0)
            cursor += timedelta(seconds=dup_gap)
            dup["timestamp"] = _format_ts(cursor)
            dup["_is_exact_duplicate"] = True
            enriched.append(dup)

    return enriched
