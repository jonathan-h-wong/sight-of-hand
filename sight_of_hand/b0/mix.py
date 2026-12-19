"""Dataset mixtures and resumable LR schedules for the M3 trainers (scripts/b0/train_b0.py, scripts/pair/train_pair.py).

Sources: "name=path[,name=path...]" or a plain path (one source called dexycb, the old behaviour). Pixal3D's
StandardDatasetBase takes a JSON dict of named roots and tags each instance (root, key, name), so a mixture is one
dataset; reweight() then resamples the instance list so each source's share of an epoch is its weight (sources smaller
than their share repeat; the epoch is sized so that the source with the most samples per unit weight is drawn exactly
once and none is subsampled). Weights: "name=w,...", missing names 0 weight
is an error, not a silent drop.

Schedules (multiplier on the base LR, a function of the global step, so a resumed run with a larger --steps continues
where it stopped):
  cosine  warmup, then cosine to 0 at --steps (the old one: extending --steps jumps the LR)
  wsd     warmup, constant, then linear decay to 0 over --decay-steps starting at --decay-start
          (no --decay-start: constant forever; chunked training sets it only for the last chunk)
"""
import math
from collections import defaultdict

import numpy as np


def parse_sources(spec):
    """'a=/x,b=/y' -> {'a': '/x', 'b': '/y'}; '/x' -> {'dexycb': '/x'}."""
    if spec is None:
        return {}
    items = [s for s in str(spec).split(",") if s]
    if len(items) == 1 and "=" not in items[0]:
        return {"dexycb": items[0]}
    out = {}
    for s in items:
        k, v = s.split("=", 1)
        out[k] = v
    return out


def parse_weights(spec, names):
    if not spec:
        return {n: 1.0 for n in names}
    w = {k: float(v) for k, v in (s.split("=", 1) for s in spec.split(",") if s)}
    missing = [n for n in names if n not in w]
    if missing:
        raise SystemExit(f"--mix-weights has no weight for sources {missing}")
    return {n: w[n] for n in names}


def plan(groups, weights, total=None, seed=0):
    """groups: {name: [items]} -> resampled list with weight-proportional shares; total defaults to sum of sizes."""
    names = [n for n in groups if weights.get(n, 0) > 0 and len(groups[n])]
    wsum = sum(weights[n] for n in names)
    # default epoch: large enough that every source is drawn at least once in full (no sample is ever left out)
    total = total or int(math.ceil(max(len(groups[n]) * wsum / weights[n] for n in names)))
    rng = np.random.default_rng(seed)
    out, stats = [], {}
    for n in names:
        k = max(int(round(total * weights[n] / wsum)), len(groups[n]))
        g = groups[n]
        idx = np.r_[rng.permutation(len(g)), rng.choice(len(g), k - len(g))].astype(int)  # all once, then draws
        out.extend(g[i] for i in idx)
        stats[n] = {"available": len(g), "drawn": k, "share": round(weights[n] / wsum, 4),
                    "epochs_per_mix_epoch": round(k / len(g), 3)}
    perm = rng.permutation(len(out))
    return [out[i] for i in perm], stats


def reweight_instances(ds, weights, seed=0):
    """Pixal3D dataset: resample ds.instances (and ds.loads, kept aligned) by source name (instance[2])."""
    loads = getattr(ds, "loads", None)
    groups = defaultdict(list)
    for i, inst in enumerate(ds.instances):
        groups[inst[2]].append(i)
    idx, stats = plan(groups, weights, seed=seed)
    ds.instances = [ds.instances[i] for i in idx]
    if loads is not None:
        ds.loads = [loads[i] for i in idx]
    return stats


def lr_multiplier(schedule, warmup, steps, decay_start=None, decay_steps=0, hold=0):
    def cosine(s):
        if s < hold:
            return 0.0
        w = min(1.0, (s - hold + 1) / max(warmup, 1))
        return w * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))

    def wsd(s):
        if s < hold:
            return 0.0
        w = min(1.0, (s - hold + 1) / max(warmup, 1))
        if decay_start is None or s < decay_start:
            return w
        return w * max(0.0, 1.0 - (s - decay_start) / max(decay_steps, 1))

    return {"cosine": cosine, "wsd": wsd}[schedule]
