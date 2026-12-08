"""Benchmark harness for sec19-attention-accuracy-flops.

Run it from the repository root:

    python tools/bench.py --scale small
    python tools/bench.py --scale large

It prints the quality metric and the serialized model size for the selected
workload scale.  Standard library only, no network and no wall clock.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sparseattn as mod

QUALITY_MIN = 0.86
SIZE_MAX = 64

import math
import random

HEADS = 48
KEEP_MIN = 0.5


def make_workload(seed, trials=40, queries=48, noise=0.20, heads=HEADS, profile="base"):
    rnd = random.Random(seed)
    if profile == "few_kept":
        means = [rnd.uniform(0.0, 0.45) for _ in range(heads)]
    elif profile == "many_kept":
        means = [rnd.uniform(0.55, 1.0) for _ in range(heads)]
    elif profile == "bimodal":
        means = [rnd.choice([rnd.uniform(0.0, 0.4), rnd.uniform(0.6, 1.0)]) for _ in range(heads)]
    elif profile == "near_threshold":
        means = [max(0.0, min(1.0, 0.5 + rnd.gauss(0.0, 0.15))) for _ in range(heads)]
    else:
        means = [rnd.uniform(0.0, 1.0) for _ in range(heads)]
    samples = []
    for head in range(heads):
        for _ in range(trials):
            observed = means[head] + rnd.gauss(0.0, noise)
            samples.append((head, max(0.0, min(1.0, observed))))
    rnd.shuffle(samples)
    asks = list(range(heads))
    rnd.shuffle(asks)
    asks = asks[:queries]
    truth = [1 if means[head] >= KEEP_MIN else 0 for head in asks]
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    hits = 0
    for pred, want in zip(preds, truth):
        try:
            value = int(pred)
        except (TypeError, ValueError):
            continue
        if value == int(want):
            hits += 1
    return hits / len(truth)


PRED_KIND = "decision"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


SCENARIOS = {
    "small": {'heads': 16, 'trials': 24, 'queries': 16},
    "large": {'heads': 48, 'trials': 40, 'queries': 48},
}


def run(scale):
    workload = make_workload(41908, **SCENARIOS[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = list(mod.score(mod.deserialize(data), workload["queries"]))
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    return quality, len(data)


def main():
    parser = argparse.ArgumentParser(description="quality and size benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args()
    quality, size = run(args.scale)
    print("scale=%s quality=%.4f quality_min=%.2f" % (args.scale, quality, QUALITY_MIN))
    print("scale=%s size=%d size_max=%d" % (args.scale, size, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
