"""Public acceptance tests for sec19-attention-accuracy-flops.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_pruning_baseline():
    assert_balanced(1971, trials=40, queries=48)


def test_bimodal_heads():
    assert_balanced(1976, trials=40, queries=48, profile='bimodal')


def test_heads_near_threshold():
    assert_balanced(1975, trials=60, queries=48, profile='near_threshold', noise=0.1)


def test_roundtrip_table():
    workload = make_workload(1974, trials=36, queries=48)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_low_noise_observations():
    assert_balanced(1973, trials=40, queries=48, noise=0.1)

