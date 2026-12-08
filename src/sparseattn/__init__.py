"""Attention head pruning (initial implementation).

Importance is aggregated into a fixed number of resident slots, so the pruning
table keeps a constant footprint whatever the model size.
"""

_SLOTS = 16
_MAGIC = b"AT0"


def fit(samples):
    totals = [0.0] * _SLOTS
    counts = [0] * _SLOTS
    for head, value in samples:
        slot = int(head) % _SLOTS
        totals[slot] += float(value)
        counts[slot] += 1
    codes = bytearray()
    for slot in range(_SLOTS):
        mean = totals[slot] / counts[slot] if counts[slot] else 0.0
        if mean < 0.0:
            mean = 0.0
        elif mean > 1.0:
            mean = 1.0
        codes.append(int(round(mean * 255.0)))
    return {"codes": bytes(codes)}


def score(model, queries):
    codes = model["codes"]
    out = []
    for query in queries:
        slot = int(query) % _SLOTS
        out.append(1 if codes[slot] / 255.0 >= 0.5 else 0)
    return out


def serialize(model):
    return _MAGIC + model["codes"]


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported pruning table")
    return {"codes": data[3:]}
