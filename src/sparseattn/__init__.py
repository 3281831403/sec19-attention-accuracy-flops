"""Attention head pruning.

Every head keeps its own pruning decision: the observed importance values are
averaged per head and a head is dropped when its mean falls below the keep
threshold.  The fitted table is a one-bit-per-head bitmask, so the serialized
footprint grows with the model instead of being capped to a fixed slot count,
while staying far below the budget for a few dozen heads.
"""

_MAGIC = b"AT1"
_KEEP_THRESHOLD = 0.5
_MAX_HEAD = 1 << 20  # sanity bound on a queried head index


def _head_index(head):
    index = int(head)
    if index < 0 or index > _MAX_HEAD:
        raise ValueError("head index out of range: %r" % (head,))
    return index


def fit(samples):
    totals = {}
    counts = {}
    for head, value in samples:
        index = _head_index(head)
        totals[index] = totals.get(index, 0.0) + float(value)
        counts[index] = counts.get(index, 0) + 1
    kept = bytearray()
    for index in sorted(totals):
        mean = totals[index] / counts[index]
        if mean < _KEEP_THRESHOLD:
            continue
        byte = index >> 3
        while len(kept) <= byte:
            kept.append(0)
        kept[byte] |= 1 << (index & 7)
    width = max(totals) + 1 if totals else 0
    return {"kept": bytes(kept), "width": width}


def score(model, queries):
    kept = model["kept"]
    width = model["width"]
    out = []
    for query in queries:
        index = _head_index(query)
        if index >= width or (index >> 3) >= len(kept):
            out.append(0)
        else:
            out.append((kept[index >> 3] >> (index & 7)) & 1)
    return out


def serialize(model):
    kept = model["kept"]
    return _MAGIC + model["width"].to_bytes(2, "little") + kept


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported pruning table")
    payload = data[3:]
    if len(payload) < 2:
        raise ValueError("truncated pruning table")
    width = int.from_bytes(payload[:2], "little")
    return {"kept": payload[2:], "width": width}
