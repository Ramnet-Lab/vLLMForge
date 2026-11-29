"""Mandatory, reproducible holdout policy; also usable without GPU dependencies."""

import hashlib
import math

VALIDATION_SPLIT = 0.2
SPLIT_SEED = 3407
MIN_ROWS = 5


def split_indices(texts):
    """Keep exact duplicates out and make membership independent of input order."""
    keys = []
    seen = set()
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Dataset row {index + 1} has no training text")
        digest = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if digest in seen:
            raise ValueError("Dataset contains duplicate text; remove duplicates before the 80/20 split")
        seen.add(digest)
        order = hashlib.sha256(f"{SPLIT_SEED}:{digest}".encode()).hexdigest()
        keys.append((order, index, digest))
    if len(keys) < MIN_ROWS:
        raise ValueError("At least 5 distinct examples are required for the mandatory 80/20 split")
    keys.sort()
    count = math.ceil(len(keys) * VALIDATION_SPLIT)
    validation, train = keys[:count], keys[count:]
    manifest = {
        "version": 1,
        "validation_split": VALIDATION_SPLIT,
        "split_seed": SPLIT_SEED,
        "source_rows": len(keys),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_sha256": [row[2] for row in train],
        "validation_sha256": [row[2] for row in validation],
    }
    return [row[1] for row in train], [row[1] for row in validation], manifest
