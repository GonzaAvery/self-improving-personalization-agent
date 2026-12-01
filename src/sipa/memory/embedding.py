"""Deterministic hashed embeddings. Spec §11.10.

This is a bag-of-tokens hash, not a semantic model of English. It exists so
hybrid recall and the pgvector column have a reproducible vector with no API.
"""

from __future__ import annotations

import hashlib
import math

DIMS = 64


def hashed_embedding(text: str, dims: int = DIMS) -> list[float]:
    vector = [0.0] * dims
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))
