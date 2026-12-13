"""Minimal pure-stdlib linear algebra used by the Cox model."""

from __future__ import annotations

from typing import Sequence


class SingularMatrix(ValueError):
    """Raised when a matrix cannot be inverted."""


def zeros(n: int, m: int | None = None) -> list[list[float]]:
    m = n if m is None else m
    return [[0.0] * m for _ in range(n)]


def identity(n: int) -> list[list[float]]:
    out = zeros(n)
    for i in range(n):
        out[i][i] = 1.0
    return out


def mat_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(a[i][j] * v[j] for j in range(len(v))) for i in range(len(a))]


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(u, v))


def outer(u: Sequence[float], v: Sequence[float]) -> list[list[float]]:
    return [[x * y for y in v] for x in u]


def inverse(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse with partial pivoting."""
    n = len(a)
    if n == 0:
        raise SingularMatrix("empty matrix")
    aug = [list(map(float, a[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise SingularMatrix("matrix is singular")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor:
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def solve(a: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    return mat_vec(inverse(a), b)
