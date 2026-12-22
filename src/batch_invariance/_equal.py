"""Type-strict structural equality, optionally tolerant for floats."""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable
from decimal import Decimal
from typing import Any


def canonical_key(value: Hashable) -> Any:
    """Return a type-tagged form of a hashable, so that 1, 1.0 and True stay distinct."""
    if isinstance(value, tuple):
        return (type(value), tuple(canonical_key(item) for item in value))
    if isinstance(value, frozenset):
        return (type(value), frozenset(canonical_key(item) for item in value))
    if isinstance(value, float) and math.isnan(value):
        return (type(value), "nan")
    return (type(value), value)


def _equal(a: Any, b: Any, rel: float, abs_: float) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)
    if isinstance(a, complex):
        return all(_equal(x, y, 0.0, 0.0) for x, y in ((a.real, b.real), (a.imag, b.imag)))
    if isinstance(a, Decimal) and (a.is_nan() or b.is_nan()):
        return a.is_nan() and b.is_nan()
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(_equal(x, y, rel, abs_) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        other = {canonical_key(key): value for key, value in b.items()}
        if len(other) != len(b):
            return False  # Several NaN keys cannot be paired up: do not guess.
        if isinstance(a, OrderedDict) and list(map(canonical_key, a)) != list(other):
            return False
        for key, value in a.items():
            tagged = canonical_key(key)
            if tagged not in other or not _equal(value, other[tagged], rel, abs_):
                return False
        return True
    if isinstance(a, set | frozenset):
        return Counter(map(canonical_key, a)) == Counter(map(canonical_key, b))
    result = a == b
    if not isinstance(result, bool):
        raise TypeError(
            f"'==' on {type(a).__name__} did not return a bool; pass an 'equal' function"
        )
    return result


def default_equal(a: Any, b: Any) -> bool:
    """Exact, type-strict, recursive equality with NaN equal to NaN."""
    return _equal(a, b, 0.0, 0.0)


def approx(rel: float = 1e-9, abs: float = 0.0) -> Callable[[Any, Any], bool]:
    """Return an equality function that compares floats with a tolerance.

    Lists, tuples and dict values are compared recursively. Everything else,
    including integers, dict keys and set members, is compared exactly.
    """
    for name, value in (("rel", rel), ("abs", abs)):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be a number")
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be finite and not negative")

    def equal(a: Any, b: Any) -> bool:
        return _equal(a, b, rel, abs)

    return equal
