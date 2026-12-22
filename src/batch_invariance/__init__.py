"""Test whether processing output changes with batch partitioning."""

from batch_invariance._core import LimitExceeded, check
from batch_invariance._equal import approx
from batch_invariance._report import AlignmentIssue, BatchError, InvarianceReport, Run

__all__ = [
    "AlignmentIssue",
    "BatchError",
    "InvarianceReport",
    "LimitExceeded",
    "Run",
    "approx",
    "check",
]
