"""Frozen result objects."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class BatchError:
    """A batch whose processor call produced no usable result."""

    batch_index: int
    kind: Literal["exception", "non_sequence"]
    type: str


@dataclass(frozen=True)
class AlignmentIssue:
    """Outputs of a batch that could not be matched to its records."""

    kind: Literal["length_mismatch", "missing_output", "duplicate_output", "unexpected_output"]
    batch_index: int
    record_index: int | None
    expected: int
    actual: int


@dataclass(frozen=True)
class Run:
    """Results for one batch size."""

    batch_size: int
    batches: int
    compared: int
    different: int
    different_indices: tuple[int, ...]
    errors: tuple[BatchError, ...]
    error_count: int
    alignment_issues: tuple[AlignmentIssue, ...]
    alignment_issue_count: int


@dataclass(frozen=True)
class InvarianceReport:
    """The outcome of :func:`batch_invariance.check`."""

    records: int
    baseline_size: int
    nondeterministic: bool
    repeat_differences: int
    runs: tuple[Run, ...]
    status: Literal["invariant", "variant", "inconclusive"]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        body = asdict(self)
        body["runs"] = [
            {
                **run,
                "different_indices": list(run["different_indices"]),
                "errors": list(run["errors"]),
                "alignment_issues": list(run["alignment_issues"]),
            }
            for run in body["runs"]
        ]
        return {"schema_version": 1, "tool": "batch-invariance", **body}

    def to_json(self) -> str:
        """Return the report as deterministic JSON."""
        return json.dumps(
            self.to_dict(), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False
        )
