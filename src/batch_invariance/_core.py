"""Run a processor over several batch partitionings and compare the outputs."""

from __future__ import annotations

import copy
import sys
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Generic, Literal, TypeVar

from batch_invariance._equal import canonical_key, default_equal
from batch_invariance._report import AlignmentIssue, BatchError, InvarianceReport, Run

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class LimitExceeded(ValueError):
    """A documented limit was exceeded."""


@dataclass(frozen=True)
class _Pass(Generic[OutputT]):
    """Everything observed while processing all records once at one batch size."""

    batches: int
    outputs: dict[int, OutputT]  # record index -> aligned output
    errors: tuple[BatchError, ...]
    issues: tuple[AlignmentIssue, ...]


def _type_name(value: object) -> str:
    return type(value).__name__.encode("utf-8", "backslashreplace").decode("utf-8")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate(
    processor: object,
    batch_sizes: object,
    callbacks: dict[str, object],
    flags: dict[str, object],
    max_records: object,
    max_examples: object,
) -> tuple[int, ...]:
    if not callable(processor):
        raise TypeError("processor must be callable")
    for name, callback in callbacks.items():
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable or None")
    if (callbacks["key_input"] is None) != (callbacks["key_output"] is None):
        raise ValueError("key_input and key_output must be given together")
    for name, flag in flags.items():
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool")
    for name, limit, lowest in (("max_records", max_records, 1), ("max_examples", max_examples, 0)):
        if not _is_int(limit):
            raise TypeError(f"{name} must be an int")
        assert isinstance(limit, int)
        if limit < lowest:
            raise ValueError(f"{name} must be at least {lowest}")
    if not isinstance(batch_sizes, Sequence) or isinstance(batch_sizes, str | bytes):
        raise TypeError("batch_sizes must be a sequence of ints")
    sizes = tuple(batch_sizes)
    if not all(_is_int(size) for size in sizes):
        raise TypeError("batch_sizes must contain only ints")
    if not sizes or any(size < 1 for size in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("batch_sizes must be unique positive ints, at least one")
    return sizes


def _input_keys(
    records: Sequence[InputT], key_input: Callable[[InputT], Hashable]
) -> list[Hashable]:
    keys = [canonical_key(key_input(record)) for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError("input keys must be unique")
    return keys


def _snapshot(output: OutputT) -> OutputT:
    """Copy an output so that later processor calls cannot change what was observed."""
    try:
        return copy.deepcopy(output)
    except Exception:
        return output  # Not copyable: compare the object itself.


def _run_pass(
    processor: Callable[[list[InputT]], Sequence[OutputT]],
    records: Sequence[InputT],
    size: int,
    keys: list[Hashable] | None,
    key_output: Callable[[OutputT], Hashable] | None,
    copy_inputs: bool,
) -> _Pass[OutputT]:
    outputs: dict[int, OutputT] = {}
    errors: list[BatchError] = []
    issues: list[AlignmentIssue] = []
    starts = range(0, len(records), size)
    for batch_index, start in enumerate(starts):
        batch = list(records[start : start + size])
        indices = range(start, start + len(batch))
        if copy_inputs:
            batch = copy.deepcopy(batch)
        try:
            result = processor(batch)
            if not isinstance(result, Sequence):
                errors.append(BatchError(batch_index, "non_sequence", _type_name(result)))
                continue
            produced = tuple(result)
        except Exception as exc:
            errors.append(BatchError(batch_index, "exception", _type_name(exc)))
            continue
        snapshots = tuple(_snapshot(output) for output in produced)

        if keys is None or key_output is None:
            if len(produced) != len(indices):
                issues.append(
                    AlignmentIssue(
                        "length_mismatch", batch_index, None, len(indices), len(produced)
                    )
                )
            else:
                outputs.update(zip(indices, snapshots, strict=True))
            continue

        output_keys = [canonical_key(key_output(output)) for output in produced]
        counts = Counter(output_keys)
        by_key = dict(zip(output_keys, snapshots, strict=True))
        for index in indices:
            count = counts[keys[index]]
            if count == 1:
                outputs[index] = by_key[keys[index]]
            else:
                kind: Literal["missing_output", "duplicate_output"] = (
                    "missing_output" if count == 0 else "duplicate_output"
                )
                issues.append(AlignmentIssue(kind, batch_index, index, 1, count))
        expected = {keys[index] for index in indices}
        unexpected = sum(key not in expected for key in output_keys)
        if unexpected:
            issues.append(AlignmentIssue("unexpected_output", batch_index, None, 0, unexpected))
    return _Pass(len(starts), outputs, tuple(errors), tuple(issues))


def _compare(equal: Callable[[OutputT, OutputT], bool], a: OutputT, b: OutputT) -> bool:
    result: Any = equal(a, b)
    if not isinstance(result, bool):
        raise TypeError("equal must return a bool")
    return result


def _repeat_differences(
    first: _Pass[OutputT],
    second: _Pass[OutputT],
    records: int,
    size: int,
    equal: Callable[[OutputT, OutputT], bool],
) -> int:
    """Count records whose outcome differs between two passes at the same batch size."""
    changed_batches = {
        item.batch_index for item in set(first.errors).symmetric_difference(second.errors)
    } | {item.batch_index for item in set(first.issues).symmetric_difference(second.issues)}
    count = 0
    for index in range(records):
        if index // size in changed_batches:
            count += 1
        elif index in first.outputs and index in second.outputs:
            count += not _compare(equal, first.outputs[index], second.outputs[index])
    return count


def check(
    processor: Callable[[list[InputT]], Sequence[OutputT]],
    records: Iterable[InputT],
    *,
    batch_sizes: Sequence[int] = (1, 8, 32),
    equal: Callable[[OutputT, OutputT], bool] | None = None,
    key_input: Callable[[InputT], Hashable] | None = None,
    key_output: Callable[[OutputT], Hashable] | None = None,
    check_repeat: bool = True,
    copy_inputs: bool = True,
    max_records: int = 10_000,
    max_examples: int = 5,
) -> InvarianceReport:
    """Check that a record's output does not depend on how records are batched.

    The first batch size is the baseline that all other sizes are compared with.
    ``processor`` is called once per batch; exceptions it raises are recorded.
    Exceptions from ``equal``, ``key_input``, ``key_output`` and input copying
    propagate to the caller.
    """
    sizes = _validate(
        processor,
        batch_sizes,
        {"equal": equal, "key_input": key_input, "key_output": key_output},
        {"check_repeat": check_repeat, "copy_inputs": copy_inputs},
        max_records,
        max_examples,
    )
    items = list(islice(records, min(max_records + 1, sys.maxsize)))
    if len(items) > max_records:
        raise LimitExceeded(f"more than max_records={max_records} records")
    keys = None if key_input is None else _input_keys(items, key_input)
    same: Callable[[OutputT, OutputT], bool] = default_equal if equal is None else equal

    baseline_size = sizes[0]
    baseline = _run_pass(processor, items, baseline_size, keys, key_output, copy_inputs)
    repeat_differences = 0
    if check_repeat:
        # Not bound to a name, so that the repeated outputs are freed before the other sizes.
        repeat_differences = _repeat_differences(
            baseline,
            _run_pass(processor, items, baseline_size, keys, key_output, copy_inputs),
            len(items),
            baseline_size,
            same,
        )

    runs: list[Run] = []
    for position, size in enumerate(sizes):
        current = baseline
        compared: list[int] = []
        if position:
            current = _run_pass(processor, items, size, keys, key_output, copy_inputs)
            compared = sorted(baseline.outputs.keys() & current.outputs.keys())
        different = [
            index
            for index in compared
            if not _compare(same, baseline.outputs[index], current.outputs[index])
        ]
        runs.append(
            Run(
                batch_size=size,
                batches=current.batches,
                compared=len(compared),
                different=len(different),
                different_indices=tuple(different[:max_examples]),
                errors=current.errors[:max_examples],
                error_count=len(current.errors),
                alignment_issues=current.issues[:max_examples],
                alignment_issue_count=len(current.issues),
            )
        )

    nondeterministic = repeat_differences > 0
    status: Literal["invariant", "variant", "inconclusive"]
    if nondeterministic:
        status = "inconclusive"
    elif any(run.different or run.alignment_issue_count for run in runs):
        status = "variant"
    elif any(run.error_count for run in runs) or not any(
        run.compared and min(run.batch_size, len(items)) != min(baseline_size, len(items))
        for run in runs
    ):
        # Sizes that both cover all records give the same batches, so comparing them says
        # nothing about batching. Also covers empty input and a single batch size.
        status = "inconclusive"
    else:
        status = "invariant"
    return InvarianceReport(
        records=len(items),
        baseline_size=baseline_size,
        nondeterministic=nondeterministic,
        repeat_differences=repeat_differences,
        runs=tuple(runs),
        status=status,
    )
