from __future__ import annotations

import json
import math
import sys
from collections import OrderedDict
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import pytest

import batch_invariance
from batch_invariance import approx, check


def identity(batch: list[Any]) -> list[Any]:
    return batch


def test_public_names() -> None:
    for name in batch_invariance.__all__:
        assert getattr(batch_invariance, name)


def test_empty_input_is_inconclusive_without_calls() -> None:
    def fail(batch: list[int]) -> list[int]:
        raise AssertionError("not called")

    report = check(fail, [])
    assert (report.status, report.records) == ("inconclusive", 0)
    assert [run.batches for run in report.runs] == [0, 0, 0]


def test_single_batch_size_compares_nothing() -> None:
    assert check(identity, [1], batch_sizes=(1,)).status == "inconclusive"


def test_report_shape() -> None:
    data = json.loads(check(identity, [1, 2], batch_sizes=(2, 1)).to_json())
    assert data == check(identity, [1, 2], batch_sizes=(2, 1)).to_dict()
    assert list(check(identity, []).to_dict())[:2] == ["schema_version", "tool"]
    assert (data["schema_version"], data["tool"]) == (1, "batch-invariance")
    assert data["baseline_size"] == 2
    assert [run["batch_size"] for run in data["runs"]] == [2, 1]


def test_call_count_and_fresh_lists() -> None:
    batches: list[list[int]] = []

    def keep(batch: list[int]) -> list[int]:
        batches.append(batch)
        return list(batch)

    check(keep, range(5), batch_sizes=(2, 3), copy_inputs=False)
    assert len(batches) == 3 + 3 + 2
    assert len({id(batch) for batch in batches}) == len(batches)


def test_copy_inputs_false_passes_original_objects() -> None:
    record: list[int] = []

    def mutate(batch: list[list[int]]) -> list[int]:
        for item in batch:
            item.append(0)
        return [0] * len(batch)

    check(mutate, [record], batch_sizes=(1,), check_repeat=False, copy_inputs=False)
    assert record == [0]


def test_iterable_consumed_once() -> None:
    def records() -> Iterator[int]:
        yield from (1, 2, 3)

    assert check(identity, records()).records == 3


@pytest.mark.parametrize("result", [None, 1, {1}, iter([1])])
def test_non_sequence_result(result: object) -> None:
    report = check(lambda batch: result, [1])  # type: ignore[arg-type, return-value]
    assert report.status == "inconclusive"
    assert report.runs[0].errors[0].kind == "non_sequence"
    assert report.runs[0].errors[0].type == type(result).__name__


def test_error_examples_are_capped_but_counted() -> None:
    def fail(batch: list[int]) -> list[int]:
        raise KeyError

    run = check(fail, range(4), batch_sizes=(1,), max_examples=1).runs[0]
    assert (len(run.errors), run.error_count) == (1, 4)


def test_alignment_issues_with_no_examples_still_make_variant() -> None:
    report = check(lambda batch: [], [1], max_examples=0)
    assert report.status == "variant"
    assert report.runs[0].alignment_issues == ()
    assert report.runs[0].alignment_issue_count == 1


def test_base_exception_propagates() -> None:
    def stop(batch: list[int]) -> list[int]:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        check(stop, [1])


def test_difference_takes_precedence_over_error() -> None:
    def processor(batch: list[int]) -> list[int]:
        if len(batch) == 3:
            raise ValueError
        return [len(batch)] * len(batch)

    assert check(processor, range(3), batch_sizes=(1, 2, 3)).status == "variant"


@pytest.mark.parametrize("second", ["raise", "short"])
def test_repeat_that_fails_or_misaligns_is_nondeterministic(second: str) -> None:
    calls = 0

    def flaky(batch: list[int]) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            if second == "raise":
                raise OSError
            return []
        return batch

    report = check(flaky, [1, 2], batch_sizes=(2,))
    assert (report.nondeterministic, report.repeat_differences) == (True, 2)


@pytest.mark.parametrize("keyed", [False, True])
def test_reused_output_objects_are_detected(keyed: bool) -> None:
    buffers: dict[int, dict[str, int]] = {}

    def reuse(batch: list[int]) -> list[dict[str, int]]:
        out = []
        for x in batch:
            buffer = buffers.setdefault(x, {})
            buffer.update(id=x, size=len(batch))
            out.append(buffer)
        return out

    kwargs: dict[str, Any] = {}
    if keyed:
        kwargs = {"key_input": lambda x: x, "key_output": lambda out: out["id"]}
    report = check(reuse, [1, 2], batch_sizes=(1, 2), **kwargs)
    assert report.status == "variant"
    assert report.runs[1].different_indices == (0, 1)


def test_uncopyable_output_is_kept_by_reference() -> None:
    class Uncopyable:
        def __deepcopy__(self, memo: object) -> Uncopyable:
            raise TypeError("no copy")

    value = Uncopyable()
    report = check(lambda batch: [value] * len(batch), [1, 2], batch_sizes=(1, 2))
    assert report.status == "invariant"


def test_check_repeat_false_skips_repeat() -> None:
    calls = 0

    def counter(batch: list[int]) -> list[int]:
        nonlocal calls
        calls += 1
        return [calls]

    report = check(counter, [1], batch_sizes=(1,), check_repeat=False)
    assert calls == 1
    assert not report.nondeterministic


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        (1, True, False),
        (1, 1.0, False),
        (math.nan, float("nan"), True),
        (math.nan, 1.0, False),
        (complex(math.nan, 1), complex(math.nan, 1), True),
        (Decimal("NaN"), Decimal("NaN"), True),
        ([1, (2.0,)], [1, (2.0,)], True),
        ([1], [1, 2], False),
        ((1,), [1], False),
        ({1: "a"}, {True: "a"}, False),
        ({(1,): 2}, {(1,): 2}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ({"a": 1}, {"b": 1}, False),
        ({1}, {True}, False),
        ({float("nan")}, {float("nan")}, True),
        (frozenset({(1.0,)}), frozenset({(1,)}), False),
        ("a", "a", True),
        (None, None, True),
    ],
)
@pytest.mark.parametrize("equal", [None, approx()])
def test_equality(a: object, b: object, same: bool, equal: Any) -> None:
    def processor(batch: list[int]) -> list[object]:
        return [a if len(batch) == 1 else b for _ in batch]

    report = check(processor, [0, 1], batch_sizes=(1, 2), equal=equal)
    assert report.status == ("invariant" if same else "variant")


def test_approx_tolerances() -> None:
    assert approx(rel=0.0, abs=0.5)(1.0, 1.4)
    assert approx(rel=0.5)(1.0, 1.4)
    assert not approx()(1.0, 1.4)
    assert approx()(math.inf, math.inf)
    assert not approx(abs=1)(1, 2)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"rel": -1}, ValueError),
        ({"abs": math.nan}, ValueError),
        ({"rel": math.inf}, ValueError),
        ({"rel": True}, TypeError),
        ({"abs": "1"}, TypeError),
    ],
)
def test_approx_invalid(kwargs: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        approx(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"batch_sizes": ()}, ValueError),
        ({"batch_sizes": (0,)}, ValueError),
        ({"batch_sizes": (-1,)}, ValueError),
        ({"batch_sizes": (2, 2)}, ValueError),
        ({"batch_sizes": (True,)}, TypeError),
        ({"batch_sizes": (1.0,)}, TypeError),
        ({"batch_sizes": 1}, TypeError),
        ({"batch_sizes": "1"}, TypeError),
        ({"equal": 1}, TypeError),
        ({"key_input": str}, ValueError),
        ({"key_output": str}, ValueError),
        ({"key_input": 1, "key_output": 1}, TypeError),
        ({"check_repeat": 1}, TypeError),
        ({"copy_inputs": None}, TypeError),
        ({"max_records": 0}, ValueError),
        ({"max_records": 1.5}, TypeError),
        ({"max_examples": -1}, ValueError),
        ({"max_examples": True}, TypeError),
    ],
)
def test_invalid_arguments_before_processing(
    kwargs: dict[str, Any], error: type[Exception]
) -> None:
    def records() -> Iterator[int]:
        raise AssertionError("consumed")
        yield 1

    with pytest.raises(error):
        check(identity, records(), **kwargs)


def test_malformed_processor_and_records() -> None:
    with pytest.raises(TypeError):
        check(None, [1])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check(identity, 1)  # type: ignore[call-overload, arg-type]


@pytest.mark.parametrize(
    ("records", "key", "error"),
    [([1, 1], lambda x: x, ValueError), ([1], lambda x: [x], TypeError)],
)
def test_bad_input_keys(records: list[int], key: Any, error: type[Exception]) -> None:
    def fail(batch: list[int]) -> list[int]:
        raise AssertionError("not called")

    with pytest.raises(error):
        check(fail, records, key_input=key, key_output=key)


def test_keys_are_type_strict() -> None:
    report = check(identity, [1, True, 1.0], key_input=lambda x: x, key_output=lambda x: x)
    assert report.status == "invariant"


@pytest.mark.parametrize("name", ["equal", "key_input", "key_output"])
def test_callback_exceptions_propagate(name: str) -> None:
    def boom(*args: object) -> Any:
        raise LookupError(name)

    kwargs: dict[str, Any] = {name: boom}
    if name != "equal":
        kwargs = {"key_input": str, "key_output": str} | kwargs
    with pytest.raises(LookupError):
        check(identity, [1], **kwargs)


def test_equal_must_return_bool() -> None:
    with pytest.raises(TypeError, match="must return a bool"):
        check(identity, [1], equal=lambda a, b: 1)  # type: ignore[arg-type, return-value]


@pytest.mark.parametrize(
    ("records", "sizes"), [([1], (1, 8, 32)), ([1, 2, 3], (8, 32)), ([1, 2, 3], (3, 4))]
)
def test_identical_partitions_are_inconclusive(records: list[int], sizes: tuple[int, ...]) -> None:
    assert check(identity, records, batch_sizes=sizes).status == "inconclusive"


@pytest.mark.parametrize("sizes", [(8, 2), (2, 8), (8, 32, 1)])
def test_one_differing_partition_is_enough(sizes: tuple[int, ...]) -> None:
    assert check(identity, [1, 2, 3], batch_sizes=sizes).status == "invariant"


def _nan() -> float:
    return float("nan")


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ({_nan(): 2, _nan(): 2}, {_nan(): 1, _nan(): 2}),
        ({_nan(), _nan(), (_nan(),)}, {_nan(), (_nan(),), (_nan(),)}),
        (OrderedDict(a=1, b=2), OrderedDict(b=2, a=1)),
    ],
)
def test_no_false_invariant_for_nan_keys_and_order(a: object, b: object) -> None:
    report = check(
        lambda batch: [a if len(batch) == 1 else b for _ in batch],
        [0, 1],
        batch_sizes=(1, 2),
        check_repeat=False,
    )
    assert report.status == "variant"


def test_huge_max_records() -> None:
    assert check(identity, [1, 2], max_records=sys.maxsize).records == 2
