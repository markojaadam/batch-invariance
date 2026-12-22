from __future__ import annotations

import random

import pytest

from batch_invariance import AlignmentIssue, LimitExceeded, approx, check


def center(batch: list[int]) -> list[float]:
    return [x - sum(batch) / len(batch) for x in batch]


def double(batch: list[int]) -> list[int]:
    return [x * 2 for x in batch]


def rows(batch: list[int]) -> list[tuple[int, int]]:
    return [(x, x * 10) for x in batch]


def first(value: tuple[int, int]) -> int:
    return value[0]


def test_ac01_example_is_variant_and_pure_map_is_invariant() -> None:
    report = check(center, [1, 2, 3], batch_sizes=(1, 3))
    assert report.status == "variant"
    assert report.runs[1].different_indices == (0, 2)
    assert (report.runs[1].compared, report.runs[1].different) == (3, 2)
    pure = check(double, [1, 2, 3])
    assert pure.status == "invariant"
    assert [run.compared for run in pure.runs] == [0, 3, 3]


def test_ac02_final_partial_batch() -> None:
    seen: list[list[int]] = []

    def record(batch: list[int]) -> list[int]:
        seen.append(list(batch))
        return batch

    report = check(record, range(5), batch_sizes=(1, 2), check_repeat=False)
    assert seen[5:] == [[0, 1], [2, 3], [4]]
    assert report.runs[1].batches == 3
    assert report.runs[1].compared == 5

    def size_tag(batch: list[int]) -> list[int]:
        return [len(batch)] * len(batch)

    partial = check(size_tag, range(5), batch_sizes=(2, 5))
    assert partial.runs[1].different_indices == (0, 1, 2, 3, 4)
    partial = check(size_tag, range(5), batch_sizes=(1, 2))
    assert partial.runs[1].different_indices == (0, 1, 2, 3)


def test_ac03_keyed_reorder_is_invariant_positional_reorder_is_variant() -> None:
    def backwards(batch: list[int]) -> list[tuple[int, int]]:
        return rows(batch)[::-1]

    keyed = check(backwards, [1, 2, 3], batch_sizes=(1, 3), key_input=lambda x: x, key_output=first)
    assert keyed.status == "invariant"
    assert keyed.runs[1].compared == 3
    positional = check(backwards, [1, 2, 3], batch_sizes=(1, 3))
    assert positional.status == "variant"
    assert positional.runs[1].different_indices == (0, 2)


@pytest.mark.parametrize(
    ("kind", "change", "issue", "compared"),
    [
        ("missing", lambda out: out[1:], ("missing_output", 0, 0, 1, 0), 2),
        ("duplicate", lambda out: [*out, out[0]], ("duplicate_output", 0, 0, 1, 2), 2),
        ("unexpected", lambda out: [*out, (99, 0)], ("unexpected_output", 0, None, 0, 1), 3),
    ],
)
def test_ac04_keyed_alignment_issues(kind, change, issue, compared) -> None:  # type: ignore[no-untyped-def]
    def processor(batch: list[int]) -> list[tuple[int, int]]:
        return change(rows(batch)) if len(batch) == 3 else rows(batch)  # type: ignore[no-any-return]

    report = check(
        processor, [1, 2, 3], batch_sizes=(1, 3), key_input=lambda x: x, key_output=first
    )
    run = report.runs[1]
    assert report.status == "variant", kind
    assert run.alignment_issues == (AlignmentIssue(*issue),)
    assert run.alignment_issue_count == 1
    assert run.compared == compared


def test_ac04_wrong_length_leaves_whole_batch_unaligned() -> None:
    def processor(batch: list[int]) -> list[int]:
        return batch[1:] if len(batch) == 3 else batch

    report = check(processor, [1, 2, 3], batch_sizes=(1, 3))
    assert report.status == "variant"
    assert report.runs[1].compared == 0
    assert report.runs[1].alignment_issues == (AlignmentIssue("length_mismatch", 0, None, 3, 2),)


def test_ac05_error_at_one_size_is_inconclusive_and_others_are_reported() -> None:
    def processor(batch: list[int]) -> list[int]:
        if len(batch) == 2:
            raise RuntimeError("secret")
        return batch

    report = check(processor, range(4), batch_sizes=(1, 2, 4))
    assert report.status == "inconclusive"
    failed, fine = report.runs[1], report.runs[2]
    assert (failed.compared, failed.error_count) == (0, 2)
    assert (failed.errors[0].kind, failed.errors[0].type) == ("exception", "RuntimeError")
    assert (fine.compared, fine.different, fine.error_count) == (4, 0, 0)
    assert "secret" not in report.to_json()


def test_ac06_counter_is_nondeterministic_and_seeded_processor_passes_repeat() -> None:
    calls = 0

    def counter(batch: list[int]) -> list[int]:
        nonlocal calls
        calls += 1
        return [calls] * len(batch)

    report = check(counter, [1, 2, 3], batch_sizes=(1, 3))
    assert report.nondeterministic
    assert report.repeat_differences == 3
    assert report.status == "inconclusive"

    def seeded(batch: list[int]) -> list[float]:
        return [random.Random(x).random() for x in batch]

    stable = check(seeded, [1, 2, 3], batch_sizes=(1, 3))
    assert not stable.nondeterministic
    assert stable.status == "invariant"


def test_ac07_approx() -> None:
    def noisy(batch: list[int]) -> list[dict[str, list[float]]]:
        return [{"v": [x + len(batch) * 1e-12]} for x in batch]

    assert check(noisy, [1, 2], batch_sizes=(1, 2)).status == "variant"
    assert check(noisy, [1, 2], batch_sizes=(1, 2), equal=approx()).status == "invariant"


def test_ac07_array_like_equality_raises() -> None:
    class Array:
        def __eq__(self, other: object) -> list[bool]:  # type: ignore[override]
            return [True, True]

    def processor(batch: list[int]) -> list[Array]:
        return [Array() for _ in batch]

    with pytest.raises(TypeError, match="pass an 'equal' function"):
        check(processor, [1])
    assert check(processor, [1, 2], equal=lambda a, b: True).status == "invariant"


def test_ac07_mutating_processor_is_isolated() -> None:
    records = [[1], [2]]

    def mutate(batch: list[list[int]]) -> list[int]:
        for item in batch:
            item.append(0)
        out = [len(item) for item in batch]
        batch.clear()
        return out

    assert check(mutate, records).status == "invariant"
    assert records == [[1], [2]]


def test_ac07_limits() -> None:
    with pytest.raises(LimitExceeded):
        check(double, range(4), max_records=3)
    assert check(double, range(3), max_records=3).records == 3
    report = check(center, range(20), batch_sizes=(1, 4), max_examples=2)
    assert report.runs[1].different == 20
    assert len(report.runs[1].different_indices) == 2


def test_ac07_determinism() -> None:
    reports = [check(center, [1, 2, 3], batch_sizes=(1, 3)).to_json() for _ in range(2)]
    assert reports[0] == reports[1]
