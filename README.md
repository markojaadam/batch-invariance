# batch-invariance

Test whether processing output changes with batch partitioning.

A batch processor's output for one record should not depend on which other records share the
batch. `check` runs your processor over the same records at several batch sizes and reports the
positions where the outputs differ from those of the first (baseline) size.

Python 3.11 or later, no runtime dependencies.

## Install

    pip install batch-invariance

## Quickstart

```python
from batch_invariance import check


def center(batch):
    mean = sum(batch) / len(batch)
    return [x - mean for x in batch]


report = check(center, [1, 2, 3], batch_sizes=(1, 3))
assert report.status == "variant"
assert report.runs[1].different_indices == (0, 2)

print(report.to_json())
```

## Usage

```
check(processor, records, *, batch_sizes=(1, 8, 32), equal=None, key_input=None,
      key_output=None, check_repeat=True, copy_inputs=True, max_records=10_000, max_examples=5)
approx(rel=1e-9, abs=0.0)
```

- `batch_sizes`: unique positive ints; the first is the baseline. Batches are consecutive slices
  and the last may be partial. At least one size must split the records differently from the
  baseline: a single size, or sizes that all cover every record, compare nothing across
  partitionings and give `inconclusive`.
- `processor` receives a new list per call, deep-copied unless `copy_inputs=False`. With
  `copy_inputs=False` a processor that mutates records mutates your objects.
- Alignment is positional: a batch must return as many outputs as it received records. Give both
  `key_input` and `key_output` to match outputs to records by key within each batch, so that
  reordering is allowed. Input keys must be hashable and unique; `1`, `1.0` and `True` are
  different keys.
- The result of `processor` must be a `collections.abc.Sequence`. Generators, sets and array
  types that are not registered as sequences are reported as errors; convert them to a list.
- Each output is copied with `copy.deepcopy` right after the call that returned it, so a processor
  that reuses and mutates output objects cannot change earlier observations. An output that cannot
  be copied is kept by reference. `key_output` receives the original object.
- The default equality is type-strict and recursive over lists, tuples, dicts and sets, and treats
NaN as equal to NaN. Key order matters only for `OrderedDict`. A dict with several NaN keys is
  never equal. Other objects are compared with `==`, which must return a `bool`;
  otherwise `TypeError` asks you to pass `equal`. Your `equal` must return a `bool` too.
- `approx` returns an `equal` function that applies `math.isclose` to floats inside lists, tuples
  and dict values. Everything else is compared exactly.
- `check_repeat` processes the baseline a second time, right after the first.
- Invalid arguments raise `ValueError` or `TypeError`. Exceptions from `equal`, `key_input`,
  `key_output` or copying records propagate. An `Exception` from `processor` is recorded in the
  report (its class name only) and checking continues.

## Report

`check` returns a frozen `InvarianceReport` with `to_dict()` and `to_json()`. The report contains
counts, record positions (0-based) and type names, never record or output values.
`to_dict()` also has `schema_version` (1) and `tool`.

| Field | Meaning |
| --- | --- |
| `records` | number of input records |
| `baseline_size` | the first batch size |
| `nondeterministic` | the repeated baseline differed from the first one |
| `repeat_differences` | records, out of `records`, whose outcome differed on repeat: unequal output, or a batch whose errors or alignment issues changed |
| `runs` | one entry per batch size, in the given order |
| `status` | `invariant`, `variant` or `inconclusive` |

Each run:

| Field | Meaning |
| --- | --- |
| `batch_size`, `batches` | the size, and the number of batches it produced |
| `compared` | records, out of `records`, that have an aligned output both here and in the baseline; always 0 for the baseline run itself |
| `different` | records, out of `compared`, whose output is not equal to the baseline output |
| `different_indices` | the first `max_examples` of those positions |
| `errors` | first `max_examples` of `batch_index`, `kind` (`exception` or `non_sequence`), `type` (class name of the exception or of the returned object) |
| `error_count` | number of failed batches, out of `batches` |
| `alignment_issues` | first `max_examples` of `kind`, `batch_index`, `record_index`, `expected`, `actual` |
| `alignment_issue_count` | number of alignment issues |

Alignment issue kinds:

| `kind` | `record_index` | `expected` / `actual` | Effect |
| --- | --- | --- | --- |
| `length_mismatch` | `None` | batch length / output length | no record of the batch is compared |
| `missing_output` | the record | 1 / 0 | that record is not compared |
| `duplicate_output` | the record | 1 / number of outputs with its key | that record is not compared |
| `unexpected_output` | `None` | 0 / number of outputs with unknown keys | other records are compared |

`status` is the first rule that applies:

1. `inconclusive` if `nondeterministic`.
2. `variant` if any run has a difference or an alignment issue (including the baseline run), even
   when some other batch failed.
3. `inconclusive` if any batch failed, or no record was compared between two different
   partitionings (this includes empty input, a single record, a single batch size, and sizes that
   are all at least `records`). `compared` can still be above 0 when several sizes give the same
   batches as the baseline.
4. `invariant` otherwise.

`invariant` means only that no difference was seen for these records, sizes and record order.

## Limitations

- No guarantee for stochastic processors. The repeat check runs once and can miss randomness, or
  state that carries over between calls. State that changes after the repeat can show up as
  `variant`.
- No parallel execution; batches are processed one after another.
- No model or network integration.
- Records are never reordered or shuffled, so only consecutive slices are tested.
- Outputs that cannot be deep-copied are kept by reference; a processor that reuses and mutates
  such objects between calls can hide differences.
- Copyable objects without their own `==` compare by identity and will be reported as different,
  even if the processor returns the same instance each time; pass `equal` for them. The same
  applies to NaN stored inside objects that are not lists, tuples, dicts or sets (for example
  dataclass fields).
- Subclasses of list, tuple, dict and set are compared by their contents: extra attributes and
  custom `==` are ignored. Pass `equal` if they matter.
- Very deeply nested or self-referencing outputs raise `RecursionError`.

## Alternatives

- Hand-written pytest parametrization over batch sizes.
- `trainparity`, which is about PyTorch training equivalence.

## Complexity and limits

For `n` records, `processor` is called `ceil(n / size)` times for each batch size, plus
`ceil(n / baseline)` calls for the repeat. Every record is processed once per size (twice for the
baseline with `check_repeat`). Copies of the outputs of at most two passes are held in memory at
once.
`max_records` (default 10,000) limits input: one record more raises `LimitExceeded`, a
`ValueError`. `max_examples` (default 5) limits each example list in a run; the counts are
complete.

## License

MIT
