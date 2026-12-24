# Changelog

This project follows [Semantic Versioning](https://semver.org). Before 1.0, minor releases may break the API.

## 0.1.2 - 2026-12-24

- Package metadata: added links to the repository, issues and changelog. No code changes.

## 0.1.1 - 2026-12-22

- Fix: report `inconclusive`, not `invariant`, when no batch size splits the records differently
  from the baseline (for example one record, or sizes that all cover every record).
- Fix: detect changed values under several NaN keys or in sets with several kinds of NaN, and
  changed key order in `OrderedDict` outputs.
- Fix: `max_records=sys.maxsize` or larger no longer raises `ValueError`.
- Outputs of the repeated baseline are no longer kept while the other sizes run.

## 0.1.0 - 2026-12-22

- Initial release: `check`, `approx` and `InvarianceReport`.
  Outputs are deep-copied after each call where possible.
