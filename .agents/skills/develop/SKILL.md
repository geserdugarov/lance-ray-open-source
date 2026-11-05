---
name: develop
description: Implement and validate changes to Lance-Ray's Python APIs, Ray workers, tests, dependencies, CI, and documentation. Use when developing changes in this repository.
---

# Developer skill — Lance-Ray

Lance-Ray is a Python integration layer over Ray Data and pylance (`import
lance`). Lance owns storage, index algorithms, and transactional commits;
this repository owns task planning, worker reconstruction, argument forwarding,
and result collection. Read [CONTRIBUTING.md](../../../CONTRIBUTING.md),
`pyproject.toml`, and the affected implementation and tests before editing.

## Find the owner

| Surface | Implementation | Existing tests |
|---|---|---|
| Public API and orchestration | `lance_ray/__init__.py`, `lance_ray/io.py` | `tests/test_basic_read_write.py` |
| Reads, projection, blobs, row metadata | `lance_ray/datasource.py` | `tests/test_basic_read_write.py`, `tests/test_blob.py`, `tests/test_blob_v2.py` |
| Segment-scoped vector search and flat fallback | `lance_ray/search.py`, `lance_ray/pool.py` | `tests/test_distributed_search.py`, `tests/test_search_distance_semantics.py`, `tests/test_search_hamming.py` |
| Fragment writes and final commit | `lance_ray/fragment.py`, `lance_ray/datasink.py`, `lance_ray/pandas.py` | `tests/test_fragment.py`, `tests/test_basic_read_write.py` |
| Scalar/vector indexing and optimization | `lance_ray/index.py`, `lance_ray/field_path.py` | `tests/test_distributed_indexing.py`, `tests/test_fragment_distribution.py`, `tests/test_vector_index_options.py` |
| Predicate deletes | `lance_ray/delete.py` | `tests/test_delete.py` |
| Compaction planning and execution | `lance_ray/compaction.py` | `tests/test_distributed_compaction.py` |
| Column addition and row alignment | `lance_ray/io.py` | `tests/test_add_columns_from.py`, `tests/test_basic_read_write.py` |
| Namespace credentials and base paths | `lance_ray/utils.py` plus callers | Namespace cases in the integration tests, base-path cases in `tests/test_basic_read_write.py` |

## Environment and validation

Python must satisfy `>=3.10,<3.14`; Ruff targets Python 3.10. PR CI runs on
Python 3.10. Use the checked-in environment with uv:

```bash
uv sync --frozen --extra dev --extra docs
uv run --frozen ruff check
uv run --frozen ruff format --check .
uv run --frozen mypy
uv run --frozen pytest tests/test_basic_read_write.py -vv
```

Choose the test file for the changed surface. Run `uv run --frozen pytest -v`
for changes spanning worker execution, commit handling, or shared utilities.
For documentation, check links and examples; build the user guide with
`uv run --frozen mkdocs build -f docs/mkdocs.yml --site-dir /tmp/lance-ray-site`.
Documentation-only changes do not require a Ray integration run.

The Makefile's `lint`, `typecheck`, `fix`, `build`, and `test` targets depend on `lock`,
which runs `uv lock`. Use the direct commands above when validating without
refreshing dependencies. For intentional dependency changes, update
`pyproject.toml` and `uv.lock` together and test the resulting environment.
Report the command, installed versions, and actual blocker if a check cannot
run; do not silently convert a failure into a skip.

`tests/conftest.py` owns the session-wide Ray instance and worker setup hook.
It starts an isolated local cluster by default; `RAY_TEST_ADDRESS` selects an
existing cluster. Reuse this fixture instead of adding competing `ray.init()`
and `ray.shutdown()` fixtures. Container-specific patches belong in
`tests/_ray_test_support.py`, which must remain importable by worker processes.

## Distributed execution contracts

- Send serializable URIs, version numbers, fragment IDs, schemas, and namespace
  configuration to workers. Reconstruct native dataset handles and namespace
  clients there. `utils.py` caches namespace connections per process and adapts
  pylance's namespace keyword arguments; keep that compatibility logic central.
- Trace each new option from public signature through planning, worker dataset
  open, native operation, and final commit. Support URI and namespace paths
  where the affected API exposes them; namespace properties may be `None`.
  Read/index/compaction entry points require a URI or a complete namespace
  identity. Write validation has distinct create/overwrite and append rules.
- Keep write and publication phases separate. Fragment writers return metadata;
  the driver publishes the collected result. A failed worker must prevent the
  success path from committing a partial result. Preserve `read_version` and
  the appropriate `Overwrite`, `Append`, `Merge`, or index operation.
- Follow each operation's snapshot through dispatch. Read tasks capture a
  numeric version. Search and optional remote vector training serialize the
  opened dataset. Fragment index workers reopen the URI at its latest version.
  `add_columns` resolves an omitted read version before launching workers.
- Release owned Ray resources on failures. Index builds kill their actors.
  Search and predicate deletes can borrow a process-wide multiprocessing pool.
  The caller controls the lifetime of a borrowed pool.
- Keep Arrow batches on workers. Collect fragment/index metadata on the driver,
  not full data tables. For grouped column merges, account for an entire
  fragment being materialized on one worker.

## Distributed scans and search

- `read_lance` assigns whole fragments to Ray Data read tasks. Keep the
  projection, filter, manifest version, namespace configuration and external
  base access consistent between planning and worker scans. Compare the
  multiset of row identities and values with one native scan at that version.
- Check the locked Python scanner before designing around a Lance core API.
  Pylance 15 has `scanner(fragments=...)` and `index_segments`. Size-bounded
  `plan_splits` and worker `fragment_slices` require newer bindings.
- `vector_search` assigns each index segment to one indexed task and groups
  uncovered fragments separately for flat scoring. Check the global top-k
  against a single-snapshot baseline, including an uncovered append, filter,
  metric and projection. Account for the fallback worker's materialized table.

## Index changes

`_VECTOR_INDEX_TYPES` is the accepted distributed vector family list. Do not
infer support from a newer Lance checkout. Check the worker build and segment
commit APIs in the installed pylance version.

`create_index` trains global IVF centroids and, for PQ families, a PQ codebook.
It currently retrains even when model arguments are supplied. Workers receive
object-store references through `_put_vector_index_artifacts_in_object_store`
and resolve them locally. Preserve the shared RaBitQ model for `IVF_RQ`, the
resolved partition and subvector counts, and training option forwarding.
Phase 1 runs on the driver by default. When `training_ray_remote_args` is
set, one Ray training task receives the pinned dataset.

Keep segment count independent of actor count. Preserve contiguous runs of
fragment IDs, one batch per idle actor, and one selected result per batch on
retry. Vector and supported scalar builds return `create_index_uncommitted`
results to one driver call to `commit_existing_index_segments`. Failed segment
replacement must preserve the published index. The shared-UUID metadata merge
is a legacy path for other scalar configurations. `optimize_indices` delegates
to pylance on the driver.

Use `tests/test_vector_index_options.py` for forwarding, object-store,
actor dispatch and retry tests. Use multiple fragments in integration tests and
assert query results or recall against an exact baseline when changing search
behavior; successful index creation alone does not establish correctness.

## Arrow, blobs, and row identity

- Preserve schema and field metadata across Arrow/pandas conversion, including
  fixed-size vector dimensions. Use `pd_to_arrow` and existing conversion paths
  rather than identifying pandas objects by `__dataframe__` alone.
- `_rowaddr` encodes `(fragment_id << 32) | row_offset`; `_rowid` is a separate
  concept. `merge_columns_from` sorts by address within each fragment and
  requires all rows of every included fragment. Missing whole fragments may
  be null-filled when `require_full_coverage=False`. Test reordered input and
  coverage errors when changing alignment.
- Blob reads use native `blob_handling="all_binary"` by default on a schema
  with blob fields. Preserve projection, null versus empty bytes, explicitly
  requested row IDs and named Arrow extension metadata.
- Base path ID 0 belongs to the dataset root. Normalize `initial_bases` before
  serialization, preserve assigned IDs through write and commit, and reject
  duplicates. `base_store_params` contains runtime connection options; it is
  separate from persisted base-path registration.

## Changes, docs, and commits

Use Conventional Commit subjects (`feat:`, `fix:`, `docs:`, `perf:`, `test:`,
`build:`, `ci:`, `style:`, `chore:`). Keep each commit focused on one purpose.

Update relevant public docstrings, `docs/src/` examples, and contributor
architecture notes when behavior changes. Verify signatures against source:
older docstrings can describe a different pylance default. Describe current
invariants in comments; put the before/after story in the review description.

Keep Python 3.10 compatibility, existing API argument names, and return types.
Use focused tests in the owning module and parameterize equivalent cases.
Avoid unrelated formatting, dependency upgrades, or speculative abstractions.
For release work, keep `pyproject.toml`, `lance_ray/__init__.py`,
`.bumpversion.toml`, and the package entry in `uv.lock` consistent.
