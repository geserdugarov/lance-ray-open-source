---
name: review
description: Review Lance-Ray changes for correctness, distributed execution, compatibility, resource use, and test coverage. Use when reviewing a patch, commit, or branch in this repository.
---

# Reviewer skill — Lance-Ray

Review the requested diff against its callers and tests. Focus on actionable
correctness, data-integrity, compatibility, and performance defects. For each
finding, give the affected location, trigger, observable consequence, and
severity. Distinguish verified behavior from an untested concern; do not
repeat the patch description or request unrelated refactors.

Lance-Ray owns Python orchestration. Pylance owns physical storage, indexing,
and commit semantics. Ray owns scheduling and execution. Check the actual
versions in `pyproject.toml` and `uv.lock` before assuming an upstream API is
available. Use [CONTRIBUTING.md](../../../CONTRIBUTING.md) for setup and
`lance_ray/__init__.py` for package-level exports.

## Validation evidence

- CI installs the dev extra and runs Ruff, strict mypy and pytest on Python
  3.10. The Makefile also checks formatting. Use the frozen environment when
  checking the versions in `uv.lock`.
- Confirm tests cover the affected execution boundary. Mock-based option tests
  do not establish Ray serialization or native commit correctness; integration
  tests do not replace focused resource-lifecycle assertions.
- Use `tests/conftest.py`'s shared Ray fixture. Separate cluster failures,
  missing native dependencies, skipped compatibility cases, and test failures
  in the review. Do not count a skipped integration test as a passed one.
- For documentation-only changes, verify claims, links, and examples. Build
  `docs/src/` with `uv run --frozen mkdocs build -f docs/mkdocs.yml
  --site-dir /tmp/lance-ray-site`; Ray tests are not required for prose alone.

## Worker and commit boundaries

Trace the complete path: public API → planning → serialization → worker
dataset open → native operation → result validation → publication.

- Options such as `storage_options`, namespace identity, `block_size`, and
  version must reach every applicable dataset open. A driver-only mock can
  miss a broken worker or post-build reopen.
- Workers should reconstruct dataset handles and namespace clients from
  serializable configuration. Credential refresh should continue through
  `get_namespace_kwargs` / `get_write_fragments_kwargs`, not just a captured
  initial credential dictionary.
- A failed worker must prevent publishing the success result. Check both
  raised Ray errors and returned `{"status": "error"}` records. Check actor
  teardown, local pool cleanup and ownership of any borrowed global pool.
- Preserve operation-specific commit semantics and source versions. Reads pin
  a numeric version, but index workers currently reopen latest. A change
  claiming stronger snapshot or retry guarantees needs explicit implementation
  and tests across concurrent updates.
- Streaming writes commit each nonempty batch; earlier batches remain visible
  on later failure. `resume_rows` is a positional skip, not a durable checkpoint
  or duplicate-detection protocol.
- Review memory at the producer and worker boundaries. Avoid driver-wide
  `take_all()` of input data. Collecting per-fragment commit metadata is
  intentional; grouped column merges still materialize a fragment on a worker.

## Distributed scans and search

- Check the worker scanner against the planning snapshot, projection and
  predicate. Compare row IDs and projected values across multiple fragments
  with deletions. A per-task limit, ordering or nearest query needs a global
  merge to give a whole-query result.
- Verify split or fragment-pruning APIs against the installed Python binding.
  For size-bounded splits, check physical row offsets, an oversized fragment
  and several small fragments. Compare the union, including multiplicity,
  with the unsplit scan at the same version.
- For `vector_search`, check segment ownership, indexed-only mode and flat
  fallback on an uncovered append. Compare worker scores on the same metric
  before global truncation. Exercise nested field paths, projections, NaN and
  bit-level Hamming behavior when the patch touches those paths.

## Index protocol

- Check `_VECTOR_INDEX_TYPES`, `_SCALAR_SEGMENT_INDEX_TYPES` and the installed
  pylance APIs together. Check the keyed field and its type, including nested
  paths and distinct fields with the same leaf name.
- All vector shards must receive the same global IVF model and, for PQ, the
  same codebook and subvector count. Check RaBitQ model sharing, sample rate,
  bit width, training placement and worker-side reference resolution.
- Check that `num_segments` controls contiguous fragment groups and
  `num_workers` controls concurrent actors. A retried vector batch contributes
  one winning segment. The driver commits the returned native segments
  directly after all batches succeed.
- Supported scalar families use the same segment publication API. A failed
  segment build must leave the previous index queryable. For legacy scalar
  configurations trace the separate shared-UUID merge and early drop path.
- `optimize_indices` is a driver-side pylance call. A claim of distributed
  optimization, resume support, or automatic cleanup must be backed by code.
- Index tests should use multiple fragments and inspect query results. For
  changes affecting recall, require an exact baseline and a meaningful recall
  assertion, not only an index name or result count.

## Row, schema, and blob correctness

- Keep `_rowid` distinct from `_rowaddr`. Column merges group by `_fragid` and
  sort by `_rowaddr`; row count alone does not prove addresses are unique and
  complete. Check duplicates, wrong offsets, shuffling, and partial coverage
  when the patch changes alignment or validation.
- `require_full_coverage=False` allows missing whole fragments and fills their
  new columns with nulls. It does not permit partial rows within an included
  fragment. Keep schema agreement and commit-conflict handling intact.
- Preserve Arrow field metadata, fixed-size vector shape, nullability, and
  conversion semantics. Native blob scans must preserve requested row IDs,
  distinguish null from empty bytes and honor projection and blob handling.
- Keep base-path IDs consistent between distributed file writes and the
  manifest commit. ID 0 is reserved for the dataset root; duplicate explicit
  and auto-assigned IDs must be rejected. Runtime `base_store_params` must
  remain separate from persisted `initial_bases` metadata.

## Compatibility and scope

Check Python 3.10 syntax and stdlib availability, public signatures, namespace
and URI paths, and return types. Ray private imports and pylance native APIs
deserve focused checks during upgrades. Dependency constraints and `uv.lock`
must agree; release version fields must remain synchronized.

Require documentation changes when public behavior changes. Cite existing
limitations only when the patch exposes or worsens them, unless the request
is an audit. Do not expand the review into new features, unrelated formatting,
or mandatory migrations for an upstream API this project does not use.
