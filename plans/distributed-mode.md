# Distributed mode for Lance-Ray

This plan proposes size-bounded Ray Data reads and recoverable scalar and
vector index builds. Both need a retained source snapshot and an explicit
assignment for each worker. Reads can split a fragment into physical row
ranges. An index build assigns whole fragments because they are the unit
of segment coverage.

The starting point is Lance-Ray `2fd48cf`, locked to pylance 15.0.0. In
the companion Lance range `0be7b72ad..4c14b2335`, the architecture notes
describe the native APIs at `0be7b72ad`, including the split planner.
The final commit proposes recovery and distributed query checks.
[Current Ray workflows](docs/00-overview.md) · [Lance distributed operations](https://github.com/geserdugarov/lance-open-source/blob/3b551df446f3f25a8451b704f2e933511b5a8484/plans/docs/06-distributed-current-state.md) · [Companion distributed-mode plan](https://github.com/geserdugarov/lance-open-source/blob/4c14b233541de4ec8b31ea11e05e070bb85c2329/plans/distributed-mode.md)

## Plan and execute a projected scan

Today `LanceDatasource.get_read_tasks` groups fragments by count. One
large fragment can dominate a read even with idle Ray workers. When the
supported pylance exposes both split planning and slice execution, let a
caller request a target in physical rows or estimated bytes. Keep the
existing whole-fragment behavior for existing calls. The following example
exercises the native Python API from the companion checkout. Its loop runs
locally over a table with `id` and `score` columns.

```python
import lance


def read_splits(uri, max_rows):
    source = lance.dataset(uri)
    version = source.version
    options = {
        "columns": ["id", "score"],
        "filter": "score >= 0.9",
        "with_row_id": True,
    }
    splits = source.scanner(**options).plan_splits(max_rows=max_rows)
    for slices in splits:
        worker = lance.dataset(uri, version=version)
        yield from worker.scanner(fragment_slices=slices, **options).to_reader()
```

- **Driver.** Build the planning scanner with the user's projection, bound
  predicate and fragment scope. Native `plan_splits(max_rows=..., max_bytes=...)`
  keeps candidate fragments the predicate cannot rule out. It packs small
  fragments together and can cut an oversized fragment. Each slice carries
  `fragment_id`, `row_offset` and `row_count`. Deleted rows occupy physical
  offsets. The byte estimate uses the recorded sizes of base files containing
  projected or filter fields, prorated by physical rows. One row can exceed
  the byte target. [Native split planner](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/rust/lance/src/dataset/scanner/split.rs)
- **Worker.** Bind one split to a read task. Carry the planned table identity,
  version, manifest, namespace and per-base access through the existing
  reconstruction path. Apply `fragment_slices` and the same predicate on that
  snapshot. Stream the scanner batches with the existing blob and row-metadata
  handling. Physical row counts overestimate live, filtered results. Report
  unknown Ray row counts until an exact count is available. [Ray datasource](../lance_ray/datasource.py)
- **Query scope.** Bind time-dependent values once as literals. The native
  planner rejects volatile expressions, legacy storage, existing row masks
  or slices and operations with whole-query semantics such as limit, offset,
  sorting, aggregates, pagination, nearest and full-text search. Keep a
  whole-query execution path for those operations. For an ordered merge,
  put equal sort keys in different fragments and across a page boundary.
  Use the reference Rust scanner's whole-snapshot cursor pages as the
  ordering baseline. Resume worker progress from the runner's assignments.
  [Native pagination](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/rust/lance/src/dataset/scanner/pagination_exec.rs)
- **Acceptance.** Use a large fragment, several small appends, a deletion
  and a scalar index covering only part of the table. Check a full read,
  restricted fragments, an indexed predicate, a residual predicate and an
  empty result. Compare the multiset of row IDs **and projected values**
  with one native scan at the same version. Append between planning and
  execution and repeat the comparison. Measure time spent in planning and
  worker scans, output batches and peak worker memory. Sum each worker's
  `scalar_index_evaluations` counter when available to identify repeated
  index work as the number of splits grows.

## Recover and publish an index build

The current vector builder shares its training model and can retry a
failed actor batch while the driver lives. The supported scalar families
also publish returned segments directly. Fragment workers reopen the URI at
its latest version, and the chosen attempts live in driver memory. Extend
the existing build and commit stages in the following order.
[Current build protocol](docs/05-distributed-vector-index-creation.md)

1. **Pin the input.** Resolve the table, branch and manifest version once,
   retain the snapshot with a job-owned tag and record the keyed field ID, intended
   fragment set, type, metric and training parameters. Persist the shared
   models or durable references and digests before dispatch. Have workers
   reopen the recorded snapshot and verify the identity, including on
   recovery if a branch name was deleted and recreated. A Ray object
   reference alone expires with its owner.
2. **Select one attempt per group.** Preserve contiguous fragment assignments
   and bound in-flight work with `num_workers`. Give each attempt a fresh
   segment UUID and persist the successful attempts' native metadata. Verify
   the source, field and model, distinct UUIDs, disjoint incoming coverage
   and the exact union of intended fragments. Preserve the previous index
   until the complete replacement is ready.
3. **Publish once.** Persist the selected UUIDs and the publication intent,
   then have a single publisher call `commit_existing_index_segments`. On
   a lost acknowledgement, reconcile the selected UUIDs with retained
   manifest history before retrying. If the history is inconclusive, leave
   the job pending reconciliation. Record the committed version and check
   effective coverage there, accounting for retained segments after a partial
   replacement. Physical merging is a separate optional operation requiring
   compatible models. [Native segment publication](https://github.com/geserdugarov/lance-open-source/blob/4c14b233541de4ec8b31ea11e05e070bb85c2329/plans/docs/05-distributed-vector-index-creation.md)
4. **Exercise recovery.** Kill a worker after its files are written, run
   competing attempts for one group, restart the driver, and lose a commit
   acknowledgement followed by another table commit. Verify one logical
   publication and the selected coverage. Repeat with a concurrent append
   and a fragment rewrite. Compare a scalar indexed predicate with a scan at
   the published version. On native builds exposing `include_coverage_gaps`,
   inspect missing eligible rows as well as fragment coverage for vector
   indices. Account for overlay replay separately.

## Search and index maintenance

- **Search.** Reuse the current segment-owned `vector_search` and its flat
  fallback as the baseline. Add an uncovered append and a changed vector
  inside a covered fragment. The latter needs row-level fallback. The Lance
  reference's Rust `resolve_vector_target` identifies stale addresses as
  well as uncovered fragments. Use a whole-snapshot native query when the
  available binding cannot represent that scope. Match filter placement,
  metric, refinement and the tie policy before truncating to global top-k.
  Compare returned row IDs and distances with exact search at the same
  version, and measure recall@k for approximate indices. [Ray search](../lance_ray/search.py) · [Native retrieval scope](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/rust/lance/src/dataset/retrieval/snapshot.rs)
- **Payloads.** Measure candidate transfer with wide columns. With the
  newer public `take_row_ids` API, return logical `_rowid` and distance
  through the merge, then fetch the winning payloads on the pinned dataset
  in ranked order with `missing_row_policy="error"`. Exercise stable IDs,
  ties and multiple Arrow chunks. [Python row-ID take](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/python/python/lance/dataset.py)
- **Optimization.** Today `optimize_indices` calls pylance on the driver.
  To distribute it, serialize the native `OptimizeIndices.plan` work,
  execute its build tasks followed by its merge tasks, and pass the
  selected results and original options to `OptimizeIndices.commit`. For
  bounded consolidation, drop one required result and verify publication
  fails. Exercise a vector append and a bounded JSON path index on a
  native version supporting its backing scalar family. Compare committed
  results with a scan over the same snapshot. [Native optimizer tests](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/python/python/tests/test_optimize.py)

Compare one, two and four workers on the same snapshot and query set.
Report scan and build throughput, p95 search latency, candidate bytes and
peak memory on both the driver and workers. Record segment count alongside
worker count so query fan-out is visible in the comparison.
