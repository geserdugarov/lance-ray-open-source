# Reading Lance datasets with Ray

## `read_lance`

`lance_ray.read_lance` returns a Ray Dataset. Each read task opens the
planned Lance version, scans its assigned fragments, or with `split_options`
its planned row ranges, with the requested columns and filter, and yields
Arrow batches. This query reads the `id` and `score` columns at a specific
version and returns the ten highest-scoring events with a score of at least
0.9.

```python
from pathlib import Path

import lance
import lance_ray as lr

uri = str(Path("events.lance").resolve())
version = lance.dataset(uri).version
events = lr.read_lance(
    uri,
    dataset_options={"version": version},
    columns=["id", "score"],
    filter="score >= 0.9",
    scanner_options={"batch_size": 4096},
    concurrency=2,
)
top_events = events.sort("score", descending=True).take(10)
```

| Argument | Scope |
| --- | --- |
| `uri` | Object-store URI or absolute path on a filesystem mounted at the same location on every worker. A catalog lookup uses `namespace_impl` and `table_id` together in place of the URI, with optional `namespace_properties`. |
| `storage_options`, `base_store_params` | Table storage options and per-base options for access to registered external storage. |
| `dataset_options` | Options for the planning dataset open. Set `version` here to select a snapshot. |
| `fragment_ids` | A nonempty list restricts the scan to matching fragments. Omitting it or passing `None` adds no fragment restriction. An empty list currently selects the same rows as `None`, with or without `split_options`, and emits a `FutureWarning`; see the note below. |
| `columns`, `filter` | Projection and SQL predicate for the native scanner. An explicit argument takes precedence over the same key in `scanner_options`. |
| `scanner_options` | Worker scanner options, such as `batch_size` or `with_row_id`. Each scanner runs over its assigned group. |
| `with_metadata` | Adds the physical row address `_rowaddr` and its fragment ID `_fragid`. Request Lance row identity `_rowid` separately with `scanner_options={"with_row_id": True}`. |
| `ray_remote_args`, `concurrency` | Ray task resources and maximum number of concurrently running read tasks. |
| `override_num_blocks` | Requested Ray output block count. Without `split_options`, the datasource assigns whole fragments to its read tasks. |
| `split_options` | Sizes read tasks with Lance's split planner. See [Sizing read tasks](#sizing-read-tasks). |

!!! warning "`fragment_ids=[]` will select zero rows"
    `read_lance(fragment_ids=[])` currently selects the same rows as
    `fragment_ids=None`, with or without `split_options`, and emits a
    `FutureWarning`. A future release will treat an empty list as an empty
    selection and return zero rows, as native Lance does for
    `scanner(fragments=[])`. To read all fragments in current and future
    releases, omit `fragment_ids` or pass `None`. Where a computed empty list
    should mean "no fragments", skip the read until that release, because `[]`
    still selects the same rows as `None` today.

Without `split_options`, a limit or sort supplied in `scanner_options` applies
to each worker scanner; with `split_options`, Lance refuses them. For one limit
or ordering over the distributed result, apply the operation to
the returned Ray Dataset. For nearest-neighbor queries, `lance_ray.vector_search`
assigns indexed and uncovered data to workers and merges their candidates
into one ranked result. [Distributed vector search](distributed-indexing.md#distributed-vector-search)

## Sizing read tasks

By default, the datasource groups whole fragments into at most as many read
tasks as Ray's requested parallelism, without looking at their row counts. With
fewer fragments than that, it plans fewer tasks, and one large fragment is
always one read task. Set `split_options` to let Lance size the tasks instead:

```python
events = lr.read_lance(
    uri,
    columns=["id", "score"],
    filter="score >= 0.9",
    split_options={"max_rows": 1_000_000},
)
```

The options are passed to `LanceScanner.plan_splits`, and each split it
returns becomes one read task that scans its ranges of physical rows with
`fragment_slices`. Lance packs consecutive small fragments into one task, cuts
a large fragment into several, and drops fragments that index metadata shows
the filter cannot match. Planning reads the manifest and index metadata and
does not evaluate the filter.

| `split_options` | Read tasks |
| --- | --- |
| `{"max_rows": n}` | At most `n` physical rows each. Deleted rows and rows the filter removes count toward `n`. |
| `{"max_bytes": n}` | A share of at most `n` bytes, prorated by physical rows, of the sizes of the base data files holding a projected or filtered column. Overlay and deletion files are not counted. A task holds at least one row, so a one-row task can exceed `n`. |
| Both keys | Both caps apply. |
| `{}` | One task per fragment the filter cannot rule out. |

The requested parallelism and `override_num_blocks` do not change how many
tasks are planned. Because a task's ranges include deleted and filtered-out
rows, its row count is unknown until it runs, and the driver does not count
rows while planning. `fragment_ids` restricts the planned fragments, and
`default_scan_options` in `dataset_options` apply to planning and to the
worker scans alike. A default fragment scope, set with `fragments` or
`with_fragments`, applies only to planning; each worker scans just its planned
slices.

Lance refuses to plan splits when scanning them separately could return other
rows than one scan, including a `limit`, `offset`, ordering, `nearest` or
full-text query in `scanner_options`, legacy (v1) storage, and a filter
calling a function such as `now()`. The refusal is raised from `read_lance`.
There is no fallback to whole fragments. `split_options` requires a pylance
with `LanceScanner.plan_splits`, 16.0.0b15 or later; an older pylance raises
`NotImplementedError`.
