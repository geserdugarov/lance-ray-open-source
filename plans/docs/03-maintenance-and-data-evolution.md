# Maintenance and Data Evolution

These operations publish changes to table data or index coverage.
[Source baseline](00-overview.md) · [Compaction](../../lance_ray/compaction.py) · [I/O](../../lance_ray/io.py) · [Index optimizer](../../lance_ray/index.py)

| Operation | Intended work | Distributed boundary |
|---|---|---|
| `compact_files` | Rewrite fragments according to a native compaction plan | Ray pool executes plan tasks |
| `compact_database` | Apply file compaction to namespace tables | Sequential tables, parallel tasks within each table |
| `optimize_indices` | Native index maintenance for a dataset | Driver invokes pylance directly |
| `delete` | Evaluate a deterministic SQL predicate at one snapshot | Pool workers return updated metadata, removed fragment IDs and counts for one driver commit. [Predicate delete](../../lance_ray/delete.py) |
| `add_columns` | Apply a native fragment merge transform | One pool task per fragment |
| `add_columns_from` | Compute new columns through Ray Data | Batch transform followed by grouped fragment merge |
| `merge_columns_from` | Attach caller-computed columns using physical addresses | Shuffle/group by fragment, then one final commit |

## 1. Compaction: plan, execute, commit

`compact_files` resolves the URI or namespace, merges storage options, opens
the dataset, and calls `Compaction.plan(dataset, compaction_options or {})`. Pylance
chooses the fragments to rewrite and creates serializable task objects.

If the plan contains no tasks, the function returns `None` without creating
a pool. Otherwise it caps `num_workers` at the task count and maps the native
tasks through `ray.util.multiprocessing.Pool` with `chunksize=1`.

Each `_handle_compaction_task` worker reconstructs its namespace client and
dataset, calls `task.execute(dataset)`, and returns either a `RewriteResult`
or an error status. The driver waits for the task results, closes and joins
the pool, rejects reported failures, and calls
`Compaction.commit(dataset, rewrites, compaction_options)`. Passing the
original options preserves the requested commit behavior. The result is
native compaction metrics.

```text
driver: native plan
  -> workers: execute task -> write replacement files -> RewriteResult
  -> driver: collect successful rewrites
  -> native compaction commit
```

Lance-Ray does not recreate the native compaction algorithm, index remapping,
or conflict checks. Worker dataset opens do not explicitly pass a source
version; the plan/task and native commit APIs carry their own semantics.
An operator should not infer snapshot pinning from the pool wrapper alone.
The wrapper also has no durable task checkpoint or automatic orphan cleanup.

`compact_database` paginates `namespace.list_tables` with a page limit of 500,
forms table IDs from the database path plus each name, and calls
`compact_files` for each table in order. It returns table IDs and metrics,
including `None` for tables that need no work. A failure stops the loop and
raises with the failing table ID; already compacted tables remain committed.

The behavioral tests are in
[test_distributed_compaction.py](../../tests/test_distributed_compaction.py).
When changing this path, distinguish planner decisions from worker execution
and publication. A successful rewrite task is not a committed compaction.

## 2. Index optimization is a native driver call

`optimize_indices` resolves and opens the dataset, checks for the native
optimizer API, then calls `dataset.optimize.optimize_indices`.

| Public input | Native forwarding |
|---|---|
| `indices` | `index_names`, omitted if `None` |
| `num_indices_to_merge` | Same name, default `1` |
| `retrain` | Same name, default `False` |
| `**kwargs` | Additional native optimizer options |

There is no Ray `num_workers` control or distributed optimization task plan
in this wrapper. It returns the opened dataset handle after the call. The
meaning of delta-index merging, retraining, and coverage comes from the
installed pylance optimizer.

File compaction and index optimization solve different problems. Compaction
rewrites data fragments; index optimization maintains index structures and
coverage. Do not treat them as interchangeable, and do not assume that
re-running `create_index` is an incremental optimization protocol.

## 3. Pool-based column addition

`add_columns` opens the dataset at the optional `read_version`, gets fragment
IDs, and maps `_handle_fragment` over them. If the caller omitted a version,
each worker receives the numeric version that the driver opened. A callable
transform projecting BlobV2 reads the payloads through a fragment scanner
with `blob_handling="all_binary"`. Each worker passes its transform or the
resulting reader to `fragment.merge_columns` and returns serialized fragment
metadata plus the resulting schema.

After collection, the driver checks schema agreement and commits one
`LanceOperation.Merge` against the initial driver's numeric version. The pool
is closed and joined in a `finally` block. No schema-bearing results raises
an error rather than producing a merge with no schema.

The transform covers a whole fragment. The public `filter` argument is
documented as unsupported.

Native fragment transforms may consume batch UDFs, readers, or other forms
supported by pylance. The separate Ray Data wrapper below performs its own
conversion and does not have identical transform semantics for every form.

## 4. Ray Data column addition

`add_columns_from` composes three stages:

```text
read_lance(with_metadata=True)
  -> map_batches(_wrap_transform, batch_format="pyarrow")
  -> merge_columns_from
```

For a normal Python callable, `_wrap_transform` converts original columns
to Python lists and excludes `_rowaddr`, `_fragid`, and `_rowid`. The callable
returns the new columns. The wrapper reattaches the input `_rowaddr`, so the
transform must preserve row count and order within its batch.

`BatchUDF` takes a different branch: Arrow record batches are passed to it.
A dictionary supplied as `transform` is treated as new-column data; it is
not evaluated as a dictionary of SQL expressions in this wrapper. Follow
the actual branch when extending transform support.

For an existing dataset with a numeric `score` column, an explicit snapshot
keeps read planning and merge setup aligned:

```python
from pathlib import Path

import lance
import lance_ray as lr

uri = str(Path("scores.lance").resolve())
source_version = lance.dataset(uri).version
lr.add_columns_from(
    uri,
    read_version=source_version,
    read_columns=["score"],
    transform=lambda batch: {"twice_score": [2 * value for value in batch["score"]]},
)
```

This example assumes non-null scores. Transform null behavior should be
explicit when the source schema allows nulls. The wrapper's `batch_size`
controls UDF splitting/native merge reading; it is not passed as a general
Ray `map_batches` batch-size setting.

## 5. `merge_columns_from`: the alignment contract

This lower-level API accepts a Ray dataset with `_rowaddr` plus new columns.
It derives `_fragid` if absent, opens the destination at the requested
version, and captures that resolved numeric version for merge workers.
Existing column names and reserved metadata names are excluded from the set
of new columns. No new columns is an error.

Each worker group:

1. Identifies the fragment from `_fragid`.
2. Sorts the group by `_rowaddr`.
3. Selects only new columns and combines Arrow chunks.
4. Reopens the Lance dataset at the captured version.
5. Requires the group's row count to equal `fragment.metadata.num_rows`.
6. Passes an Arrow reader to `fragment.merge_columns` and returns serialized
   fragment metadata, with schema bytes on the closure's first result.

The driver collects these small metadata rows with `take_all()`. That call
is not a collection of all user rows. It checks returned fragment IDs for
membership and duplication, checks available schemas for agreement, and
constructs one native merge operation.

The full fragment group is materialized on a worker before the native merge.
Native `batch_size` does not bound that group's memory. Large fragments or
large new vector columns can require substantial worker memory.

The alignment precondition is stronger than the current checks. Sorting and
equal row counts do not prove that every physical offset appears exactly
once. A caller can supply duplicate or wrong addresses while retaining the
same count. Supplied `_fragid` values are also used rather than always
recomputed. Preserve correct address/fragment pairs; do not treat this API
as a complete validator for arbitrary join output.

## 6. Whole-fragment coverage and null filling

With `require_full_coverage=True` (the default), every destination fragment
must appear in the input. A missing fragment is an error. Within each included
fragment, every physical row must be represented; both too few and too many
rows are rejected.

With `require_full_coverage=False`, entire fragments may be absent. The driver
launches `_fill_null_fragment` tasks for them, using the resolved source version
and a `BatchUDF` that writes typed nulls for each new column. Their metadata
joins the final merge. This option does not enable sparse row updates within
an included fragment.

Deleted-row datasets deserve particular care: worker validation compares the
input length with the fragment metadata's row count. Do not assume a scan of
only visible rows satisfies the full physical-row requirement.

The tests in [test_add_columns_from.py](../../tests/test_add_columns_from.py)
cover row-address metadata, transformed columns, multiple fragments, missing
metadata, absent new columns, whole-fragment subset handling, and shuffled
input. Changes to the alignment contract need direct assertions on values,
not just schema or total row count.

## 7. Commit retry and concurrency limits

`_commit_with_retry` attempts the merge commit up to three times. Between
attempts it sleeps for one then two seconds, reopens the latest dataset,
compares its fragment-ID set with the original set, and updates `read_version`
if that set is unchanged. A changed fragment set aborts retry.

The wrapper catches general commit exceptions, not only a typed conflict.
If refreshing the dataset fails for reasons other than its explicit
fragment-set rejection, it can retry with the prior version. This is a
bounded retry helper, not a distributed lease or exhaustive provenance check.
An unchanged fragment-ID set alone does not prove unchanged schema or values.

For a custom transform pipeline, read a fixed source version, retain physical
row addresses, avoid row duplication/reordering within a row-preserving UDF,
and pass the same version to `merge_columns_from`. Grouped merge can restore
order across batches, but cannot recover a lost mapping between values and
their original addresses. Coordinate compaction and other rewrites while
address-based work is in flight.
