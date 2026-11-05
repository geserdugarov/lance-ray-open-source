# Distributed vector index creation

`create_index` trains one model for the table, builds an uncommitted segment
for each group of fragments, and publishes the segments in one manifest
commit. The segment files stay on shared storage. Workers return the native
metadata that the driver needs for publication. [Source baseline](00-overview.md) · [Index implementation](../../lance_ray/index.py)

```mermaid
sequenceDiagram
    participant Driver
    participant Trainer as Driver or Ray training task
    participant Actor as Ray build actors
    participant Lance as Lance on shared storage
    Driver->>Lance: Open dataset and enumerate fragments
    Driver->>Trainer: Train on the opened snapshot
    Trainer-->>Driver: Shared models and resolved training parameters
    Driver->>Actor: Dispatch a fragment group and model references
    Actor->>Lance: Reopen URI and build uncommitted segment
    Actor-->>Driver: Segment metadata for the group
    Driver->>Lance: Reopen URI and commit selected segments under one name
    Lance-->>Driver: Published dataset
```

## Input and model identity

The driver accepts a URI, a namespace/table identity, or an opened dataset.
It resolves the field path and selects every fragment of that handle.
`replace=False` checks the logical name against `describe_indices()`.
The build ID in the log identifies the driver invocation. Lance supplies
the physical segment UUIDs.

`_train_vector_index_models` runs on the driver by default. Supplying
`training_ray_remote_args`, including an empty dictionary, moves training
to one Ray task. That task receives the pickled input dataset with its
version and manifest. `ray_remote_args` controls the later fragment actors.
An `accelerator` argument configures top-level IVF training. The nested
vector trainer and the fragment builders run on CPU. [Training and option tests](../../tests/test_vector_index_options.py)

| Family | Artifacts and parameters shared with the fragment workers |
| --- | --- |
| All supported IVF families | Freshly trained IVF centroids and the resolved partition count. Training runs even when a caller supplies `ivf_centroids`. |
| `IVF_PQ`, `IVF_HNSW_PQ` | Freshly trained PQ codebook and resolved subvector count. Training uses the selected bit width (default 8), even when a caller supplies `pq_codebook`. |
| `IVF_RQ` | The caller's `rabitq_model` JSON string or one generated for the vector dimension and bit width (default 1). |

`sample_rate` and an explicit `max_iters` reach IVF and PQ training. The
handler factory places the IVF and PQ arrays in Ray's object store after
actor creation. Workers resolve the references locally. Each native build
also needs space for its own working data.

## Fragment assignment and retries

`num_segments` defaults to `num_workers` and is capped at the fragment count.
The planner sorts fragments by ID and uses their row counts as weights, with
weight one when counting fails. It finds the smallest possible maximum load
for contiguous groups, then splits heavy multi-fragment groups if needed to
reach the requested count. For eight equal fragments numbered 0 through 7
and four segments, the groups are `[0, 1]`, `[2, 3]`, `[4, 5]` and `[6, 7]`.
Adjacent fragments with the same segment coverage can still be compacted
together. A single large fragment is indivisible for this build.
[Assignment tests](../../tests/test_fragment_distribution.py)

The driver starts up to `min(num_workers, number_of_groups)` actors and
dispatches one batch per ready actor. In the example, two actors can build
all four segments. A fast actor can take another group while a slow one is
still busy. In the vector handler, an assigned CPU count of at least one
sets `LANCE_CPU_THREADS` if it is unset.

Each actor checks that its fragment IDs exist on its reopened dataset and
calls `create_index_uncommitted(..., fragment_ids=group)`. The driver
tracks results by batch position. With `max_task_retries` above zero it can
resubmit a failed batch and retain one result for that position. The
default is zero. It kills its build actors on exit. An exhausted batch
failure prevents publication. Files from an attempt that died before
returning metadata may still exist on shared storage.
[Dispatch and retry tests](../../tests/test_vector_index_options.py)

## Publication and snapshot boundary

Once every batch succeeds, the driver reopens the table and passes the
returned segment objects directly to `commit_existing_index_segments`.
The name can therefore reference four physical segments built by two
workers. More segments
give search more schedulable work and can increase the number of segments
a single query has to open. [Segment count and query tests](../../tests/test_distributed_indexing.py)

Only training uses the original dataset handle. The fragment workers and
the final reopen use the URI, storage options, optional namespace arguments
and `block_size`, without a version argument. A concurrent change can
modify indexed values under an existing fragment ID. Lance validates the
metadata at commit. A live driver retry reuses the assignment and keeps
the winning UUIDs in memory. A fresh driver invocation trains and builds again.

The companion Lance revision documents the native rules for direct
publication, optional physical merging of compatible models and segment
coverage across concurrent writes. These rules matter when designing
recovery or adding a merge stage to the Ray coordinator.
[Native segment and coverage protocol](https://github.com/geserdugarov/lance-open-source/blob/4c14b233541de4ec8b31ea11e05e070bb85c2329/plans/docs/05-distributed-vector-index-creation.md)
