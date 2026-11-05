# Building and querying distributed indices

A named index can have several physical segments. Each segment has a UUID
and records the fragments it covers. Lance-Ray uses those two pieces of
metadata in opposite directions. A build assigns fragments and produces
segments. A search reads the committed segments and assigns work from their
coverage. [Source baseline](00-overview.md) · [Index coordinator](../../lance_ray/index.py) · [Search planner](../../lance_ray/search.py)

## Scalar indices

`create_scalar_index` accepts a URI, a namespace/table identity, or a Lance
dataset handle. It resolves the keyed field, including nested field paths,
and optionally restricts the build to `fragment_ids`. With a dataset handle
on a named branch, the workers and publisher use its dataset URI. They reopen
that URI without an explicit numeric version. [Branch and nested-field tests](../../tests/test_distributed_indexing.py)

| Index type string | Input checks in the Ray wrapper |
| --- | --- |
| `BTREE`, `ZONEMAP` | Integer, floating-point, temporal except interval, or string/large string |
| `INVERTED`, `FTS`, `NGRAM` | String or large string |
| `LABEL_LIST` | List or large list column |
| `BITMAP`, `BLOOMFILTER`, `RTREE` | The native builder validates the input for the selected type |

For the first two rows, the wrapper checks the value type for a list or
large-list field. Each supported string family follows the segment workflow.
Workers call `create_index_uncommitted` on their assigned fragment groups.
After every group succeeds, the driver passes the returned segment objects
to `commit_existing_index_segments`. With `replace=True`, the existing
index stays queryable while its replacement is being built. [Scalar replacement tests](../../tests/test_distributed_indexing.py)

An `IndexConfig` whose type names a supported family also follows that
workflow. Other configurations take the legacy path if supported by
pylance. Those workers share a generated UUID, the driver merges metadata
and commits a `LanceOperation.CreateIndex`, and replacement can drop the
old name before building. For the supported families, Lance allocates a UUID
for each physical segment even when `index_uuid` is supplied. [Scalar dispatch](../../lance_ray/index.py)

For a predicate such as `id >= 20 AND id < 30`, compare the matching IDs
with and without `scanner_options={"use_scalar_index": False}` on the same
snapshot. This exercises the index through the distributed scan API. Native
`explain_plan()` can show which operator served the predicate.
[Distributed scan API](../../docs/src/read.md) · [Filter baseline tests](../../tests/test_distributed_indexing.py)

## Vector indices

`create_index` accepts `IVF_FLAT`, `IVF_PQ`, `IVF_SQ`, `IVF_RQ`,
`IVF_HNSW_FLAT`, `IVF_HNSW_PQ` and `IVF_HNSW_SQ`. It builds over all
fragments in the initial handle. Each worker uses the global IVF centroids.
PQ families also share a codebook, and RaBitQ workers share a rotation
model. `num_segments` controls the number of fragment groups.
`num_workers` controls how many groups can build concurrently.
[Distributed build sequence](05-distributed-vector-index-creation.md)

For a multi-fragment table with an `id` and a 32-dimensional float
`vector` column, build an IVF index and query its published snapshot.

```python
from pathlib import Path

import lance_ray as lr

indexed = lr.create_index(
    str(Path("embeddings.lance").resolve()),
    column="vector",
    index_type="IVF_FLAT",
    name="vector_idx",
    num_workers=2,
    num_segments=4,
    num_partitions=4,
    sample_rate=16,
)
neighbors = lr.vector_search(
    indexed,
    index_name="vector_idx",
    nearest={"column": "vector", "q": [0.1] * 32, "k": 5},
    columns=["id"],
    num_workers=2,
)
```

The example needs enough rows to train the four partitions. Passing
`indexed` to `vector_search` selects the just-published version, even if a
later commit appends more rows to the URI. [Public index and search API](../../docs/src/distributed-indexing.md)

## Distributed vector search

1. The driver resolves the vector field and reads `describe_indices()`.
   It selects the requested name or the first index matching the field.
   It intersects each selected segment's fragment IDs with the snapshot's
   fragments. Each contributing segment UUID belongs to one indexed task.
2. The planner groups indexed segments by estimated row count. By default
   it groups uncovered fragments separately for flat search. With
   `fast_search=True` or `include_unindexed=False` it omits that work.
   For an unindexed table the default plan consists entirely of flat scans.
3. The driver pickles the planning dataset and shares the bytes through
   Ray's object store when Ray is initialized. Workers cache reconstructed
   handles. A call can borrow a process-wide multiprocessing pool or create
   and close its own. [Search implementation](../../lance_ray/search.py) · [Pool lifecycle](../../lance_ray/pool.py)
4. Indexed tasks call the native nearest scanner with their
   `index_segments` and `fast_search=True`. They pass the filter and omit
   a fragment restriction. Flat tasks read their assigned fragments with
   the filter, materialize the projection and vector column, and compute
   distances locally.
5. Each task can return up to `ceil(k * oversample_factor)` candidates.
   The driver concatenates nonempty tables, sorts by ascending `_distance`
   and returns up to `k` rows. The merge has no explicit secondary ordering
   for ties. With `analyze_plan=True`, the worker scanners execute and the
   result is a per-task analysis string. [Search and merge tests](../../tests/test_distributed_search.py)

Flat scoring uses squared L2, one minus cosine similarity, one minus dot
product, or the popcount of XOR for packed-byte Hamming distance. If the
query omits the metric, mixed search uses the index metric for the flat
tasks. Flat scoring excludes NaN distances before the merge. The winning
rows already carry the worker projection, so projecting wide payloads
increases candidate transfer. [Distance tests](../../tests/test_search_distance_semantics.py) · [Hamming tests](../../tests/test_search_hamming.py)

The current planner accounts for uncovered data at **fragment** granularity.
The newer Lance core retrieval API also describes stale vector rows inside
a covered fragment after an overlay update. A search adapter using that API
must account for those row addresses when planning full-snapshot fallback.
[Native retrieval scope at the reference revision](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/rust/lance/src/dataset/retrieval/snapshot.rs)
