# Reading Lance datasets with Ray

## `read_lance`

`lance_ray.read_lance` returns a Ray Dataset. Each read task opens the
planned Lance version, scans its assigned fragments with the requested
columns and filter, and yields Arrow batches. This query reads the `id` and
`score` columns at a specific version and returns the ten highest-scoring
events with a score of at least 0.9.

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
| `fragment_ids` | A nonempty list restricts the scan to matching fragments. Omit it or pass `None` to read all fragments. An empty list also reads all fragments for now and emits a `FutureWarning`; see the note below. |
| `columns`, `filter` | Projection and SQL predicate for the native scanner. An explicit argument takes precedence over the same key in `scanner_options`. |
| `scanner_options` | Worker scanner options, such as `batch_size` or `with_row_id`. Each scanner runs over its assigned group. |
| `with_metadata` | Adds the physical row address `_rowaddr` and its fragment ID `_fragid`. Request Lance row identity `_rowid` separately with `scanner_options={"with_row_id": True}`. |
| `ray_remote_args`, `concurrency` | Ray task resources and maximum number of concurrently running read tasks. |
| `override_num_blocks` | Requested Ray output block count. The datasource assigns whole fragments to its read tasks. |

!!! warning "`fragment_ids=[]` will select zero rows"
    `read_lance(fragment_ids=[])` currently reads every fragment and emits a
    `FutureWarning`. A future release will treat an empty list as an empty
    selection and return zero rows, as native Lance does for
    `scanner(fragments=[])`. To read all fragments in current and future
    releases, omit `fragment_ids` or pass `None`. Where a computed empty list
    should mean "no fragments", skip the read until that release, because `[]`
    still reads every fragment today.

A limit or sort supplied in `scanner_options` applies to each worker scanner.
For one limit or ordering over the distributed result, apply the operation to
the returned Ray Dataset. For nearest-neighbor queries, `lance_ray.vector_search`
assigns indexed and uncovered data to workers and merges their candidates
into one ranked result. [Distributed vector search](distributed-indexing.md#distributed-vector-search)
