# Distributed execution in Lance-Ray

Lance-Ray plans work in the driver and sends it to Ray workers that share
access to a Lance table. For a read, the choice of work unit determines which
rows a worker can return. For an index build, it determines which fragments
a published segment covers and how many segments a later query must search.

These notes describe Lance-Ray 0.5.0 at `2fd48cf`, with pylance 15.0.0 and
Ray 2.58.0 from the lockfile. The Lance core comparison uses `0be7b72ad`
(16.0.0-beta.14). [Lance-Ray source](https://github.com/lance-format/lance-ray/tree/2fd48cfd3edbbb4ebb43db2cec9fdce87f2bb2f7) · [Dependency versions](04-versions-and-compatibility.md) · [Lance core scanner](https://github.com/lance-format/lance/tree/0be7b72ad752432249a87435eb88509fc9c62a99/rust/lance/src/dataset/scanner)

The proposed Ray integrations cover size-bounded scan splits, recoverable
index publication and row-level search fallback. [Distributed mode plan](../distributed-mode.md)

## Scans and indices

| Public API | Unit of work | Snapshot and result |
| --- | --- | --- |
| `read_lance` | Ray Data read task over a group of whole fragments | Each task reopens the version captured during planning and streams projected, filtered Arrow batches into a Ray Dataset. [Scan API](../../docs/src/read.md) · [Read planning](01-data-storage-and-io.md#2-read-planning) |
| `create_scalar_index` | Contiguous groups of selected fragments | Actors build scalar segments. The driver reopens the table and publishes the supported families under one name. [Scalar builds](02-vector-indexes.md#scalar-indices) |
| `create_index` | One global training step, then one uncommitted vector segment per fragment group | Training uses the input handle. Fragment workers and the publisher reopen the URI without a numeric version. The driver commits the returned segments directly. [Build protocol](05-distributed-vector-index-creation.md) |
| `vector_search` | A set of index segment UUIDs, or a set of uncovered whole fragments | Workers load the serialized planning snapshot. The driver merges local candidates into a top-k Arrow table. [Search and fallback](02-vector-indexes.md#distributed-vector-search) |
| `optimize_indices` | One native optimizer call on the driver | Returns the opened Lance dataset after optimization. [Index maintenance](03-maintenance-and-data-evolution.md#2-index-optimization-is-a-native-driver-call) |

A fragment identifies stored data in a manifest. A physical index segment
has its own UUID and can cover several fragments. Several segments can serve
one logical index name. Ray's output blocks follow its execution and batching
decisions. Use the fragment set to check scan coverage and the committed
segment metadata to check index coverage. [Datasource](../../lance_ray/datasource.py) · [Index coordinator](../../lance_ray/index.py)

## Writes and maintenance

| Operation | Worker result | Publication |
| --- | --- | --- |
| `write_lance`, `LanceFragmentWriter` and `LanceFragmentCommitter` | Fragment metadata and Arrow schema for files already written to shared storage | The datasink publishes one Overwrite or Append. With `stream=True`, the driver commits each nonempty batch. [Storage and I/O](01-data-storage-and-io.md) |
| `delete` | Updated fragment metadata, removed fragment IDs and a deleted-row count at the planned version | The driver commits one Delete at that version and returns the count. [Predicate delete](../../lance_ray/delete.py) |
| `compact_files` | A native rewrite result per compaction task | The driver passes the results and original options to the native commit. `compact_database` applies this to namespace tables in sequence. [Maintenance](03-maintenance-and-data-evolution.md) |
| `add_columns`, `add_columns_from`, `merge_columns_from` | Fragment metadata and resulting schema | The driver commits a Merge. Ray Data column merges use physical row addresses to align the incoming values. [Column alignment](03-maintenance-and-data-evolution.md#5-merge_columns_from-the-alignment-contract) |

## Where to follow a request

- Start at the package exports and follow `read_lance` into `LanceDatasource`.
  Check the native scanner used for metadata counts as well as the one that
  returns data on a worker. [Public API](../../lance_ray/__init__.py) · [I/O entry points](../../lance_ray/io.py) · [Read tests](../../tests/test_basic_read_write.py)
- For indexing, follow field-path resolution, the fragment assignment, the
  actor results, then the native commit. A successful worker can leave files
  on storage before a reader can discover any new index. [Field paths](../../lance_ray/field_path.py) · [Fragment assignment tests](../../tests/test_fragment_distribution.py) · [Index integration tests](../../tests/test_distributed_indexing.py)
- For search, follow the selected segment UUIDs and the uncovered fragments.
  Inspect the worker scanner options and distance calculation before the
  driver sorts the candidates. Repeated searches can borrow the same pool.
  [Search](../../lance_ray/search.py) · [Pool ownership](../../lance_ray/pool.py) · [Search tests](../../tests/test_distributed_search.py)
