# Data Storage and I/O

Lance-Ray 0.5.0 uses Arrow to move batches between Ray and the native Lance
reader and writer. [Source baseline](00-overview.md) · [Read API](../../docs/src/read.md) · [I/O entry points](../../lance_ray/io.py)

## 1. Arrow is the worker data boundary

Lance-Ray passes Arrow schemas, record batches, and tables to pylance.
It does not encode vector pages or define a separate Ray storage format.
For a fixed-dimensional floating-point vector, use a fixed-size list column
so that its dimension is part of the schema:

```python
import pyarrow as pa

dimension = 4
values = pa.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], type=pa.float32())
vectors = pa.FixedSizeListArray.from_arrays(values, dimension)
table = pa.table({"id": [0, 1], "vector": vectors})
assert table.schema.field("vector").type == pa.list_(pa.float32(), dimension)
```

This tiny table illustrates representation, not an adequate index-training
dataset. Training requirements belong to the chosen index and pylance build.

`pd_to_arrow` handles dictionaries, pandas frames, and Arrow tables. A supplied
schema controls conversion/casting. Pandas schema metadata is removed when
no explicit metadata-bearing schema is supplied; explicit schema metadata is
preserved. Blob encoding metadata and vector shape must survive conversion.
`LanceFragmentWriter` checks actual pandas types rather than treating every
object with a dataframe interchange method as a pandas frame.

## 2. Read planning

`read_lance` validates URI versus namespace identity, constructs
`LanceDatasource`, and delegates to Ray's `read_datasource`. The source lazily
opens and caches a Lance dataset and its fragment list.

`LanceDatasource.get_read_tasks`:

1. Resolves selected fragments and returns no tasks for an empty dataset.
2. Captures URI, numeric dataset version, initial storage options, optional
   serialized manifest, namespace configuration, and per-base options.
3. Groups whole fragments by count with `utils.array_split`. One large
   fragment stays in one read task even when it produces many output batches.
4. Counts filtered rows for each group and creates Ray `BlockMetadata` with
   input-file paths. It adapts to the presence/absence of Ray's `schema`
   constructor argument.
5. Binds each group's IDs and configuration to its own `ReadTask` with
   `functools.partial`.

Read workers open `LanceDataset` at the captured version and reconstruct the
fragment objects locally. For local storage, resolve a path on the driver
and mount it at the same absolute path on each worker. Relative URIs can
resolve against different working directories. When available, the serialized
manifest travels with the numeric version to speed up worker opens.

| Option | Scope |
|---|---|
| `columns`, `filter` | Override the corresponding scanner options |
| `scanner_options` | Passed into worker scanners, with assigned fragments added |
| `dataset_options` | Configures the initial dataset open, including an explicit version |
| `fragment_ids` | Filters the fragment list used for planning |
| `concurrency` | Forwarded to Ray to limit concurrent read tasks |
| `override_num_blocks` | Forwarded to Ray to request output block count |
| `ray_remote_args` | Scheduling/resource arguments for read tasks |
| `with_metadata` | Requests physical row addresses and derived fragment IDs |

Arbitrary `dataset_options` are not forwarded wholesale to workers. Worker
reconstruction explicitly forwards the captured fields listed above; for
example, do not assume a driver `block_size` setting automatically controls
every worker open. `LanceDatasource` treats an empty `fragment_ids` list like
no selection, so it reads all fragments. `read_lance` warns its caller with a
`FutureWarning` for that input: a future release will treat `[]` as an empty
selection with zero rows. Omitting `fragment_ids` or passing `None` reads all
fragments across versions.

`_read_fragments` streams each scanner batch as an Arrow table. The fast path
does not collect the full dataset. `estimate_inmemory_data_size` sums known
file sizes, so it is only an estimate, especially for compressed data or blobs.

The planning count uses the filter, an empty projection and `with_row_id=True`.
Workers evaluate the predicate again when they read data. A scalar index can
serve a native scan on a worker. The driver enumerates the initial fragment
list with `get_fragments()` and applies an explicit ID selection locally.
[Read task implementation](../../lance_ray/datasource.py)

## 3. Row identity and blob materialization

| Column | Meaning |
|---|---|
| `_rowid` | Lance row identity, requested with `scanner_options={"with_row_id": True}`. With stable row IDs it can survive a physical rewrite. |
| `_rowaddr` | Physical row address with a 32-bit fragment ID in the high bits and a 32-bit row offset in the low bits |
| `_fragid` | Lance-Ray helper derived by shifting `_rowaddr` right by 32 bits |

`with_metadata=True` enables `with_row_address` and adds `_fragid` as UInt64.
The ordinary read path removes `_rowaddr` and `_fragid` when this option is
false. Address-preserving pipelines feed
[`merge_columns_from`](03-maintenance-and-data-evolution.md); compaction or
rewrites can invalidate physical addresses from an earlier snapshot.

When the dataset schema contains a top-level blob field, the worker defaults
the native scanner to `blob_handling="all_binary"`. An explicit scanner option
takes precedence. The default yields the following field representations.

| Blob form | Schema marker | Ray output |
|---|---|---|
| Legacy blob | `large_binary` with `lance-encoding:blob=true` field metadata | `large_binary` bytes retaining the legacy field metadata |
| BlobV2 | Arrow extension type named `lance.blob.v2` | Plain `large_binary` bytes without the extension metadata |

Lance materializes the projected blob bytes in scan order, including nulls
and empty byte strings. Lance-Ray strips the unnamed extension metadata
marker on BlobV2 binary output and preserves named extensions and legacy
field metadata. An explicitly requested `_rowid` survives the conversion.

The conversion materializes a batch's blob bytes in memory. A small number
of rows can still produce a large block if individual blobs are large. See
[test_blob.py](../../tests/test_blob.py) and
[test_blob_v2.py](../../tests/test_blob_v2.py) for null, projection, external
reference, and round-trip cases.

## 4. Non-streaming writes

`write_lance(..., stream=False)` creates `LanceDatasink` and calls
`Dataset.write_datasink`. The defaults are a minimum of 1,048,576 rows per
write and a maximum of 67,108,864 rows per file. These are distinct controls:
Ray write grouping and native file splitting are not identical boundaries.

The lifecycle is:

```text
driver: construct sink and resolve destination
driver: on_write_start (capture append version/schema)
workers: write(blocks) -> write_fragment -> native write_fragments
workers: return pickled fragment/schema pairs
driver: on_write_complete -> decode pairs -> native commit
```

`write_fragment` reads the first block to infer a schema if necessary, then
chains it back onto the iterator. It converts blocks to record batches and
uses `RecordBatchReader.from_batches`, preserving streaming into pylance.
Empty streams and schemas with no fields produce no fragments.

Worker results describe already written files. `_BaseLanceDatasink` accepts
Ray write results either directly or through their `write_returns` attribute,
then builds the native operation:

| Mode | Operation at completion |
|---|---|
| `create` | `LanceOperation.Overwrite`, including initial base paths if supplied |
| `overwrite` | `LanceOperation.Overwrite` |
| `append` | `LanceOperation.Append`, using the version captured at write start |

No schema-bearing results means no commit. The native writer and commit APIs
remain responsible for their mode and storage checks. File creation and
manifest publication are separate; failure before completion can leave
unreferenced files, and Lance-Ray does not run a cleanup pass here.

## 5. Explicit fragment writing

`LanceFragmentWriter` supports `map_batches` pipelines that transform data
before file creation. Its transform can return a table or a generator.
The result is an Arrow table with binary `fragment` and `schema` columns
containing pickle payloads. `LanceFragmentCommitter` consumes those payloads
and uses the same completion commit as the normal datasink.

The writer's default maximum rows per file is 1,048,576, which differs from
the high-level `write_lance` default. Both entry points forward the optional
`max_bytes_per_file` soft limit. The committer consumes the metadata tables
within this Python workflow.

Keep transforms and file writing on workers; the driver only needs metadata
for publication. Namespace destinations should be resolved consistently before
distributing explicit fragment writers and their matching committer.

## 6. Incremental streaming writes

`write_lance(..., stream=True)` iterates the Ray dataset on the driver with
`batch_format="pyarrow"`. The default batch size is 1024. Each nonempty batch
is passed through `LanceFragmentWriter` and committed before the next batch.
A batch may produce multiple fragments if native file limits require it.

The first commit observes the selected mode; later commits append. This path
checks for an existing destination when handling create and append. It
requires a direct URI and rejects namespace-based streaming writes.

`resume_rows` skips a prefix of the input stream, including partial batches.
It does not inspect which source rows are already stored. Correct resumption
therefore depends on stable input ordering and a caller-maintained committed
row count. Re-running with an incorrect offset can duplicate or omit data.
An error after several batches does not undo their commits.

## 7. Namespace and multi-base configuration

[utils.py](../../lance_ray/utils.py) centralizes namespace reconstruction.
`namespace_impl` plus `table_id` form a complete identity;
`namespace_properties` may be `None`. Read, index, and compaction entry points
reject supplying both a URI and that complete identity. Write argument
validation allows both for create/overwrite. The sink requests the caller's
location when declaring a table and validates the location reported by the
namespace. Append requires one identity.

The sink describes an existing table for append, declares one for create,
and attempts describe before declaration for overwrite. Declaration falls
back to `create_empty_table` for implementations without `declare_table`.
Namespace-returned storage options override matching caller options in the
paths that explicitly merge them. Workers reconstruct namespace clients to
retain pylance's credential-refresh integration.

The writer and dataset open use the following base-path options.

| Option | Purpose |
|---|---|
| `initial_bases` | Registers base paths in a newly created dataset; accepted only for create mode |
| `target_bases`, `target_all_bases` | Select registered storage bases for new data files. A nonempty explicit list and `target_all_bases` are mutually exclusive. |
| `base_store_params` | Runtime storage options keyed by registered base URI, including external BlobV2 access |

`normalize_initial_bases` converts native objects to dictionaries before
serialization. Dataset-root entries get ID 0. Other entries with no ID, `None`,
or ID 0 receive sequential IDs starting at 1. Explicit nonzero IDs are kept,
and duplicate IDs are rejected, including collisions between explicit and
auto-assigned IDs. It does not search ahead for every unused explicit ID.

`materialize_initial_bases` rebuilds native objects from those normalized
specifications. The same IDs must be used for file writing and the manifest
commit. Runtime per-base credentials are not stored in those specifications.
The datasource rejects conflicting direct and `dataset_options` values for
`base_store_params`.

## 8. Retry and format limits

Reads and normal datasink writes use Ray's private `call_with_retry` helper,
matching `LanceError(IO)` plus `DataContext.retried_io_errors`, with up to ten
attempts and a 32-second maximum backoff. Direct `write_fragment` defaults to
one attempt unless retry settings are supplied.

The read helper returns a generator. An error raised while consuming a
later batch can occur after `call_with_retry` has returned. For writes with
multiple attempts, the datasink retains the input blocks and opens a fresh
iterator over them for each attempt. `write_fragment` compares the native
fragments' total rows with the input row count before returning metadata.
Retries require a replayable iterable or a factory that produces the full
input again. [Fragment writer](../../lance_ray/fragment.py) · [Datasink](../../lance_ray/datasink.py)

`data_storage_version` selects an upstream file format. Normal writes forward
`None` by default. The explicit fragment writer's legacy compatibility option
can resolve `None` to `stable`; streaming writes also use that writer. See
[versions and compatibility](04-versions-and-compatibility.md) before assigning
a numeric format to either default.
