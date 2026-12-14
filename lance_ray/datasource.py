from __future__ import annotations

import inspect
from collections.abc import Iterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, cast

import pyarrow as pa
import pyarrow.compute as pc
from ray.data._internal.util import _check_import, call_with_retry
from ray.data.block import BlockMetadata
from ray.data.context import DataContext
from ray.data.datasource import Datasource
from ray.data.datasource.datasource import ReadTask

from .utils import (
    array_split,
    get_namespace_kwargs,
    get_or_create_namespace,
)

if TYPE_CHECKING:
    import lance


# pylance 15 returns Blob v2 bytes as LargeBinary with this unnamed extension
# marker. A named Arrow extension carries ARROW:extension:name as well.
_BLOB_V2_SCAN_METADATA = {b"ARROW:extension:metadata": b""}


class LanceDatasource(Datasource):
    """Lance datasource, for reading Lance dataset."""

    # Errors to retry when reading Lance fragments.
    READ_FRAGMENTS_ERRORS_TO_RETRY = ["LanceError(IO)"]
    # Maximum number of attempts to read Lance fragments.
    READ_FRAGMENTS_MAX_ATTEMPTS = 10
    # Maximum backoff seconds between attempts to read Lance fragments.
    READ_FRAGMENTS_RETRY_MAX_BACKOFF_SECONDS = 32

    def __init__(
        self,
        uri: Optional[str] = None,
        table_id: Optional[list[str]] = None,
        columns: Optional[list[str]] = None,
        filter: Optional[str] = None,
        storage_options: Optional[dict[str, str]] = None,
        scanner_options: Optional[dict[str, Any]] = None,
        dataset_options: Optional[dict[str, Any]] = None,
        base_store_params: Optional[dict[str, dict[str, Any]]] = None,
        fragment_ids: Optional[list[int]] = None,
        namespace_impl: Optional[str] = None,
        namespace_properties: Optional[dict[str, str]] = None,
        with_metadata: bool = False,
        split_options: Optional[dict[str, Any]] = None,
    ):
        _check_import(self, module="lance", package="pylance")

        if split_options is not None:
            import lance

            if not hasattr(lance.LanceScanner, "plan_splits"):
                raise NotImplementedError(
                    "split_options requires LanceScanner.plan_splits, which "
                    f"pylance {lance.__version__} does not provide"
                )
        self._split_options = None if split_options is None else dict(split_options)

        self._dataset_options = dict(dataset_options or {})
        defaults = self._dataset_options.get("default_scan_options")
        if split_options is not None and defaults:
            # Materialize iterators once, so the planning open and the split
            # workers get the same values and the read tasks can be pickled.
            self._dataset_options["default_scan_options"] = _materialize_iterators(
                defaults
            )
        dataset_base_store_params = self._dataset_options.pop("base_store_params", None)
        if (
            base_store_params is not None
            and dataset_base_store_params is not None
            and base_store_params != dataset_base_store_params
        ):
            raise ValueError(
                "'base_store_params' conflicts with "
                "dataset_options['base_store_params']"
            )
        self._base_store_params = (
            base_store_params
            if base_store_params is not None
            else dataset_base_store_params
        )
        self._scanner_options = scanner_options or {}
        if columns is not None:
            self._scanner_options["columns"] = columns
        if filter is not None:
            self._scanner_options["filter"] = filter
        if split_options is not None:
            # As for the default scan options: the planner must not use up
            # iterators that the split workers need.
            self._scanner_options = _materialize_iterators(self._scanner_options)

        self._uri = uri
        self._table_id = table_id
        self._storage_options = storage_options

        # Store namespace_impl and namespace_properties for worker reconstruction.
        # Workers will use these to reconstruct the namespace and storage options provider.
        self._namespace_impl = namespace_impl
        self._namespace_properties = namespace_properties

        # Construct namespace from impl and properties (cached per worker)
        self._namespace = get_or_create_namespace(namespace_impl, namespace_properties)

        match = []
        match.extend(self.READ_FRAGMENTS_ERRORS_TO_RETRY)
        match.extend(DataContext.get_current().retried_io_errors)
        self._retry_params = {
            "description": "read lance fragments",
            "match": match,
            "max_attempts": self.READ_FRAGMENTS_MAX_ATTEMPTS,
            "max_backoff_s": self.READ_FRAGMENTS_RETRY_MAX_BACKOFF_SECONDS,
        }
        self._fragment_ids = set(fragment_ids) if fragment_ids else None
        self._with_metadata = with_metadata

        self._lance_ds: Optional[lance.LanceDataset] = None
        self._fragments: Optional[list[lance.LanceFragment]] = None

    @property
    def lance_dataset(self) -> lance.LanceDataset:
        if self._lance_ds is None:
            import lance

            dataset_options = self._dataset_options.copy()
            dataset_options["uri"] = self._uri
            dataset_options["storage_options"] = self._storage_options
            ns_kwargs = get_namespace_kwargs(
                self._namespace_impl, self._namespace_properties, self._table_id
            )
            dataset_options.update(ns_kwargs)
            base_store_params_kwargs: dict[str, Any] = {}
            if self._base_store_params:
                base_store_params_kwargs = {
                    "base_store_params": self._base_store_params
                }
            self._lance_ds = lance.dataset(
                **dataset_options,
                **base_store_params_kwargs,
            )
        return self._lance_ds

    @property
    def fragments(self) -> list[lance.LanceFragment]:
        if self._fragments is None:
            fragments = self.lance_dataset.get_fragments() or []
            if self._fragment_ids:
                fragments = [
                    f for f in fragments if f.metadata.id in self._fragment_ids
                ]
            self._fragments = fragments
        return self._fragments

    def _get_storage_options(self) -> Optional[dict[str, str]]:
        dataset = self.lance_dataset
        try:
            return dataset.initial_storage_options
        except AttributeError:
            # pylance < 5 only exposes the private attribute.
            return cast(
                Optional[dict[str, str]], getattr(dataset, "_storage_options", None)
            )

    def _get_serialized_manifest(self) -> Optional[bytes]:
        try:
            return self.lance_dataset._ds.serialized_manifest()
        except AttributeError:
            return None

    def get_read_tasks(
        self, parallelism: int, *args: Any, **kwargs: Any
    ) -> list[ReadTask]:
        # A split read plans even an empty scope, so Lance can refuse it.
        if not self.fragments and self._split_options is None:
            return []

        read_tasks: list[ReadTask] = []

        # Extract dataset components for worker reconstruction.
        # We pass namespace_impl/properties/table_id instead of the provider object
        # because namespace objects are not serializable. Workers will reconstruct
        # the namespace and provider using these serializable parameters.
        worker_kwargs: dict[str, Any] = {
            "uri": self.lance_dataset.uri,
            "version": self.lance_dataset.version,
            "storage_options": self._get_storage_options(),
            "manifest": self._get_serialized_manifest(),
            "namespace_impl": self._namespace_impl,
            "namespace_properties": self._namespace_properties,
            "table_id": self._table_id,
            "base_store_params": self._base_store_params,
            "scanner_options": self._scanner_options,
            "retry_params": self._retry_params,
            "with_metadata": self._with_metadata,
        }

        if self._split_options is not None:
            return self._get_split_read_tasks(self._split_options, worker_kwargs)

        for fragments in array_split(self.fragments, parallelism):
            if len(fragments) == 0:
                continue

            # Use scanner.count_rows with filter to count rows meeting specified conditions
            scanner_options = self._scanner_options.copy()
            scanner_options["fragments"] = fragments
            scanner_options["columns"] = []
            scanner_options["with_row_id"] = True
            scanner = self.lance_dataset.scanner(**scanner_options)
            num_rows = scanner.count_rows()

            fragment_ids = [f.metadata.id for f in fragments]

            # ``partial`` binds this iteration's fragment ids eagerly, which a
            # closure over the loop variable would not do.
            read_task = ReadTask(
                partial(_read_fragments_with_retry, fragment_ids, **worker_kwargs),
                _block_metadata(fragments, num_rows),
            )

            read_tasks.append(read_task)

        return read_tasks

    def _get_split_read_tasks(
        self, split_options: dict[str, Any], worker_kwargs: dict[str, Any]
    ) -> list[ReadTask]:
        """Make one read task per split that ``LanceScanner.plan_splits`` plans.

        The planning scanner gets the options the workers scan with, so Lance
        plans for the same projection and filter. Lance refusals propagate.
        """
        # Workers open the dataset without ``dataset_options``. They get its
        # default scan options so Lance applies them as on the planning open,
        # except a default fragment scope under either key: the planner has
        # applied it, and the planned slices are the workers' whole scope.
        defaults = self._dataset_options.get("default_scan_options")
        if defaults is not None:
            defaults = {
                k: v
                for k, v in defaults.items()
                if k not in ("fragments", "with_fragments")
            }
        worker_kwargs = {**worker_kwargs, "default_scan_options": defaults}
        scan_opts = _scan_options(
            self.lance_dataset, self._scanner_options, self._with_metadata
        )
        if self._fragment_ids:
            scan_opts["fragments"] = self.fragments
        # ``Any`` because the locked pylance does not declare ``plan_splits``.
        planner: Any = self.lance_dataset.scanner(**scan_opts)
        splits = planner.plan_splits(**split_options)

        fragments_by_id = {f.metadata.id: f for f in self.fragments}
        read_tasks: list[ReadTask] = []
        for split in splits:
            fragment_slices = [
                (s.fragment_id, s.row_offset, s.row_count) for s in split
            ]
            fragments = [
                fragments_by_id[fragment_id]
                for fragment_id in dict.fromkeys(s.fragment_id for s in split)
            ]
            # A slice counts physical rows, deleted and filtered-out rows
            # included, so the task's row count is unknown until it runs.
            read_tasks.append(
                ReadTask(
                    partial(
                        _read_fragments_with_retry,
                        [],
                        **worker_kwargs,
                        fragment_slices=fragment_slices,
                    ),
                    _block_metadata(fragments, None),
                )
            )
        return read_tasks

    def estimate_inmemory_data_size(self) -> Optional[int]:
        if not self.fragments:
            return 0

        # ``LanceFragment.data_files()`` is unannotated upstream, so pin the
        # element type here instead of returning ``Any``.
        file_sizes: list[int] = [
            data_file.file_size_bytes
            for fragment in self.fragments
            for data_file in fragment.data_files()
            if data_file.file_size_bytes is not None
        ]
        return sum(file_sizes)


def _block_metadata(
    fragments: Sequence[lance.LanceFragment], num_rows: Optional[int]
) -> BlockMetadata:
    input_files = tuple(
        data_file.path for fragment in fragments for data_file in fragment.data_files()
    )
    # Ray 2.48+ no longer has the schema argument...
    if "schema" in inspect.signature(BlockMetadata.__init__).parameters:
        # TODO(chengsu): Take column projection into consideration for schema.
        return BlockMetadata(
            num_rows=num_rows,
            schema=fragments[0].schema,  # type: ignore[call-arg]
            input_files=input_files,
            size_bytes=None,
            exec_stats=None,
        )
    return BlockMetadata(
        num_rows=num_rows,
        input_files=input_files,
        size_bytes=None,
        exec_stats=None,
    )


def _read_fragments_with_retry(
    fragment_ids: list[int],
    uri: str,
    version: int,
    storage_options: Optional[dict[str, str]],
    manifest: Optional[bytes],
    namespace_impl: Optional[str],
    namespace_properties: Optional[dict[str, str]],
    table_id: Optional[list[str]],
    base_store_params: Optional[dict[str, dict[str, Any]]],
    scanner_options: dict[str, Any],
    retry_params: dict[str, Any],
    with_metadata: bool = False,
    fragment_slices: Optional[list[tuple[int, int, int]]] = None,
    default_scan_options: Optional[dict[str, Any]] = None,
) -> Iterator[pa.Table]:
    namespace_kwargs = get_namespace_kwargs(
        namespace_impl, namespace_properties, table_id
    )
    base_store_params_kwargs: dict[str, Any] = {}
    if base_store_params:
        base_store_params_kwargs = {"base_store_params": base_store_params}

    import lance

    ds_kwargs: dict[str, Any] = {
        "uri": uri,
        "version": version,
        "storage_options": storage_options,
    }
    if manifest is not None:
        ds_kwargs["serialized_manifest"] = manifest
    if default_scan_options is not None:
        ds_kwargs["default_scan_options"] = default_scan_options
    ds_kwargs.update(namespace_kwargs)
    ds_kwargs.update(base_store_params_kwargs)

    lance_ds = lance.LanceDataset(**ds_kwargs)

    return call_with_retry(
        partial(
            _read_fragments,
            fragment_ids,
            lance_ds,
            scanner_options,
            with_metadata,
            fragment_slices,
        ),
        **retry_params,
    )


def _is_blob_field(f: pa.Field[Any]) -> Optional[str]:
    """Detect Lance blob columns.

    Returns:
        "v2" for blob v2 extension columns,
        "legacy" for legacy metadata-based blob columns,
        or None if the field is not a blob.
    """
    field_type = f.type

    # Blob v2: extension type `lance.blob.v2`
    if isinstance(field_type, pa.ExtensionType):
        ext_name = getattr(field_type, "extension_name", None)
        if ext_name == "lance.blob.v2":
            return "v2"

    # Legacy: LargeBinary with field metadata {"lance-encoding:blob": "true"}
    try:
        is_large_bin = field_type == pa.large_binary()
    except Exception:
        is_large_bin = False
    if not is_large_bin:
        return None

    meta = f.metadata
    if meta is None:
        return None

    # pyarrow may store metadata keys/values as str
    if (meta.get("lance-encoding:blob") == "true") or (  # type: ignore[call-overload]
        meta.get(b"lance-encoding:blob") == b"true"
    ):
        return "legacy"

    return None


def _materialize_iterators(value: Any) -> Any:
    """Replace iterators, also those nested in dicts, with lists."""
    if isinstance(value, Iterator):
        return list(value)
    if isinstance(value, dict):
        return {key: _materialize_iterators(item) for key, item in value.items()}
    return value


def _scan_options(
    lance_ds: lance.LanceDataset,
    scanner_options: dict[str, Any],
    with_metadata: bool,
) -> dict[str, Any]:
    """Return the scanner options of a read task, without its fragment scope."""
    scan_opts: dict[str, Any] = dict(scanner_options)
    # ``fragment_ids`` or the planned splits set the scope, not these options.
    scan_opts.pop("fragments", None)
    # ``LanceDataset.schema`` applies a default projection; an explicit one
    # can still select a blob column it hides.
    if any(_is_blob_field(field) for field in lance_ds._ds.schema):
        scan_opts.setdefault("blob_handling", "all_binary")
    if with_metadata:
        scan_opts["with_row_address"] = True
    return scan_opts


def _read_fragments(
    fragment_ids: list[int],
    lance_ds: lance.LanceDataset,
    scanner_options: dict[str, Any],
    with_metadata: bool = False,
    fragment_slices: Optional[list[tuple[int, int, int]]] = None,
) -> Iterator[pa.Table]:
    """Read Lance fragments in batches.

    The scan covers the whole fragments in ``fragment_ids``. A split task
    passes no fragment IDs, and its ``(fragment_id, row_offset, row_count)``
    ranges of physical rows in ``fragment_slices`` instead.

    Lance blob columns are returned as raw bytes by ``blob_handling="all_binary"``
    rather than struct-based descriptors. That keeps the scan's own row ordering,
    so no ``take_blobs`` pass and no temporary row-ID column are needed.

    NOTE: Use fragment ids, instead of fragments as parameter, because pickling
    :class:`lance.LanceFragment` is expensive.
    """
    scan_opts = _scan_options(lance_ds, scanner_options, with_metadata)
    if fragment_slices is None:
        scan_opts["fragments"] = [lance_ds.get_fragment(id) for id in fragment_ids]
    else:
        import lance

        scan_opts["fragment_slices"] = [
            lance.FragmentSlice(*fragment_slice) for fragment_slice in fragment_slices
        ]

    scanner = lance_ds.scanner(**scan_opts)

    for batch in scanner.to_reader():
        table = pa.Table.from_batches([batch])

        # ``all_binary`` exposes blob v2 bytes as LargeBinary carrying an
        # unnamed Arrow extension marker. Ray should see a plain LargeBinary
        # field. Strip only that exact marker: a named extension's metadata
        # also contains ARROW:extension:name, and dropping it would lose the
        # extension's identity. The legacy blob marker stays as well.
        for index, field in enumerate(table.schema):
            if (
                field.type == pa.large_binary()
                and field.metadata == _BLOB_V2_SCAN_METADATA
            ):
                table = table.set_column(
                    index,
                    pa.field(field.name, pa.large_binary(), nullable=field.nullable),
                    table.column(index),
                )

        if with_metadata and "_rowaddr" in table.column_names:
            rowaddr_col = table.column("_rowaddr")
            # pyarrow-stubs has no overload for shifting an array by a
            # plain Python int, and types the result as a scalar.
            fragid_values = cast(
                "pa.ChunkedArray[Any]",
                pc.cast(pc.shift_right(rowaddr_col, 32), pa.uint64()),
            )
            table = table.append_column("_fragid", fragid_values)

        if not with_metadata:
            for col in ("_rowaddr", "_fragid"):
                if col in table.column_names:
                    table = table.drop_columns([col])

        yield table
