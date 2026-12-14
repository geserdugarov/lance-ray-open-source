"""Test cases for lance_ray.io module."""

import os
import re
import shutil
import sys
import tempfile
import warnings
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any, Optional, cast

import lance
import lance_ray as lr
import pyarrow as pa
import pytest
import ray
from lance_ray.datasource import LanceDatasource
from ray.data import Dataset
from ray.data.datasource import ReadTask

import pandas as pd
from _utils import (
    fragment_write_options_skip_reason,
    missing_fragment_write_options,
    to_numpy_backed,
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "lance" / "python" / "python")
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create sample data for testing."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
            "age": [25, 30, 35, 40, 45],
            "score": [85.5, 92.0, 78.5, 88.0, 95.5],
        }
    )


@pytest.fixture
def temp_dir() -> Iterator[str]:
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def sample_dataset(sample_data: pd.DataFrame) -> Dataset:
    """Create a Ray Dataset from sample data."""
    return ray.data.from_pandas(sample_data)


class TestWriteLance:
    """Test cases for write_lance function."""

    def test_write_lance_basic(self, sample_dataset: Dataset, temp_dir: str) -> None:
        """Test basic write functionality."""
        path = Path(temp_dir) / "basic_write.lance"

        lr.write_lance(sample_dataset, str(path))

        assert path.exists()
        assert path.is_dir()

    def test_write_lance_with_stable_row_ids(
        self, sample_dataset: Dataset, temp_dir: str
    ) -> None:
        path = Path(temp_dir) / "stable_row_ids.lance"

        lr.write_lance(
            sample_dataset,
            str(path),
            enable_stable_row_ids=True,
        )

        assert lance.dataset(str(path)).has_stable_row_ids

    def test_write_lance_with_schema(self, temp_dir: str) -> None:
        """Test write with explicit schema."""
        path = Path(temp_dir) / "schema_write.lance"

        data = pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
        dataset = ray.data.from_pandas(data)

        schema_fields: list[pa.Field[Any]] = [
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.string()),
        ]
        schema = pa.schema(schema_fields)

        lr.write_lance(dataset, str(path), schema=schema)
        assert path.exists()

    @pytest.mark.parametrize("stream", [False, True])
    def test_write_lance_with_max_bytes_per_file(
        self, temp_dir: str, stream: bool
    ) -> None:
        path = Path(temp_dir) / f"max_bytes_{stream}.lance"
        schema = pa.schema([pa.field("value", pa.string())])
        batches = [
            pa.record_batch([pa.array(["0" * 1024] * (1024 * 8))], schema=schema),
            pa.record_batch([pa.array(["1" * 1024] * (1024 * 8))], schema=schema),
        ]
        table = pa.Table.from_batches(batches)

        lr.write_lance(
            ray.data.from_arrow(table),
            str(path),
            min_rows_per_file=512,
            max_rows_per_file=table.num_rows,
            max_bytes_per_file=1024,
            stream=stream,
            batch_size=table.num_rows,
        )

        dataset = lance.dataset(str(path))
        assert dataset.count_rows() == table.num_rows
        assert len(dataset.get_fragments()) > 1

    def test_write_lance_invalid_input(self, temp_dir: str) -> None:
        """Test error handling for invalid inputs."""
        path = Path(temp_dir) / "invalid.lance"

        with pytest.raises((ValueError, AttributeError, TypeError)):
            lr.write_lance(None, str(path))  # type: ignore[arg-type]

    def test_write_with_pandas_map_batches(self, temp_dir: str) -> None:
        def map_fn(row: dict[str, Any]) -> dict[str, Any]:
            return {
                "id": row["id"],
                "name": row["name"],
                "age": row["age"],
                "score": row["score"],
                "extra": None,
            }

        def to_pd(batch: pd.DataFrame) -> pd.DataFrame:
            return batch

        schema_fields: list[pa.Field[Any]] = [
            pa.field("id", pa.int64()),
            pa.field("name", pa.string()),
            pa.field("age", pa.int32()),
            pa.field("score", pa.float64()),
            pa.field("extra", pa.string()),
        ]
        schema = pa.schema(schema_fields)
        data = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
                "age": [25, 30, 35, 40, 45],
                "score": [85.5, 92.0, 78.5, 88.0, 95.5],
            }
        )
        dataset = ray.data.from_pandas(data)
        lance_dataset_path = os.path.join(temp_dir, "lance_dataset_test.lance")
        processed_ds = dataset.map(map_fn).map_batches(
            lambda batch: to_pd(batch), batch_format="pandas"
        )
        lr.write_lance(
            processed_ds, lance_dataset_path, mode="overwrite", schema=schema
        )
        ds = lance.dataset(lance_dataset_path)
        assert ds.count_rows() == 5
        assert ds.schema == schema
        tbl = ds.to_table()
        assert set(data["name"].tolist()) == set(tbl["name"].to_pylist())

    def test_write_lance_preserves_nested_struct_fields(self, temp_dir: str) -> None:
        path = Path(temp_dir) / "nested_struct.lance"
        schema_fields: list[pa.Field[Any]] = [
            pa.field("id", pa.int64()),
            pa.field(
                "meta",
                pa.struct(
                    [
                        pa.field("userId", pa.string()),
                        pa.field("a.b", pa.string()),
                    ]
                ),
            ),
        ]
        schema = pa.schema(schema_fields)
        table = pa.Table.from_arrays(
            [
                pa.array([1, 2], type=pa.int64()),
                pa.array(
                    [
                        {"userId": "u1", "a.b": "literal dot one"},
                        {"userId": "u2", "a.b": "literal dot two"},
                    ],
                    type=schema.field("meta").type,
                ),
            ],
            schema=schema,
        )

        lr.write_lance(
            ray.data.from_arrow(table),
            str(path),
            min_rows_per_file=1,
            max_rows_per_file=1,
        )

        ds = lance.dataset(str(path))
        assert ds.schema == schema
        projected = lr.read_lance(str(path), columns=["meta.userId"]).take_all()
        literal_dot = lr.read_lance(str(path), columns=["meta.`a.b`"]).take_all()

        assert projected == [{"meta.userId": "u1"}, {"meta.userId": "u2"}]
        assert literal_dot == [
            {"meta.`a.b`": "literal dot one"},
            {"meta.`a.b`": "literal dot two"},
        ]


class TestReadLance:
    """Test cases for read_lance function."""

    @pytest.fixture
    def lance_dataset_path(self, sample_dataset: Dataset, temp_dir: str) -> str:
        """Create a Lance dataset for reading tests."""
        path = Path(temp_dir) / "test_dataset.lance"
        lr.write_lance(sample_dataset, str(path))
        return str(path)

    def test_read_lance_basic(self, lance_dataset_path: str) -> None:
        """Test basic read functionality."""
        dataset = lr.read_lance(lance_dataset_path)

        assert isinstance(dataset, Dataset)

        df = dataset.to_pandas()
        assert len(df) == 5
        assert list(df.columns) == ["id", "name", "age", "score"]

    def test_read_lance_with_columns(self, lance_dataset_path: str) -> None:
        """Test reading specific columns."""
        dataset = lr.read_lance(lance_dataset_path, columns=["id", "name"])

        df = dataset.to_pandas()
        assert list(df.columns) == ["id", "name"]
        assert len(df) == 5

    def test_read_lance_with_filter(self, lance_dataset_path: str) -> None:
        """Test reading with filter."""
        dataset = lr.read_lance(lance_dataset_path, filter="age > 30")

        df = dataset.to_pandas()
        assert len(df) == 3
        assert all(df["age"] > 30)

    def test_read_lance_columns_and_filter(self, lance_dataset_path: str) -> None:
        """Test reading with both columns and filter."""
        dataset = lr.read_lance(
            lance_dataset_path, columns=["name", "age"], filter="age >= 35"
        )

        df = dataset.to_pandas()
        assert list(df.columns) == ["name", "age"]
        assert len(df) == 3
        assert all(df["age"] >= 35)

    def test_read_lance_filter_and_count(self, lance_dataset_path: str) -> None:
        """Test reading filter and count."""
        dataset = lr.read_lance(
            lance_dataset_path, columns=["name", "age"], filter="age >= 35"
        )
        assert dataset.count() == 3

    def test_read_lance_nonexistent_path(self) -> None:
        """Test reading from non-existent path."""
        with pytest.raises((FileNotFoundError, OSError, Exception)):
            lr.read_lance("/path/that/does/not/exist")

    @pytest.fixture
    def two_fragment_path(self, temp_dir: str) -> str:
        """Create a dataset whose fragments 0 and 1 hold ids 0-3 and 4-7."""
        path = str(Path(temp_dir) / "two_fragments.lance")
        ds = lance.write_dataset(
            pa.table({"id": list(range(8))}), path, max_rows_per_file=4
        )
        assert {
            fragment.fragment_id: fragment.to_table()["id"].to_pylist()
            for fragment in ds.get_fragments()
        } == {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}
        return path

    def test_read_lance_empty_fragment_ids_warns_and_reads_all(
        self, two_fragment_path: str
    ) -> None:
        """An explicit ``[]`` still reads all fragments but warns the caller."""
        with pytest.warns(FutureWarning, match="return zero rows") as record:
            dataset = lr.read_lance(two_fragment_path, fragment_ids=[])

        future_warnings = [w for w in record if w.category is FutureWarning]
        assert len(future_warnings) == 1
        message = str(future_warnings[0].message)
        assert "omit fragment_ids or pass None" in message
        # ``stacklevel`` attributes the warning to the caller of ``read_lance``.
        assert future_warnings[0].filename == __file__
        assert sorted(row["id"] for row in dataset.take_all()) == list(range(8))

    @pytest.mark.parametrize(
        ("fragment_ids_kwargs", "expected_ids"),
        [
            pytest.param({}, list(range(8)), id="omitted"),
            pytest.param({"fragment_ids": None}, list(range(8)), id="none"),
            pytest.param({"fragment_ids": [1]}, [4, 5, 6, 7], id="fragment-1"),
            pytest.param({"fragment_ids": [999]}, [], id="no-match"),
        ],
    )
    def test_read_lance_fragment_ids_without_warning(
        self,
        two_fragment_path: str,
        fragment_ids_kwargs: dict[str, Any],
        expected_ids: list[int],
    ) -> None:
        """Omission, ``None`` and nonempty lists read without a FutureWarning."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            dataset = lr.read_lance(two_fragment_path, **fragment_ids_kwargs)

        assert [w for w in record if issubclass(w.category, FutureWarning)] == []
        assert sorted(row["id"] for row in dataset.take_all()) == expected_ids


class TestReadWrite:
    """Integration tests for read and write operations."""

    def test_write_then_read_roundtrip(
        self, sample_data: pd.DataFrame, temp_dir: str
    ) -> None:
        """Test writing data and then reading it back."""
        path = Path(temp_dir) / "roundtrip.lance"

        # Write original data
        original_dataset = ray.data.from_pandas(sample_data)
        lr.write_lance(original_dataset, str(path))

        # Read it back
        read_dataset = lr.read_lance(str(path))
        read_df = read_dataset.to_pandas().pipe(to_numpy_backed)

        # Compare data (sort by id to ensure consistent order)
        original_sorted = sample_data.sort_values("id").reset_index(drop=True)
        read_sorted = read_df.sort_values("id").reset_index(drop=True)

        pd.testing.assert_frame_equal(original_sorted, read_sorted)

    def test_append_mode(self, sample_data: pd.DataFrame, temp_dir: str) -> None:
        """Test append mode with read verification."""
        path = Path(temp_dir) / "append_test.lance"

        # Write initial data
        initial_dataset = ray.data.from_pandas(sample_data[:3])
        lr.write_lance(initial_dataset, str(path))

        # Append more data
        additional_data = pd.DataFrame(
            {
                "id": [6, 7],
                "name": ["Frank", "Grace"],
                "age": [50, 55],
                "score": [90.0, 85.0],
            }
        )
        additional_dataset = ray.data.from_pandas(additional_data)
        lr.write_lance(additional_dataset, str(path), mode="append")

        # Read all data
        full_dataset = lr.read_lance(str(path))
        full_df = full_dataset.to_pandas()

        assert len(full_df) == 5  # 3 initial + 2 appended

    def test_overwrite_mode(self, sample_dataset: Dataset, temp_dir: str) -> None:
        """Test different write modes."""
        path = Path(temp_dir) / "modes_test.lance"

        # Test create mode
        lr.write_lance(sample_dataset, str(path), mode="create")
        assert path.exists()

        # Verify initial row count
        initial_dataset = lr.read_lance(str(path))
        initial_df = initial_dataset.to_pandas()
        assert len(initial_df) == 5

        # Create dataset with 2 additional rows
        additional_data = pd.DataFrame(
            {
                "id": [6, 7],
                "name": ["Frank", "Grace"],
                "age": [50, 55],
                "score": [90.0, 85.0],
            }
        )
        extended_dataset = ray.data.from_pandas(additional_data)

        # Test overwrite mode with extended dataset
        lr.write_lance(extended_dataset, str(path), mode="overwrite")
        assert path.exists()

        # Verify row count after overwrite
        overwritten_dataset = lr.read_lance(str(path))
        overwritten_df = overwritten_dataset.to_pandas()
        assert len(overwritten_df) == 2  # Should have 2 rows after overwrite

    def test_read_lance_with_fragment_ids(
        self, sample_dataset: Dataset, temp_dir: str
    ) -> None:
        """Test reading with fragment IDs."""
        path = Path(temp_dir) / "fragment_ids_test.lance"
        lr.write_lance(
            sample_dataset, str(path), min_rows_per_file=1, max_rows_per_file=1
        )
        dataset = lr.read_lance(str(path), fragment_ids=[0, 1])
        assert dataset.count() == 2


class TestAddColumns:
    """Test cases for add_columns function."""

    def test_add_columns_basic(self, sample_dataset: Dataset, temp_dir: str) -> None:
        """Test basic add columns functionality."""
        path = Path(temp_dir) / "add_columns_test.lance"
        lr.write_lance(
            sample_dataset, str(path), min_rows_per_file=3, max_rows_per_file=3
        )

        def double_score(x: pa.RecordBatch) -> pa.RecordBatch:
            df = x.to_pandas()
            return pa.RecordBatch.from_pandas(
                pd.DataFrame({"new_column": df["score"] * 2}),
                schema=pa.schema([pa.field("new_column", pa.float64())]),
            )

        # Add columns
        lr.add_columns(
            str(path),
            transform=double_score,
            concurrency=2,
        )

        # Read it back
        dataset = lr.read_lance(str(path))
        df = dataset.to_pandas()
        assert df.columns.tolist() == ["id", "name", "age", "score", "new_column"]
        assert (df["new_column"] == df["score"] * 2).all()


class TestNamespaceReadWrite:
    """Test cases for read/write with DirectoryNamespace."""

    def test_write_and_read_with_directory_namespace(
        self, sample_data: pd.DataFrame, temp_dir: str
    ) -> None:
        """Test write and read using DirectoryNamespace."""
        table_id = ["test_table"]

        original_dataset = ray.data.from_pandas(sample_data)
        lr.write_lance(
            original_dataset,
            namespace_impl="dir",
            namespace_properties={"root": temp_dir},
            table_id=table_id,
        )

        read_dataset = lr.read_lance(
            namespace_impl="dir",
            namespace_properties={"root": temp_dir},
            table_id=table_id,
        )
        read_df = read_dataset.to_pandas().pipe(to_numpy_backed)

        original_sorted = sample_data.sort_values("id").reset_index(drop=True)
        read_sorted = read_df.sort_values("id").reset_index(drop=True)

        pd.testing.assert_frame_equal(original_sorted, read_sorted)

    def test_overwrite_with_namespace_and_matching_uri(
        self, sample_data: pd.DataFrame, temp_dir: str
    ) -> None:
        """An explicit URI the namespace agrees with is the write target."""
        import lance_namespace as ln
        from lance_namespace import DescribeTableRequest

        table_id = ["ns_matching_uri"]
        namespace_properties = {"root": temp_dir}
        lr.write_lance(
            ray.data.from_pandas(sample_data),
            namespace_impl="dir",
            namespace_properties=namespace_properties,
            table_id=table_id,
        )

        # Ask the namespace where it registered the table rather than assuming
        # the directory layout.
        namespace = ln.connect("dir", namespace_properties)
        location = namespace.describe_table(DescribeTableRequest(id=table_id)).location
        assert location is not None

        updated = sample_data.assign(score=sample_data["score"] + 1)
        lr.write_lance(
            ray.data.from_pandas(updated),
            location,
            mode="overwrite",
            namespace_impl="dir",
            namespace_properties=namespace_properties,
            table_id=table_id,
        )

        read_df = (
            lr.read_lance(
                namespace_impl="dir",
                namespace_properties=namespace_properties,
                table_id=table_id,
            )
            .to_pandas()
            .pipe(to_numpy_backed)
        )

        expected = updated.sort_values("id").reset_index(drop=True)
        actual = read_df.sort_values("id").reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, actual)

    def test_write_with_namespace_rejects_conflicting_uri(
        self, sample_data: pd.DataFrame, temp_dir: str
    ) -> None:
        """A URI the namespace does not own fails instead of being dropped."""
        import lance_namespace as ln
        from lance_namespace import DescribeTableRequest

        table_id = ["ns_conflicting_uri"]
        namespace_properties = {"root": temp_dir}
        lr.write_lance(
            ray.data.from_pandas(sample_data),
            namespace_impl="dir",
            namespace_properties=namespace_properties,
            table_id=table_id,
        )
        location = (
            ln.connect("dir", namespace_properties)
            .describe_table(DescribeTableRequest(id=table_id))
            .location
        )
        assert location is not None

        elsewhere = str(Path(temp_dir) / "elsewhere.lance")
        with pytest.raises(ValueError, match="conflicts with the provided uri"):
            lr.write_lance(
                ray.data.from_pandas(sample_data),
                elsewhere,
                mode="overwrite",
                namespace_impl="dir",
                namespace_properties=namespace_properties,
                table_id=table_id,
            )

        assert not Path(elsewhere).exists()
        assert lance.dataset(location).count_rows() == len(sample_data)


class TestDatasetOptions:
    """Test cases for dataset options in LanceDataset."""

    def test_dataset_with_version(self, sample_dataset: Dataset, temp_dir: str) -> None:
        """Test dataset options like version and block size."""
        path = Path(temp_dir) / "dataset_options_test.lance"
        lr.write_lance(sample_dataset, str(path))
        lr.write_lance(sample_dataset, str(path), mode="append")

        ds = lance.dataset(str(path))
        versions = ds.versions()
        assert len(versions) == 2
        assert len(ds) == 10

        dataset = lr.read_lance(
            str(path),
            dataset_options={
                "version": versions[0]["version"],
            },
        )
        assert dataset.count() == 5
        dataset = lr.read_lance(
            str(path),
            dataset_options={
                "version": versions[1]["version"],
            },
        )
        assert dataset.count() == 10


requires_plan_splits = pytest.mark.skipif(
    not hasattr(lance.LanceScanner, "plan_splits"),
    reason="Installed pylance has no LanceScanner.plan_splits",
)

_SPLIT_LARGE_ROWS = 20_000
_SPLIT_APPEND_ROWS = 500
_SPLIT_MAX_ROWS = 6_000


def _split_rows(start: int, count: int) -> pa.Table:
    ids = range(start, start + count)
    return pa.table(
        {
            "id": pa.array(ids, pa.int64()),
            "score": pa.array([(i * 7919 % 1000) / 1000 for i in ids], pa.float64()),
            "label": pa.array([f"row-{i}" for i in ids], pa.string()),
        }
    )


def _write_split_table(uri: str) -> None:
    """Write one large fragment, four small appends and deleted rows.

    A BTREE index on ``id`` covers the first three fragments only.
    """
    lance.write_dataset(_split_rows(0, _SPLIT_LARGE_ROWS), uri)
    for append in range(4):
        if append == 2:
            dataset = lance.dataset(uri)
            dataset.delete("id % 7 = 0")
            dataset.create_scalar_index("id", "BTREE")
        start = _SPLIT_LARGE_ROWS + append * _SPLIT_APPEND_ROWS
        lance.write_dataset(_split_rows(start, _SPLIT_APPEND_ROWS), uri, mode="append")
    lance.dataset(uri).delete("id % 11 = 0")


def _native_rows(
    uri: str,
    version: int,
    columns: Optional[list[str]] = None,
    filter: Optional[str] = None,
    fragment_ids: Optional[list[int]] = None,
    with_metadata: bool = False,
) -> list[dict[str, Any]]:
    dataset = lance.dataset(uri, version=version)
    fragments = (
        None
        if fragment_ids is None
        else [f for f in dataset.get_fragments() if f.fragment_id in fragment_ids]
    )
    rows = (
        dataset.scanner(
            columns=columns,
            filter=filter,
            fragments=fragments,
            with_row_id=True,
            with_row_address=with_metadata,
        )
        .to_table()
        .to_pylist()
    )
    if with_metadata:
        for row in rows:
            row["_fragid"] = row["_rowaddr"] >> 32
    return sorted(rows, key=lambda row: row["_rowid"])


def _ray_rows(dataset: Dataset) -> list[dict[str, Any]]:
    tables: list[pa.Table] = ray.get(dataset.to_arrow_refs())
    rows = [row for table in tables for row in table.to_pylist()]
    return sorted(rows, key=lambda row: row["_rowid"])


def _task_slices(task: ReadTask) -> list[tuple[int, int, int]]:
    read_fn = cast("partial[Any]", task.read_fn)
    return cast(list[tuple[int, int, int]], read_fn.keywords["fragment_slices"])


def _task_ids(tasks: list[ReadTask]) -> list[int]:
    """Run read tasks in this process and return the sorted ``id`` values."""
    ids = [
        value
        for task in tasks
        for block in task()
        for value in cast(pa.Table, block)["id"].to_pylist()
    ]
    return sorted(cast(list[int], ids))


@requires_plan_splits
class TestReadLanceSplits:
    """``split_options`` plans read tasks with ``LanceScanner.plan_splits``."""

    @pytest.fixture(scope="class")
    def split_table(self, tmp_path_factory: pytest.TempPathFactory) -> str:
        uri = str(tmp_path_factory.mktemp("splits") / "split_table.lance")
        _write_split_table(uri)
        return uri

    def test_max_rows_caps_physical_rows_per_task(self, split_table: str) -> None:
        source = LanceDatasource(
            split_table, split_options={"max_rows": _SPLIT_MAX_ROWS}
        )
        tasks = source.get_read_tasks(1)
        fragments = {
            f.fragment_id: f for f in lance.dataset(split_table).get_fragments()
        }

        assert all(
            sum(row_count for _, _, row_count in _task_slices(task)) <= _SPLIT_MAX_ROWS
            for task in tasks
        )
        assert sum(any(f == 0 for f, _, _ in _task_slices(task)) for task in tasks) > 1
        for task in tasks:
            assert task.metadata.num_rows is None
            assert task.metadata.size_bytes is None
            named = dict.fromkeys(f for f, _, _ in _task_slices(task))
            assert task.metadata.input_files == tuple(
                data_file.path
                for fragment_id in named
                for data_file in fragments[fragment_id].data_files()
            )

    def test_empty_split_options_plans_one_task_per_fragment(
        self, split_table: str
    ) -> None:
        tasks = LanceDatasource(split_table, split_options={}).get_read_tasks(64)

        assert [_task_slices(task) for task in tasks] == [
            [(fragment.fragment_id, 0, fragment.metadata.physical_rows)]
            for fragment in lance.dataset(split_table).get_fragments()
        ]

    @pytest.mark.parametrize(
        "read_args",
        [
            pytest.param({}, id="full"),
            pytest.param({"filter": "id >= 5000 AND id < 21500"}, id="indexed"),
            pytest.param({"filter": "score >= 0.5"}, id="unindexed"),
            pytest.param({"columns": ["score"]}, id="columns"),
            pytest.param({"fragment_ids": [0, 3]}, id="fragment_ids"),
            pytest.param({"with_metadata": True}, id="with_metadata"),
            pytest.param({"filter": "id < 0"}, id="no_match"),
        ],
    )
    def test_split_read_matches_native_scan(
        self, split_table: str, read_args: dict[str, Any]
    ) -> None:
        version = lance.dataset(split_table).version
        dataset = lr.read_lance(
            split_table,
            dataset_options={"version": version},
            scanner_options={"with_row_id": True},
            split_options={"max_rows": _SPLIT_MAX_ROWS},
            **read_args,
        )

        assert _ray_rows(dataset) == _native_rows(split_table, version, **read_args)

    def test_append_after_read_lance_does_not_change_result(
        self, split_table: str, tmp_path: Path
    ) -> None:
        uri = str(tmp_path / "appended.lance")
        shutil.copytree(split_table, uri)
        version = lance.dataset(uri).version
        dataset = lr.read_lance(
            uri,
            scanner_options={"with_row_id": True},
            split_options={"max_rows": _SPLIT_MAX_ROWS},
        )
        lance.write_dataset(_split_rows(10**6, _SPLIT_MAX_ROWS * 2), uri, mode="append")
        assert lance.dataset(uri).version == version + 1

        assert _ray_rows(dataset) == _native_rows(uri, version)

    @pytest.mark.parametrize(
        ("empty", "read_args"),
        [
            pytest.param(False, {"scanner_options": {"limit": 10}}, id="limit"),
            pytest.param(
                True, {"scanner_options": {"limit": 10}}, id="limit_empty_table"
            ),
            pytest.param(
                False,
                {"dataset_options": {"default_scan_options": {"limit": {"n": 10}}}},
                id="default_limit",
            ),
        ],
    )
    def test_lance_refusal_propagates(
        self, split_table: str, tmp_path: Path, empty: bool, read_args: dict[str, Any]
    ) -> None:
        uri = split_table
        if empty:
            uri = str(tmp_path / "empty.lance")
            lance.write_dataset(pa.table({"id": pa.array([], pa.int64())}), uri)
            assert not lance.dataset(uri).get_fragments()

        with pytest.raises(NotImplementedError, match="sets limit"):
            lr.read_lance(uri, split_options={"max_rows": _SPLIT_MAX_ROWS}, **read_args)

    def test_fragment_ids_override_scanner_option_fragments(
        self, tmp_path: Path
    ) -> None:
        uri = str(tmp_path / "scoped.lance")
        ids = pa.array(range(8), pa.int64())
        dataset = lance.write_dataset(pa.table({"id": ids}), uri, max_rows_per_file=4)
        first, second = dataset.get_fragments()
        source = LanceDatasource(
            uri,
            fragment_ids=[second.fragment_id],
            scanner_options={"fragments": [first]},
            split_options={"max_rows": 2},
        )

        assert _task_ids(source.get_read_tasks(1)) == [4, 5, 6, 7]

    @pytest.mark.parametrize(
        ("default_filter", "scanner_options", "planned", "expected"),
        [
            pytest.param("_rowaddr = 0", {}, {0}, [0], id="pruning_default"),
            pytest.param(
                "id % 2 = 0", {"filter": None}, {0, 1}, [0, 2, 4, 6], id="filter_none"
            ),
        ],
    )
    def test_default_scan_options_apply_to_planner_and_workers(
        self,
        tmp_path: Path,
        default_filter: str,
        scanner_options: dict[str, Any],
        planned: set[int],
        expected: list[int],
    ) -> None:
        uri = str(tmp_path / "defaults.lance")
        ids = pa.array(range(8), pa.int64())
        lance.write_dataset(pa.table({"id": ids}), uri, max_rows_per_file=4)
        defaults = {"filter": default_filter}
        tasks = LanceDatasource(
            uri,
            dataset_options={"default_scan_options": defaults},
            scanner_options=scanner_options,
            split_options={"max_rows": 2},
        ).get_read_tasks(1)

        assert {f for task in tasks for f, _, _ in _task_slices(task)} == planned
        native = lance.dataset(uri, default_scan_options=defaults)
        native_ids = native.scanner(**scanner_options).to_table()["id"].to_pylist()
        assert _task_ids(tasks) == native_ids == expected

    @pytest.mark.parametrize("scope_key", ["fragments", "with_fragments"])
    @pytest.mark.parametrize("as_iterator", [False, True], ids=["list", "iterator"])
    def test_planned_slices_override_default_fragment_scope(
        self, tmp_path: Path, as_iterator: bool, scope_key: str
    ) -> None:
        uri = str(tmp_path / "default_scope.lance")
        ids = pa.array(range(8), pa.int64())
        dataset = lance.write_dataset(pa.table({"id": ids}), uri, max_rows_per_file=4)
        first, second = dataset.get_fragments()
        if as_iterator:
            # The default scope plans the second fragment only.
            read_args: dict[str, Any] = {
                "dataset_options": {
                    "default_scan_options": {scope_key: (f for f in [second])}
                }
            }
        else:
            # Explicit fragment IDs override a conflicting default scope.
            read_args = {
                "dataset_options": {"default_scan_options": {scope_key: [first]}},
                "fragment_ids": [second.fragment_id],
            }
        tasks = LanceDatasource(
            uri, split_options={"max_rows": 2}, **read_args
        ).get_read_tasks(1)

        for task in tasks:
            ray.cloudpickle.dumps(task)
        assert _task_ids(tasks) == [4, 5, 6, 7]

    @pytest.mark.parametrize(
        "via, ignored",
        [
            pytest.param(
                "default_scan_options",
                lambda: (n for n in ["id_idx"]),
                id="default_generator",
            ),
            pytest.param(
                "default_scan_options",
                lambda: {"index_names": (n for n in ["id_idx"])},
                id="default_nested_generator",
            ),
            pytest.param(
                "default_scan_options",
                lambda: {"index_names": iter(["id_idx"])},
                id="default_nested_iter",
            ),
            pytest.param(
                "scanner_options",
                lambda: (n for n in ["id_idx"]),
                id="scanner_generator",
            ),
            pytest.param(
                "scanner_options", lambda: iter(["id_idx"]), id="scanner_iter"
            ),
        ],
    )
    def test_iterator_scan_options_survive_task_pickling(
        self, tmp_path: Path, via: str, ignored: Any
    ) -> None:
        uri = str(tmp_path / "iterator_options.lance")
        lance.write_dataset(pa.table({"id": pa.array(range(4), pa.int64())}), uri)
        lance.dataset(uri).create_scalar_index("id", "BTREE", name="id_idx")
        appended = pa.table({"id": pa.array(range(4, 8), pa.int64())})
        lance.write_dataset(appended, uri, mode="append")

        # With fast_search, a scan that used the index would skip the append.
        def options() -> dict[str, Any]:
            return {"ignored_scalar_indices": ignored(), "fast_search": True}

        if via == "scanner_options":
            native = lance.dataset(uri).scanner(filter="id >= 1", **options())
            source_kwargs: dict[str, Any] = {"scanner_options": options()}
        else:
            native = lance.dataset(uri, default_scan_options=options()).scanner(
                filter="id >= 1"
            )
            source_kwargs = {"dataset_options": {"default_scan_options": options()}}
        expected = cast(list[int], native.to_table()["id"].to_pylist())
        tasks = LanceDatasource(
            uri, filter="id >= 1", split_options={"max_rows": 2}, **source_kwargs
        ).get_read_tasks(1)

        restored = [ray.cloudpickle.loads(ray.cloudpickle.dumps(t)) for t in tasks]
        assert _task_ids(restored) == sorted(expected) == list(range(1, 8))

    def test_explicit_blob_projection_overrides_default_projection(
        self, tmp_path: Path
    ) -> None:
        uri = str(tmp_path / "default_projection_blob.lance")
        payloads = [b"a", None, b"", b"d"]
        schema = pa.schema([pa.field("id", pa.int64()), blob_field("blob")])
        table = pa.table(
            {"id": pa.array(range(4), pa.int64()), "blob": blob_array(payloads)},
            schema=schema,
        )
        lance.write_dataset(table, uri, data_storage_version="2.2")
        tasks = LanceDatasource(
            uri,
            columns=["blob"],
            dataset_options={"default_scan_options": {"columns": ["id"]}},
            split_options={"max_rows": 2},
        ).get_read_tasks(1)

        blobs = [
            value
            for task in tasks
            for block in task()
            for value in cast(pa.Table, block)["blob"].to_pylist()
        ]
        assert blobs == payloads


@pytest.mark.parametrize(
    "split_options",
    [
        pytest.param(None, id="whole_fragments"),
        pytest.param({"max_rows": 2}, id="split", marks=requires_plan_splits),
    ],
)
def test_empty_fragment_ids_read_like_omitted(
    tmp_path: Path, split_options: Optional[dict[str, Any]]
) -> None:
    uri = str(tmp_path / "empty_fragment_ids.lance")
    ids = pa.array(range(8), pa.int64())
    lance.write_dataset(pa.table({"id": ids}), uri, max_rows_per_file=4)

    omitted = LanceDatasource(uri, split_options=split_options).get_read_tasks(2)
    empty = LanceDatasource(
        uri, fragment_ids=[], split_options=split_options
    ).get_read_tasks(2)

    assert [task.metadata.input_files for task in empty] == [
        task.metadata.input_files for task in omitted
    ]
    assert _task_ids(empty) == _task_ids(omitted) == list(range(8))


def test_split_options_require_plan_splits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delattr(lance.LanceScanner, "plan_splits", raising=False)

    with pytest.raises(
        NotImplementedError,
        match=rf"LanceScanner\.plan_splits.*pylance {re.escape(lance.__version__)}",
    ):
        lr.read_lance(str(tmp_path / "unused.lance"), split_options={"max_rows": 10})


@pytest.mark.parametrize(
    "ship_manifest", [True, False], ids=["planned_manifest", "no_manifest"]
)
@pytest.mark.parametrize(
    "split_options",
    [
        pytest.param(None, id="whole_fragments"),
        pytest.param({"max_rows": 60}, id="split", marks=requires_plan_splits),
    ],
)
def test_read_task_after_table_replaced(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    split_options: Optional[dict[str, Any]],
    ship_manifest: bool,
) -> None:
    """Record what a planned task reads once its table has been replaced.

    The replacement has the same path, commit count and fragment sizes, so a
    raw Lance open at the planned version reads the new table without error.
    A worker that opens the planned manifest looks for the old data files; a
    worker without it reads the new table's rows. This records the current
    behavior: lance-ray does not check table identity on the worker.
    """
    monkeypatch.setattr(LanceDatasource, "READ_FRAGMENTS_MAX_ATTEMPTS", 1)
    if not ship_manifest:
        monkeypatch.setattr(
            LanceDatasource, "_get_serialized_manifest", lambda self: None
        )
    uri = str(tmp_path / "replaced.lance")

    def write_table(first_id: int) -> None:
        ids = pa.array(range(first_id, first_id + 250), pa.int64())
        lance.write_dataset(pa.table({"id": ids[:200]}), uri, max_rows_per_file=100)
        lance.write_dataset(pa.table({"id": ids[200:]}), uri, mode="append")

    write_table(0)
    version = lance.dataset(uri).version
    tasks = LanceDatasource(uri, split_options=split_options).get_read_tasks(1)
    assert (len(tasks) > 1) is (split_options is not None)

    shutil.rmtree(uri)
    write_table(1000)
    assert lance.dataset(uri).version == version

    if ship_manifest:
        with pytest.raises(pa.ArrowInvalid, match=r"LanceError\(IO\).*Not found"):
            for task in tasks:
                list(task())
    else:
        assert _task_ids(tasks) == list(range(1000, 1250))


try:
    from lance import DatasetBasePath, blob_array, blob_field
except Exception:

    class _Missing:
        pass

    DatasetBasePath = _Missing  # type: ignore[assignment,misc]
    blob_array = _Missing  # type: ignore[assignment]
    blob_field = _Missing  # type: ignore[assignment]


class TestMultiBaseLayout:
    """Tests for multi-base layout (multiple DatasetBasePath) support.

    These tests verify that lance-ray correctly handles datasets with
    multiple base paths, including auto-assignment of unique base path
    IDs when the user does not specify them explicitly.

    Background:
        pylance's ``DatasetBasePath`` defaults ``id`` to 0.  When
        ``lance.write_dataset`` is used directly, the Rust layer
        automatically re-assigns duplicate-zero IDs to unique values
        (1, 2, 3, …).  However, lance-ray splits write and commit into
        two steps (``write_fragments`` → ``LanceOperation.Overwrite`` →
        ``LanceDataset.commit``), and the ``commit`` path does **not**
        perform auto-assignment.  Without a fix in lance-ray's
        ``normalize_initial_bases``, multiple bases without explicit IDs
        will all carry ``id=0`` and trigger a Rust-level
        ``Duplicate base path ID 0`` error.
    """

    @pytest.mark.skipif(
        bool(missing_fragment_write_options("target_all_bases")),
        reason=fragment_write_options_skip_reason("target_all_bases"),
    )
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("target_all_bases", [True, False])
    def test_target_all_bases_write_modes(
        self, tmp_path: Path, stream: bool, target_all_bases: bool
    ) -> None:
        root = tmp_path / "dataset.lance"
        bases = [tmp_path / "base_a", tmp_path / "base_b"]
        for base in bases:
            base.mkdir()
        initial_bases = [
            DatasetBasePath(path=base.as_uri(), name=base.name) for base in bases
        ]
        table = pa.table({"id": list(range(6))})
        ray_ds = ray.data.from_arrow(table)
        directories = [root / "data", *bases]

        for mode in ("create", "append", "overwrite"):
            before = [set(directory.rglob("*.lance")) for directory in directories]
            lr.write_lance(
                ray_ds,
                str(root),
                mode=mode,
                initial_bases=initial_bases if mode == "create" else None,
                target_all_bases=target_all_bases,
                min_rows_per_file=1,
                max_rows_per_file=1,
                data_storage_version="stable",
                stream=stream,
                batch_size=3,
            )
            written = [
                set(directory.rglob("*.lance")) - previous
                for directory, previous in zip(directories, before, strict=True)
            ]
            assert bool(written[0]) is target_all_bases
            assert written[1] and written[2]
            dataset = lance.dataset(str(root))
            expected_ids = list(range(6)) * (2 if mode == "append" else 1)
            assert (
                dataset.to_table()
                .sort_by("id")
                .equals(pa.table({"id": sorted(expected_ids)}))
            )

    def test_multiple_initial_bases_without_explicit_id(self, temp_dir: str) -> None:
        """Multiple DatasetBasePath objects without explicit id should not collide.

        When the user provides two (or more) ``DatasetBasePath`` objects
        without specifying ``id``, they both default to 0.  lance-ray
        must auto-assign unique IDs before committing, otherwise the
        Rust layer rejects the transaction with
        ``Duplicate base path ID 0 detected``.
        """
        base1_dir = Path(temp_dir) / "base1"
        base2_dir = Path(temp_dir) / "base2"
        base1_dir.mkdir()
        base2_dir.mkdir()

        uri = str(Path(temp_dir) / "multi_base_no_id.lance")

        table = pa.table(
            {
                "id": [1, 2, 3],
                "value": ["a", "b", "c"],
            }
        )
        ray_ds = ray.data.from_arrow(table)

        lr.write_lance(
            ray_ds,
            uri=uri,
            mode="create",
            initial_bases=[
                DatasetBasePath(path=base1_dir.as_uri(), name="base1"),
                DatasetBasePath(path=base2_dir.as_uri(), name="base2"),
            ],
        )

        ds = lance.dataset(uri)
        assert ds.count_rows() == 3

        base_paths = ds._ds.base_paths()
        assert len(base_paths) >= 2
        base_ids = list(base_paths.keys())
        assert len(set(base_ids)) == len(base_ids), (
            f"Base path IDs must be unique, got: {base_paths}"
        )

    @pytest.mark.skipif(
        bool(missing_fragment_write_options("base_store_params")),
        reason=fragment_write_options_skip_reason("base_store_params"),
    )
    def test_multiple_initial_bases_with_blob_v2(self, temp_dir: str) -> None:
        """Multi-base write/read with blob v2 columns and no explicit IDs.

        This is the full end-to-end scenario: blob data lives across
        multiple base paths, each with potentially different storage
        credentials.  Without auto-assigned IDs the commit fails.
        """
        base1_dir = Path(temp_dir) / "blob_base1"
        base2_dir = Path(temp_dir) / "blob_base2"
        base1_dir.mkdir()
        base2_dir.mkdir()

        uri = str(Path(temp_dir) / "multi_base_blob.lance")

        inline_payload = b"inline-bytes"
        schema = pa.schema(
            [
                pa.field("id", pa.int64()),
                blob_field("blob", nullable=True),
            ]
        )

        table = pa.table(
            {
                "id": [1, 2],
                "blob": blob_array([inline_payload, None]),
            },
            schema=schema,
        )
        ray_ds = ray.data.from_arrow(table)

        base_store_params: dict[str, dict[str, Any]] = {
            base1_dir.as_uri(): {},
            base2_dir.as_uri(): {},
        }

        lr.write_lance(
            ray_ds,
            uri=uri,
            mode="create",
            schema=schema,
            data_storage_version="2.2",
            base_store_params=base_store_params,
            initial_bases=[
                DatasetBasePath(path=base1_dir.as_uri(), name="blob_base1"),
                DatasetBasePath(path=base2_dir.as_uri(), name="blob_base2"),
            ],
        )

        ds = lance.dataset(uri, base_store_params=base_store_params)
        assert ds.count_rows() == 2

        base_paths = ds._ds.base_paths()
        assert len(base_paths) >= 2
        base_ids = list(base_paths.keys())
        assert len(set(base_ids)) == len(base_ids), (
            f"Base path IDs must be unique, got: {base_paths}"
        )

    def test_explicit_ids_are_preserved(self, temp_dir: str) -> None:
        """When the user provides explicit IDs, they must be preserved."""
        base1_dir = Path(temp_dir) / "explicit_base1"
        base2_dir = Path(temp_dir) / "explicit_base2"
        base1_dir.mkdir()
        base2_dir.mkdir()

        uri = str(Path(temp_dir) / "multi_base_explicit_id.lance")

        table = pa.table(
            {
                "id": [1, 2],
                "value": ["x", "y"],
            }
        )
        ray_ds = ray.data.from_arrow(table)

        lr.write_lance(
            ray_ds,
            uri=uri,
            mode="create",
            initial_bases=[
                DatasetBasePath(path=base1_dir.as_uri(), name="base1", id=5),
                DatasetBasePath(path=base2_dir.as_uri(), name="base2", id=10),
            ],
        )

        ds = lance.dataset(uri)
        assert ds.count_rows() == 2

        base_paths = ds._ds.base_paths()
        assert 5 in base_paths
        assert 10 in base_paths

    def test_mixed_explicit_and_implicit_ids(self, temp_dir: str) -> None:
        """One base with explicit id, one without — no collision."""
        base1_dir = Path(temp_dir) / "mixed_base1"
        base2_dir = Path(temp_dir) / "mixed_base2"
        base1_dir.mkdir()
        base2_dir.mkdir()

        uri = str(Path(temp_dir) / "multi_base_mixed_id.lance")

        table = pa.table(
            {
                "id": [1, 2],
                "value": ["x", "y"],
            }
        )
        ray_ds = ray.data.from_arrow(table)

        lr.write_lance(
            ray_ds,
            uri=uri,
            mode="create",
            initial_bases=[
                DatasetBasePath(path=base1_dir.as_uri(), name="base1", id=3),
                DatasetBasePath(path=base2_dir.as_uri(), name="base2"),
            ],
        )

        ds = lance.dataset(uri)
        assert ds.count_rows() == 2

        base_paths = ds._ds.base_paths()
        assert 3 in base_paths
        base_ids = list(base_paths.keys())
        assert len(set(base_ids)) == len(base_ids), (
            f"Base path IDs must be unique, got: {base_paths}"
        )

    def test_dataset_root_base_gets_id_zero(self, temp_dir: str) -> None:
        """A base with is_dataset_root=True should receive id=0."""
        base1_dir = Path(temp_dir) / "root_base"
        base2_dir = Path(temp_dir) / "extra_base"
        base1_dir.mkdir()
        base2_dir.mkdir()

        uri = str(Path(temp_dir) / "multi_base_root.lance")

        table = pa.table(
            {
                "id": [1, 2],
                "value": ["x", "y"],
            }
        )
        ray_ds = ray.data.from_arrow(table)

        lr.write_lance(
            ray_ds,
            uri=uri,
            mode="create",
            initial_bases=[
                DatasetBasePath(
                    path=base1_dir.as_uri(), name="root", is_dataset_root=True
                ),
                DatasetBasePath(path=base2_dir.as_uri(), name="extra"),
            ],
        )

        ds = lance.dataset(uri)
        assert ds.count_rows() == 2

        base_paths = ds._ds.base_paths()
        assert 0 in base_paths
