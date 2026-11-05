# Versions and Compatibility

The source baseline is Lance-Ray `2fd48cf` (0.5.0). The companion Lance
notes describe `0be7b72ad` (16.0.0-beta.14). [Architecture overview](00-overview.md) · [Lance reference revision](https://github.com/geserdugarov/lance-open-source/blob/4c14b233541de4ec8b31ea11e05e070bb85c2329/plans/docs/00-overview.md)

## 1. Four different version domains

| Version | Example at this baseline | Source of truth |
|---|---|---|
| Lance-Ray package | `0.5.0` | [pyproject.toml](../../pyproject.toml), [__init__.py](../../lance_ray/__init__.py) |
| Dependency distribution | Locked `pylance==15.0.0`, `ray==2.58.0` | [uv.lock](../../uv.lock) |
| Dataset snapshot | Numeric `dataset.version` passed to native reads/commits | The dataset manifest and opened handle |
| Data storage format | `data_storage_version` such as a native `stable` selector | The installed pylance writer and persisted dataset metadata |

These values are independent. A Lance-Ray release number does not select a
Lance file format. Upgrading pylance does not, by itself, demonstrate that
all existing datasets were rewritten. Opening dataset version 12 refers to
a data snapshot, not a library major release.

An index segment also carries native metadata, including its build version
and covered fragments. Publication passes these objects to Lance, which
validates them against the publication snapshot.

## 2. Declared versus locked dependencies

| Component | Declared requirement | Checked-in lockfile |
|---|---|---|
| Python | `>=3.10,<3.14` | Interpreter selected within this range |
| Ray Data | `ray[data]>=2.41.0` | `2.58.0` |
| Pylance | `pylance>=15.0.0` | `15.0.0` |
| PyArrow | `>=17.0.0` | `20.0.0` |
| Lance namespace | Unbounded direct requirement | `0.13.0` |

The lockfile selects pylance 15.0.0 from PyPI. The distribution is named
`pylance` and its Python import is `lance`.

Inspect installed distribution versions without assuming the metadata of a
different checkout:

```bash
uv run --frozen python -c 'from importlib.metadata import version; print({name: version(name) for name in ("lance-ray", "pylance", "ray", "pyarrow", "lance-namespace")})'
```

The upper bounds of these dependency ranges are largely open. Passing one
locked environment is evidence for that environment, not a compatibility
matrix for every allowed future release.

## 3. Compatibility branches in the integration

| Location | Adaptation | Limit of the adaptation |
|---|---|---|
| `utils.get_namespace_kwargs` | Pylance 5+ uses `namespace_client` and `table_id`; older branch uses `namespace` and optional provider | Retained older code does not lower the declared pylance minimum |
| `utils.get_write_fragments_kwargs` | Adapts namespace credentials at the fragment writer boundary | Dataset-open keywords and writer keywords are not interchangeable |
| `LanceDatasource.get_read_tasks` | Inspects whether Ray `BlockMetadata` takes `schema` | Does not validate all Ray private APIs |
| `LanceDatasource._get_storage_options` | Tries `initial_storage_options`, then `_storage_options` | Falls back only for missing attributes |
| `LanceDatasource._get_serialized_manifest` | Uses the native serialized manifest when exposed | Workers still receive the numeric version if it is unavailable |
| `_BaseLanceDatasink.on_write_complete` | Handles results with or without `write_returns` | Result payloads must still contain compatible fragment/schema metadata |
| `merge_index_metadata_compat` | Typed scalar metadata merge, then UUID-only fallback on `TypeError` | Does not supply missing vector APIs |
| `_declare_table_with_fallback` | Namespace `declare_table`, then `create_empty_table` | Falls back for missing/unimplemented APIs, not every server failure |
| `utils.array_split` | `itertools.batched` on Python 3.12+, `more_itertools.divide` before it | Exact fragment grouping can differ by interpreter branch |

### Distributed Python APIs at the two revisions

| Operation | Locked pylance 15.0.0 | Lance core at `0be7b72ad` |
| --- | --- | --- |
| Project and filter by fragment | `scanner(fragments=..., columns=..., filter=...)` | Also exposes candidate fragment IDs via `fragment_ids(filter=...)` |
| Plan size-bounded scan work | Lance-Ray groups whole fragments in Python | `LanceScanner.plan_splits(max_rows=..., max_bytes=...)` produces groups for `scanner(fragment_slices=...)` |
| Route a vector search | `scanner(nearest=..., index_segments=..., fast_search=True)` | The Rust retrieval API also resolves row-level fallback for updated indexed vectors |
| Fetch ranked rows by logical ID | The Python dataset lacks the public `take_row_ids` method | `take_row_ids` accepts Arrow row IDs and a missing-row policy |
| Publish index segments | `create_index_uncommitted` and `commit_existing_index_segments` | The native lifecycle also documents how publication validates effective coverage under concurrent updates |

Use the locked Python signatures when changing a Ray entry point. The
reference checkout supplies the native semantics for proposed integrations.
[Python split planner](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/python/python/lance/_dataset/scanner.py) · [Python dataset API](https://github.com/lance-format/lance/blob/0be7b72ad752432249a87435eb88509fc9c62a99/python/python/lance/dataset.py)

## 4. Storage-format defaults

The source has multiple routes to a native writer:

| Route | Default behavior in Lance-Ray |
|---|---|
| `write_lance(stream=False)` | Passes `data_storage_version=None` through the datasink and `write_fragment` |
| Direct `write_fragment` | Passes its default `None` to native `write_fragments` |
| `LanceFragmentWriter` | With default `use_legacy_format=False` and no explicit format, resolves to `stable` and emits a deprecation warning |
| `write_lance(stream=True)` | Constructs `LanceFragmentWriter`, so that compatibility default applies |

Supplying `data_storage_version` explicitly prevents the fragment writer's
legacy-option branch from choosing the selector. If `use_legacy_format=True`
and the format is absent, that branch selects `legacy`; explicitly setting
the legacy option to `None` leaves the format unset.

Some existing public docstrings assign numeric defaults or call the default
legacy. The actual call paths above are the integration behavior at this
snapshot. Resolve what `None` or `stable` means in the installed pylance
version before documenting an exact file format. Do not import the selector
mapping from an unrelated newer Lance source tree.

BlobV2 extension support, external base-path registration, and runtime
per-base storage options similarly depend on native APIs. Lance-Ray passes
metadata and connection options; it does not define those persisted formats.

## 5. Environment and validation

From the project root:

```bash
uv sync --frozen --extra dev --extra docs
uv run --frozen ruff check
uv run --frozen ruff format --check .
uv run --frozen mypy
uv run --frozen pytest -v
```

PR CI in [pr.yaml](../../.github/workflows/pr.yaml) installs the `dev` extra
and runs Ruff, strict mypy and pytest on Python 3.10. Ruff's configured target is
also Python 3.10. Running locally on a later supported Python version does
not replace the minimum-version check for syntax or stdlib changes.

The Makefile's `lint`, `typecheck`, `fix`, `build`, and `test` targets first run `uv lock`.
Direct frozen commands are useful when preserving the checked-in dependency
resolution. Use `uv lock` deliberately for dependency changes and inspect
the resulting diff for unrelated upgrades.

[tests/conftest.py](../../tests/conftest.py) initializes one Ray cluster for
the pytest session, with four local CPUs and an isolated temporary directory
by default. `RAY_TEST_ADDRESS` can select an existing cluster. The setup hook
in [tests/_ray_test_support.py](../../tests/_ray_test_support.py) patches
container-related psutil/profiler/log-file issues in both driver and workers.
Those test accommodations are not production guarantees from Lance-Ray.

| Changed surface | Useful validation |
|---|---|
| Argument forwarding, models, actor retries and cleanup | `tests/test_vector_index_options.py` |
| Fragment grouping, segment ownership, global top-k | `tests/test_fragment_distribution.py`, `tests/test_distributed_search.py` |
| Mixed indexed/flat scores | `tests/test_search_distance_semantics.py`, `tests/test_search_hamming.py` |
| Native index protocols, namespace builds, queries | `tests/test_distributed_indexing.py` |
| I/O, base-path registration, write modes | `tests/test_basic_read_write.py`, `tests/test_fragment.py` |
| Legacy and V2 blob behavior | `tests/test_blob.py`, `tests/test_blob_v2.py` |
| Compaction plans and commits | `tests/test_distributed_compaction.py` |
| Physical-address column alignment | `tests/test_add_columns_from.py` |

Use the multi-fragment integration tests for native behavior and the
option tests for dispatch and model forwarding. Report version and
capability skips alongside the pass count.

For user-guide changes, build locally with:

```bash
uv run --frozen mkdocs build -f docs/mkdocs.yml --site-dir /tmp/lance-ray-site
```

The architecture notes under `plans/docs/` are repository documentation and
are linked from the root README. They are outside MkDocs' `docs/src` tree;
check their relative links and Python examples separately.

## 6. Dependency and release work

For a dependency change, inspect the actual native and Ray APIs this project
uses, update both requirement and lockfile, and validate affected workflows.
Pay particular attention to private Ray imports, native objects returned
from workers, namespace keyword changes, and post-build publication methods.
Preserving only import success is insufficient for these boundaries.

[.bumpversion.toml](../../.bumpversion.toml) records the package version and
the files updated by [ci/bump_version.py](../../ci/bump_version.py). Release
work must keep it, `pyproject.toml`, `lance_ray/__init__.py`, and the package
entry in `uv.lock` consistent.

The checked-in [Python release workflow](../../.github/workflows/python-release.yml)
builds a wheel and source distribution. Published beta/rc tags route to Fury;
other release tags route to PyPI. Manual inputs can select the destination
and a dry-run mode. This describes the workflow configuration, not permission
to trigger a publication during ordinary development.

The dependency timer and update workflow under `.github/workflows/` automate
pylance-update work. Their presence does not establish that the checked-in
lockfile always matches the latest release. Use source, lockfile, and test
results together when stating compatibility.
