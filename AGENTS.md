# ConfUSIus Agent Guidelines

## What is ConfUSIus

ConfUSIus is a Python library for functional ultrasound imaging (fUSI) analysis:
loading, registering, extracting signals from, and visualizing spatially referenced
voxel data (fUSI recordings, brain atlas volumes, decomposition maps, displacement
fields, ...), built on `xarray`.

This is a **beta package** under rapid iteration. Backward compatibility is not a
concern: make breaking API changes when they improve the design.

## Data Model: VoxelData

Every spatial array in ConfUSIus is a **VoxelData array**: an `xarray.DataArray`
following the model of the external `voxeldata` package. `.vd` is VoxelData's geometry
accessor; `.fusi` is ConfUSIus's fUSI analysis layer. A VoxelData array always has:

- Dims `(*nonspatial_dims, k, j, i)`: leading dims (`time`, `pose`, extra dims) come in
  any order; native voxel indices `k`/`j`/`i` are mandatory and last.
- A `voxeldata.VoxelToWorldIndex` on `z`/`y`/`x`, which derives world coordinates
  lazily from one `(4, 4)` affine or a stack indexed by `geometry_dims`. World
  coordinates are never stored directly.
- One affine per pose whenever a `pose` dim exists, even for a single pose. This is a
  ConfUSIus rule, stricter than VoxelData, which also accepts a shared affine.
- Space transforms on the index (`.vd.transforms`, `.vd.assign_transforms`,
  `.vd.drop_transforms`), never in `attrs["affines"]`. Each maps world space to the
  space named by its key: `"brain"`, not `"world_to_brain"`. Say "space", not "frame":
  "frame" means a time frame of a recording.

Ownership:

- VoxelData owns geometry, space transforms, generic mask/label validation, extraction
  (`.vd.extract_with_mask`/`.vd.extract_with_labels`/`.vd.unmask`), and Zarr
  persistence. Use `voxeldata` or `.vd` directly; never re-export or reimplement them.
  Don't extend the deprecated stubs removed in 0.12.0 (`confusius.extract`, the affine
  functions in `confusius.xarray`, `.fusi.translate`/`rotate`/..., `ensure_voxeldata`).
- ConfUSIus owns acquisition policy: constructor defaults, loaders, timing and
  `slice_time` semantics, and the acquisition-aware validators in
  `confusius.validation`.
- Depend on the published `voxeldata` release, never a local or Git source. Test
  against a sibling checkout with `uv run --with-editable ../voxeldata pytest ...`.

Working with VoxelData:

- Build arrays with `confusius.xarray.create_voxeldata`, whatever they hold, IQ data
  included; IQ metadata (`transmit_frequency`, `beamforming_sound_velocity`) are plain
  attrs. Wrap an existing DataArray with `voxeldata.assign_index` only in I/O boundary
  code.
- Validate with `confusius.validation.validate_voxeldata`/`canonicalize_voxeldata`.
  Enable their `require_*` flags (`require_time`, `require_dtype`,
  `require_velocity_attrs`, ...) only when needed.
- Read geometry through `.vd` (`.vd.voxel_to_world`, `.vd.world_units`, ...): VoxelData
  has no getter functions. `confusius._utils.geometry.has_voxel_to_world_index` tests
  for VoxelData without raising.
- Relabel geometry dims with `.vd.assign_geometry_coords()`, never `assign_coords`;
  `.reindex()` and alignment on geometry dims are unsupported.
- `.vd.convert_world_units()` converts; `.vd.set_world_units()` only relabels. Mixing
  world units raises.
- In docstrings and docs, say "VoxelData array"; "DataArray following the VoxelData
  model" only when introducing the concept; "VoxelData geometry" for the
  affine/index/coordinate semantics alone.

**There is no second data shape.** A function given a non-VoxelData DataArray raises.
Never add branches for plain `z`/`y`/`x` dims, or fallbacks for when
`has_voxel_to_world_index(data)` is `False`. Two exceptions:

1. **I/O boundary code** (`io/nifti.py`, `io/scan.py`, ...) that builds the index from
   a file format. Its output must be VoxelData.
2. **Dual-input consumers** documented to accept VoxelData or an already-reduced
   `(time, region)` signals table (`compute_compcor_confounds`,
   `apply_statistical_threshold`, `plot_carpet`). They branch on
   `has_voxel_to_world_index` through `confusius._utils.mask`'s
   `validate_spatial_or_feature_mask` and `select_masked_features`; don't reimplement
   the branch. Spatial functions (`.vd.extract_with_mask`, `.vd.unmask`,
   `canonicalize_mask`, `canonicalize_labels`, ...) stay VoxelData-only, as does
   `_BaseFUSIDecomposer` (PCA/FastICA/NMF): use scikit-learn on signals tables.

Array backends:

- Samples may be NumPy, CuPy, or Dask arrays of either; functions keep the input's
  backend. Pick array and SciPy-like modules with
  `confusius._utils.backends.get_array_modules`; never call `.values` or `np.asarray`
  on samples. Small host-only arrays (masks, confounds, design matrices, summaries) go
  through `to_numpy`; plotting and other host-only consumers take `move_to_host`.
- Under Dask, CuPy chunks reject NumPy operands: avoid scalar fills such as
  `.where(cond, np.nan)` (use `.where(cond)`) and `xr.where(cond, x, 0.0)`.
- Test GPU support with the `gpu_backend` fixture (`tests/conftest.py`) against the
  NumPy result; it skips without CuPy or a GPU. Run with `just test-gpu`.

## Commands

Uses [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just).

```bash
uv sync                  # install dependencies
just test                # run tests with coverage (pytest --mpl)
just test-verbose        # ... with verbose output
just generate-baselines  # regenerate pytest-mpl visual regression baselines
just pre-commit          # ruff check/format, ty, codespell, numpydoc-validation
just docs                # build docs, examples from the cache (--run-zallery runs them)
just serve-docs          # build + serve docs locally with live reload
just generate-doc-images # regenerate docs/images/*/generate.py outputs
```

Run a single test: `uv run pytest path/to/test_file.py::TestClass::test_method`.

Docs are built on CI and deployed to the `confusius-tools.github.io` repo; see
`.github/workflows/docs.yml` and `tools/prefetch_doc_datasets.py` for the pipeline
(gallery build, image generation, dataset prefetch/cache) and `docs/contributing.md`
for the human contributor workflow.

The example gallery is built by [zallery](https://confusius.tools/zallery/) (a dev
dependency, `uv run zallery`), configured in `[tool.zallery]` of `pyproject.toml` and
in `tools/gallery.py`. Prefer zallery's defaults: set a key, an attribute or a style
here only when zallery has none for it. The site uses the stylesheet and the
mkdocstrings templates that a gallery build writes, so it does not build before the
gallery has been built once (`just docs` does both).

Use the `/release NEW_VERSION` skill (`.claude/skills/release/SKILL.md`) for the full
release process (version bumps, changelog, tag, push, announcements).

## Code Architecture

```
src/confusius/
├── atlas/          # AtlasAccessor, BrainGlobe integration, region/hemisphere masks
├── bids/           # BIDS coordinate/event/physio mapping and validation
├── connectivity/   # Seed-based and matrix functional connectivity
├── datasets/       # Downloaders for public fUSI/atlas datasets
├── decoding/       # Searchlight decoding
├── decomposition/  # PCA/ICA/NMF on VoxelData (_base.py)
├── extract/        # Deprecated stubs forwarding to VoxelData, removed in 0.12.0
├── glm/            # First-/second-level GLM (design, contrasts, HRF models)
├── io/             # NIfTI, AUTC, EchoFrame, SCAN readers/writers (I/O boundary)
├── iq/             # IQ data clutter filtering and power reduction
├── multipose/      # Multi-pose consolidation and slice-timing correction
├── _napari/        # napari plugin (viewer widgets, QC, registration, video)
├── plotting/       # image.py (VolumePlotter, plot_contours/volume/carpet), matrix.py
├── qc/             # DVARS, tSNR quality-control metrics
├── registration/   # Affine/B-spline volume registration, resampling, motion
├── signal/         # Confound regression, censoring, detrending, filtering
├── spatial/        # Spatial smoothing
├── stats/          # Statistical thresholding
├── validation/     # validate/canonicalize_voxeldata, mask/labels/atlas/time-series
├── xarray/         # FUSIAccessor (`data.fusi.<accessor>.<method>()`), create/scale
├── _skills/        # Agent Skills shipped with the `confusius` CLI
└── _utils/         # cross-module internal helpers (see below)
```

### Module organization

- **Cross-module shared utilities** live in `confusius/_utils/<topic>.py` with public
  function names (e.g. `confusius/_utils/coordinates.py` exports
  `get_coordinate_origins`, not `_get_coordinate_origins`) — the leading `_` on the
  package conveys "internal API", names inside it are not prefixed. Group by topic
  (`transforms.py`, `mask.py`, `coordinates.py`, `timing.py`, `io.py`, `atlas.py`,
  `plotting.py`, ...); don't pile everything into one file.
- **Module-private shared helpers** live in `<module>/_utils.py` (e.g.
  `registration/_utils.py`, `glm/_utils.py`) — for a helper shared by 2+ files inside
  one module but not used outside it.
- **Never import a `_name` across module boundaries.** Need a private function from
  another module? Either inline it, make it public in the same file, or promote it to
  `_utils/`. The underscore is a real boundary, not decoration.

## Coding Conventions

- **Imports**: absolute only (`from confusius.io import AUTCDAT`); group
  stdlib/third-party/local; use `TYPE_CHECKING` for type-only imports.
- **Naming**: `snake_case` functions/variables (prefer imperative verb phrases, e.g.
  `get_source_dataarray`, not noun phrases), `PascalCase` classes, `UPPER_CASE`
  constants, leading `_` for private.
- **Types**: comprehensive hints incl. `numpy.typing.NDArray`; `Literal` for string
  literals; `TypedDict` for structured dicts; `TypeAlias` for complex types; `py.typed`
  is enabled.
- **Errors**: specific exceptions (`ValueError`, `TypeError`, `FileNotFoundError`);
  `warnings.warn()` for non-critical issues; validate inputs early with descriptive
  messages.
- **Docstrings**: NumPy format for *all* functions/methods, public and private
  (private helpers still need full Parameters/Returns/Raises).
  - Optional params: `arg : type, optional` (default `None`) or
    `arg : type, default: value` — never `arg : type or None, default: None`.
  - Fallback behavior: "If not provided, ..." — never "If `None`, ...".
  - Booleans: start the description with "Whether to ..." — never
    "If `True`/`False`, ...".
  - Multiple return values: one `name : type` block per value in `Returns` — never
    `tuple[type1, type2]` as the documented return type.
  - Inline code: single backticks. Full package names in the `type` line
    (`xarray.DataArray`); no `xarray.` prefix/backticks in prose (`DataArray`).
  - Array shapes: `(X, Y, Z) numpy.ndarray` / `(X, Y, Z) xarray.DataArray`.
  - Cross-references: `[name][confusius.module.path.name]`, and
    `[name][confusius.module.path.function(name)]` for a parameter — never Sphinx
    `.. [1]`. In docs and examples, link every API mention, not just the first.
    Only for objects rendered in the API docs. Private objects (`_name`, or anything
    under a `_module`/`_utils` package) are filtered out of the docs, so a `[][]` link
    to them fails the strict docs build; reference them as plain `` `name` `` instead.
  - Module-level constants get a triple-quoted docstring immediately after them.
- **Comments**:
  1. Comments should not duplicate code.
  2. Good comments do not excuse unclear code.
  3. If you can't write a clear comment, there may be a problem with the code.
  4. Comments should dispel confusion, not cause it.
  5. Explain unidiomatic code in comments.
  6. Provide links to the original source of copied code.
  7. Include links to external references where they will be most helpful.
  8. Add comments when fixing bugs.
  9. Use `TODO:` prefix for incomplete implementations.
  10. All comments end with a period.
  - Code adapted from another project (e.g. nilearn) needs a module-level `NOTICE`
    file reference: "Portions of this file are derived from [Project], which is
    licensed under the [License]. See `NOTICE` file for details."

## Test Conventions

- **No useless tests**: must fail if the function returns garbage — avoid tests that
  only check shape preservation or "output differs from input".
- **Test public API only**: don't test `_private` functions directly; they're covered
  via the public functions that use them.
- **No `# pragma: no cover`**, and don't force tests for branches that are unreachable
  due to an upstream library invariant.
- Cover: edge cases (empty inputs, boundaries), error validation (`pytest.raises`),
  and comparisons against reference implementations (scipy, naive implementations)
  where one exists. Reach for property-based tests only when no reference
  implementation exists (mathematical properties: idempotence, commutativity, ...).
- Use fixtures from `conftest.py` before creating new test data;
  `numpy.testing.assert_allclose`/`assert_array_equal`; seeded RNGs; small arrays.
- Visual regression: `@pytest.mark.mpl_image_compare`, run with `pytest --mpl`,
  regenerate with `just generate-baselines`.
- **napari plugin tests**: prefer small unit tests over full GUI/integration tests —
  trust napari to deliver callbacks/events, test our logic and observable
  widget/viewer state directly. Use napari's `make_napari_viewer`/
  `make_napari_viewer_proxy` fixtures rather than hand-rolled viewer setup/teardown.

## Git & Changelog

Commit messages follow [Commitizen](https://commitizen.github.io/cz-cli/):

```
<type>(<scope>): <short summary>

<body>
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`.

Scope: the module or area touched, e.g. `io`, `nifti`, `xarray`, `registration`,
`plotting`, `napari`, `datasets`, `docs`, `ci`, `deps`, `tests`.

`docs/changelog.md` is grouped by version, newest first. Add entries under the
current development version's `X.Y.Z.devN` heading (never a released version), under
section labels in this order (only add the ones you need):
`:boom: Breaking changes`, `:sparkles: Enhancements`, `:zap: Performance`,
`:bug: Fixes`, `:books: Documentation`, `:wrench: Maintenance`, `:frame_photo: Napari
plugin`. Any entry about the napari plugin goes under `:frame_photo: Napari plugin`
instead of its type section, and that section always comes last in the version.
Write from the user's perspective (effect, not implementation), ending with a PR
link: `([#123](https://github.com/confusius-tools/confusius/pull/123))`.
