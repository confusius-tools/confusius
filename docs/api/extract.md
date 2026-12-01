---
icon: lucide/funnel
---

# Signal extraction

Mask extraction, label aggregation, and reconstruction are implemented by the
standalone [`voxeldata`](https://github.com/confusius-tools/voxeldata) package;
ConfUSIus does not re-export them. Use the flat accessor methods
`.vd.extract_with_mask`, `.vd.extract_with_labels`, and `.vd.unmask`, or import the
functions below from `voxeldata`. They preserve existing timing metadata without
adding acquisition defaults or validating fUSI timing semantics. ConfUSIus
constructors, loaders, and explicit acquisition-aware validation retain that
responsibility.

```python
signals = data.vd.extract_with_mask(mask)
regions = data.vd.extract_with_labels(labels, reduction="mean")
volume = signals.vd.unmask(mask)
```

Extraction works out of the box in VoxelData using Xarray. Flox acceleration and
Dask-backed lazy arrays are optional backends there; ConfUSIus continues to install
its existing analysis dependencies. VoxelData offers independent `accel` (flox)
and `lazy` (Dask) extras, or `all` for both; no extra is needed for extraction.

Binary masks flatten all their dimensions into `space`, including extra feature
axes used by decomposition and multipose GLM. Label maps likewise reduce all their
dimensions, so a `(pose, k, j, i)` map pools each region across poses; a `mask`
dimension stacks layers instead. A shared spatial map requires identical physical
grids across geometry dependencies not included in the mask.
Label aggregation supports overlapping layers and negative or repeated layer ids.
`unmask` reconstructs eagerly and positionally, preserving the mask's native labels,
units, geometry, and named frames. With flox, median may need explicit spatial
rechunking.

::: voxeldata.extract.mask.extract_with_mask

::: voxeldata.extract.labels.extract_with_labels

::: voxeldata.extract.reconstruction.unmask
