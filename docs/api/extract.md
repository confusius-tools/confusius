---
icon: lucide/funnel
---

# Signal extraction

Mask extraction, label aggregation, and reconstruction are implemented by the
standalone [`voxeldata`](https://github.com/confusius-tools/voxeldata) package. Use
the `.vd` accessor methods, or import the functions below from `voxeldata`; ConfUSIus
does not re-export them.

```python
signals = data.vd.extract_with_mask(mask)
regions = data.vd.extract_with_labels(labels, reduction="mean")
volume = signals.vd.unmask(mask)
```

- A binary mask flattens all its dimensions into `space`, including extra feature
  axes used by decomposition and multipose GLM.
- A label map reduces all its dimensions, so a `(pose, k, j, i)` map pools each
  region across poses. A `mask` dimension stacks layers instead: layers may overlap,
  and their ids may be negative or repeated.
- A mask or label map without a geometry dimension of the data, such as `pose`, is
  shared across it, which requires identical grids. When grids differ, select one
  geometry first or pass a map that spans the dimension.
- `extract_with_mask(..., join="inner")` keeps the labels that data and mask share;
  by default their labels must be equal.
- `unmask` reconstructs eagerly and positionally, keeping the mask's voxel labels,
  units, geometry, and space transforms.
- With flox, `median` may need explicit spatial rechunking.

These functions keep timing metadata as it is: they neither add acquisition defaults
nor validate fUSI timing. Use
[`validate_mask`][confusius.validation.validate_mask],
[`validate_labels`][confusius.validation.validate_labels], and
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] when those
checks are needed.

::: voxeldata.extract.mask.extract_with_mask

::: voxeldata.extract.labels.extract_with_labels

::: voxeldata.extract.reconstruction.unmask
