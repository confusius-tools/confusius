---
icon: lucide/brush-cleaning
---

# Signal Processing

!!! info "Coming soon"
    This page is currently under construction. The signal processing modules provide:

    **Extraction** (from VoxelData, also available as `.vd` methods; see VoxelData's
    [Signal Extraction guide](https://confusius.tools/voxeldata/latest/user-guide/extraction/)):
 
    - [`extract_with_mask`][voxeldata.extract.mask.extract_with_mask]: Flatten the mask dimensions into a voxel array using a boolean mask.
    - [`extract_with_labels`][voxeldata.extract.labels.extract_with_labels]: Reduce signals within each region of an integer label map, averaging by default.
    - [`unmask`][voxeldata.extract.reconstruction.unmask]: Reconstruct a full spatial volume from a flat voxel array.

    **Preprocessing:**
 
    - [`censor_samples`][confusius.signal.censor_samples] / [`interpolate_samples`][confusius.signal.interpolate_samples]: Mark or interpolate corrupted samples (e.g., motion outliers).
    - [`regress_confounds`][confusius.signal.regress_confounds]: Remove nuisance signals via least-squares regression.
    - [`compute_compcor_confounds`][confusius.signal.compute_compcor_confounds]: Compute CompCor confounds from high-variance voxels.
    - [`filter_butterworth`][confusius.signal.filter_butterworth]: Apply low-pass, high-pass, or band-pass Butterworth filters.
    - [`filter_cosine`][confusius.signal.filter_cosine]: Apply a cosine high-pass filter.
    - [`standardize`][confusius.signal.standardize]: Scale signals to unit variance or percent signal change.
    - [`detrend`][confusius.signal.detrend]: Remove linear or polynomial trends from time series.
    - [`clean`][confusius.signal.clean]: Apply full preprocessing pipeline in one step.

    Please refer to the [signal](../api/signal.md) and [extraction](https://confusius.tools/voxeldata/latest/api/extract/)
    API references for more information.
