"""Utilities for clutter filtering of beamformed IQ data."""

from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt

from confusius._utils.backends import get_array_modules
from confusius._utils.filtering import design_butterworth_filter
from confusius.iq._utils import (
    SVDSolver,
    ensure_iq_voxeldata,
    get_chunked_iq_data,
    get_clutter_mask,
    resolve_iq_window,
    validate_energy_cutoffs,
    validate_svd_index_cutoffs,
    validate_svd_solver,
)

if TYPE_CHECKING:
    import dask.array as da
    import xarray as xr


def _validate_block_and_clutter_mask(
    block: npt.NDArray, clutter_mask: npt.NDArray | None = None
) -> tuple[npt.NDArray, npt.NDArray]:
    """Validate IQ block dimensions and prepare signals for clutter filtering.

    Reshapes 4D IQ data to a 2D matrix for clutter filtering and applies spatial masking
    if provided.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    clutter_mask : (k, j, i) numpy.ndarray, optional
        Boolean spatial mask. If provided, only voxels where mask is `True` are
        included in the masked signals. Otherwise, all voxels are included.

    Returns
    -------
    signals : (time, k * j * i) numpy.ndarray
        Reshaped IQ data where all spatial dimensions are flattened into the second
        axis.
    masked_signals : (time, mask.sum()) numpy.ndarray
        IQ data for masked voxels only.

    Raises
    ------
    ValueError
        If `block` is not 4D, or if `clutter_mask` shape doesn't match spatial
        dimensions `(k, j, i)` of `block`, or selects no voxels.
    """
    if block.ndim != 4:
        raise ValueError(f"'block' must be 4D, got {block.ndim}D")

    volumes, z, y, x = block.shape
    signals = block.reshape(volumes, -1)

    if clutter_mask is not None:
        if clutter_mask.shape != (z, y, x):
            raise ValueError(
                f"Mask shape {clutter_mask.shape} doesn't match spatial dimensions "
                f"({z}, {y}, {x})"
            )
        # An empty mask must not silently bypass requested clutter suppression.
        if not np.any(clutter_mask):
            raise ValueError("clutter_mask must select at least one voxel.")
        xp, _ = get_array_modules(signals)
        masked_signals = signals[:, xp.asarray(clutter_mask.ravel())]
    else:
        masked_signals = signals

    return signals, masked_signals


def _decompose_gram_matrix(
    gram_matrix: npt.NDArray, *, eigvals_only: bool = False
) -> npt.NDArray | tuple[npt.NDArray, npt.NDArray]:
    """Eigendecompose a Hermitian Gram matrix, rejecting non-finite values.

    Parameters
    ----------
    gram_matrix : (time, time) numpy.ndarray or cupy.ndarray
        Hermitian Gram matrix of the IQ signals.
    eigvals_only : bool, default: False
        Whether to compute the eigenvalues only.

    Returns
    -------
    eigenvalues : (time,) numpy.ndarray or cupy.ndarray
        Eigenvalues in ascending order.
    eigenvectors : (time, time) numpy.ndarray or cupy.ndarray
        Matching eigenvectors as columns. Not returned if `eigvals_only` is `True`.

    Raises
    ------
    ValueError
        If `gram_matrix` contains NaN or infinite values.
    """
    xp, xp_scipy = get_array_modules(gram_matrix)
    if xp is np:
        # Unlike numpy.linalg, SciPy raises ValueError for non-finite input.
        return xp_scipy.linalg.eigh(gram_matrix, eigvals_only=eigvals_only)
    # CuPy has no finiteness check and would return NaN eigenpairs. Non-finite IQ
    # samples propagate to the Gram matrix, which is much smaller than the window.
    if not xp.isfinite(gram_matrix).all():
        raise ValueError("IQ data must not contain infs or NaNs.")
    if eigvals_only:
        return xp.linalg.eigvalsh(gram_matrix)
    return xp.linalg.eigh(gram_matrix)


def _compute_temporal_basis(
    signals: npt.NDArray,
    svd_solver: SVDSolver,
    *,
    compute_vectors: bool = True,
) -> tuple[npt.NDArray, npt.NDArray | None]:
    """Compute the temporal singular vectors and energies of IQ signals.

    Parameters
    ----------
    signals : (time, space) numpy.ndarray or cupy.ndarray
        Beamformed IQ signals.
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}
        How to compute the decomposition. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices].
    compute_vectors : bool, default: True
        Whether to compute the singular vectors, and not only the energies.

    Returns
    -------
    energies : (time,) numpy.ndarray or cupy.ndarray
        Squared singular values in decreasing order, as float64. Values past the rank
        of an SVD with fewer voxels than frames are zero.
    vectors : (time, rank) numpy.ndarray or cupy.ndarray or None
        Temporal singular vectors as columns, matching `energies`. `rank` is `time`
        for the Gram eigendecomposition and `min(time, space)` for an SVD. `None`
        when `compute_vectors` is false.
    """
    xp, _ = get_array_modules(signals)
    n_frames, n_voxels = signals.shape
    single = svd_solver != "evd_double"

    # The Gram eigendecomposition costs about frames**3 however few voxels there are,
    # whereas an SVD costs about voxels**2 * frames. Measured on CPU and GPU, the SVD
    # is faster below about half as many voxels as frames.
    if svd_solver == "svd_single" or 2 * n_voxels <= n_frames:
        # numpy.linalg computes single-precision inputs in double precision, so use
        # scipy.linalg on the CPU.
        if xp is np:
            from scipy import linalg
        else:
            linalg = xp.linalg
        data = signals.astype(np.complex64 if single else np.complex128, copy=False)
        if n_voxels > n_frames:
            # Reduce the data to its (frames, frames) triangular factor first: the
            # left singular vectors of data = R^H Q^H are those of R^H, and QR of a
            # tall matrix is much faster than its SVD.
            r_factor = linalg.qr(data.conj().T, mode="r")
            # scipy.linalg returns a 1-tuple with the full (voxels, frames) factor.
            if isinstance(r_factor, tuple):
                r_factor = r_factor[0]
            data = r_factor[:n_frames].conj().T
        # scipy.linalg rejects non-finite input, but CuPy would return NaN. Here
        # `data` is at most (frames, frames), and non-finite samples survive the QR.
        if xp is not np and not xp.isfinite(data).all():
            raise ValueError("IQ data must not contain infs or NaNs.")
        if compute_vectors:
            vectors, singular_values, _ = linalg.svd(data, full_matrices=False)
        else:
            vectors, singular_values = None, linalg.svd(data, compute_uv=False)
        energies = xp.zeros(n_frames, dtype=np.float64)
        energies[: len(singular_values)] = singular_values.astype(np.float64) ** 2
        return energies, vectors

    # The Gram matrix squares the condition number of the data: in single precision
    # ("evd_mixed"), its roundoff swamps components weaker than about 1e-7 of the
    # strongest. Its eigendecomposition always runs in double precision.
    data = signals.astype(np.complex64 if single else np.complex128, copy=False)
    gram_matrix = (data @ data.conj().T).astype(np.complex128, copy=False)
    if compute_vectors:
        eigenvalues, vectors = _decompose_gram_matrix(gram_matrix)
        vectors = vectors[:, ::-1]
    else:
        eigenvalues = _decompose_gram_matrix(gram_matrix, eigvals_only=True)
        vectors = None
    # Roundoff makes the weakest eigenvalues of the Gram matrix slightly negative, mostly
    # in single precision. Energies are non-negative: negative ones would fall below a
    # zero energy cutoff and bias cumulative energies.
    eigenvalues = xp.maximum(eigenvalues, 0)
    # eigh returns eigenvalues in ascending order.
    return eigenvalues[::-1], vectors


def _apply_clutter_filter(
    signals: npt.NDArray,
    vectors: npt.NDArray,
    keep: npt.NDArray,
    svd_solver: SVDSolver,
) -> npt.NDArray:
    """Project IQ signals onto the kept temporal singular vectors.

    Parameters
    ----------
    signals : (time, space) numpy.ndarray or cupy.ndarray
        IQ signals to filter.
    vectors : (time, rank) numpy.ndarray or cupy.ndarray
        Temporal singular vectors from `_compute_temporal_basis`.
    keep : (time,) numpy.ndarray or cupy.ndarray
        Boolean mask of the components to keep, matching the energies from
        `_compute_temporal_basis`. Components past `rank` span the temporal
        directions where the decomposed voxels have no energy; they must be all kept
        or all removed.
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}
        Solver that computed `vectors`. `"evd_double"` projects in double precision,
        the others in single precision.

    Returns
    -------
    (time, space) numpy.ndarray or cupy.ndarray
        Filtered signals, in the input precision promoted to the projection precision.
    """
    xp, _ = get_array_modules(signals)
    dtype = np.result_type(
        signals.dtype, np.complex128 if svd_solver == "evd_double" else np.complex64
    )
    # Adaptive selection must not change output precision between windows.
    data = signals.astype(dtype, copy=False)
    n_frames, rank = vectors.shape
    keep = xp.asarray(keep)
    n_kept = int(keep.sum())

    # Projecting onto the kept vectors, V V^H x, equals subtracting the removed ones,
    # x - W W^H x, only when V and W together span all temporal directions. A full
    # basis allows the cheaper of the two; otherwise the directions missing from the
    # basis decide: subtracting keeps them, projecting removes them.
    if rank == n_frames:
        subtract = n_frames - n_kept < n_kept
    else:
        subtract = bool(keep[rank:].all())

    selected = keep[:rank] ^ subtract
    basis = vectors[:, selected].astype(dtype, copy=False)
    if basis.shape[1] == 0:
        return data if subtract else xp.zeros_like(data)
    # Parentheses project through component space first, avoiding a dense
    # (time, time) projector.
    projection = basis @ (basis.conj().T @ data)
    return data - projection if subtract else projection


def clutter_filter_svd_from_indices(
    block: npt.NDArray,
    *,
    mask: npt.NDArray | None = None,
    low_cutoff: int | None = None,
    high_cutoff: int | None = None,
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
) -> npt.NDArray:
    """Filter IQ data using SVD clutter filtering based on component indices.

    This function performs singular value decomposition (SVD) on masked IQ signals
    and removes clutter by regressing out singular vectors outside the provided
    index range. Singular vectors are ordered by decreasing energy, so lower indices
    correspond to higher-energy components (typically tissue clutter).

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    mask : (k, j, i) numpy.ndarray, optional
        Boolean mask selecting at least one voxel. SVD is computed only from masked
        voxels. If not provided, all voxels are used.
    low_cutoff : int, optional
        Lower bound for singular vector indices to retain (inclusive), counted from the
        highest-energy component (index 0). Vectors with indices less than `low_cutoff`
        are treated as clutter and removed. If not provided, defaults to `0` (no
        high-energy removal).
    high_cutoff : int, optional
        Upper bound for singular vector indices to retain (exclusive), counted from the
        highest-energy component (index 0). Vectors with indices greater than or equal
        to `high_cutoff` are treated as clutter and removed. `high_cutoff` must be at
        most `min(time, mask.sum())`. If not provided, defaults to the maximum number
        of components (no low-energy removal).
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How to compute the singular vectors.

        - `"evd_double"`: eigendecomposition of the temporal Gram matrix in double
          precision. As accurate as a double-precision SVD.
        - `"svd_single"`: SVD of the data in single precision, accurate to about
          `1e-5` in power Doppler. Faster than `"evd_double"` on some GPUs, slower
          on others, and much slower on CPUs.
        - `"evd_mixed"`: Gram matrix in single precision, eigendecomposition in
          double precision. The fastest, but approximate: see the notes.

    Returns
    -------
    (time, k, j, i) numpy.ndarray or cupy.ndarray
        Filtered IQ data, in double precision for `"evd_double"` and in the input
        precision, at least single, otherwise.

    Raises
    ------
    ValueError
        If `block` is not 4D, or if cutoff values or `svd_solver` are invalid.

    Notes
    -----
    The `"evd_*"` solvers compute the eigendecomposition of the temporal Gram
    matrix rather than an SVD of the data matrix, which is faster when there are many
    more voxels than time points. With at most half as many masked voxels as time
    points, they compute an SVD instead, which is then faster: in double precision for
    `"evd_double"` and in single precision for `"evd_mixed"`.

    The Gram matrix squares the condition number of the data. In `"evd_mixed"`, its
    single-precision roundoff, about `1e-7` of the strongest component's energy,
    perturbs the weaker components: on an awake mouse recording with 40 of 300
    components removed, power Doppler differed from a double-precision SVD by 0.7% in
    median. The error grows as the kept components weaken relative to the removed
    ones, with stronger clutter or a higher `low_cutoff`.

    References
    ----------
    [^1]:
        Demene, Charlie, et al. "Spatiotemporal Clutter Filtering of Ultrafast
        Ultrasound Data Highly Increases Doppler and fUltrasound Sensitivity." IEEE
        Transactions on Medical Imaging, vol. 34, no. 11, Nov. 2015, pp. 2271–85.
        DOI.org (Crossref), <https://doi.org/10.1109/TMI.2015.2428634>.

    [^2]:
        Baranger, Jerome, et al. "Adaptive Spatiotemporal SVD Clutter Filtering for
        Ultrafast Doppler Imaging Using Similarity of Spatial Singular Vectors." IEEE
        Transactions on Medical Imaging, vol. 37, no. 7, July 2018, pp. 1574–86. DOI.org
        (Crossref), <https://doi.org/10.1109/TMI.2018.2789499>.

    [^3]:
        Le Meur-Diebolt, Samuel, et al. "Robust Functional Ultrasound Imaging in the
        Awake and Behaving Brain: A Systematic Framework for Motion Artifact Removal."
        17 June 2025. Neuroscience, <https://doi.org/10.1101/2025.06.16.659882>.
    """
    svd_solver = validate_svd_solver(svd_solver)
    signals, masked_signals = _validate_block_and_clutter_mask(block, mask)

    if masked_signals.size == 0:
        return block

    max_components = cast(int, min(masked_signals.shape))
    low_cutoff, high_cutoff = validate_svd_index_cutoffs(
        low_cutoff, high_cutoff, max_components
    )

    if low_cutoff == 0 and high_cutoff == max_components:
        return block

    energies, vectors = _compute_temporal_basis(masked_signals, svd_solver)
    keep = np.zeros(len(energies), dtype=bool)
    keep[low_cutoff:high_cutoff] = True

    filtered_signals = _apply_clutter_filter(
        signals, cast("npt.NDArray", vectors), keep, svd_solver
    )

    return filtered_signals.reshape(block.shape)


def clutter_filter_svd_from_energy(
    block: npt.NDArray,
    *,
    mask: npt.NDArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
) -> npt.NDArray:
    """Filter IQ data using SVD clutter filtering based on component energies.

    This function performs singular value decomposition (SVD) on masked IQ signals and
    removes clutter by regressing out singular vectors whose energies fall outside the
    specified range. This is an adaptive filtering approach that identifies clutter
    based on signal energy rather than component indices.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    mask : (k, j, i) numpy.ndarray, optional
        Boolean mask selecting at least one voxel. SVD is computed only from masked
        voxels. If not provided, all voxels are used.
    low_cutoff : int or float, optional
        Lower bound for singular vector energy to retain (inclusive). Vectors with
        energy less than `low_cutoff` are treated as clutter and removed. `low_cutoff`
        must be positive. If not provided, defaults to `0.0` (no low-energy removal).
    high_cutoff : int or float, optional
        Upper bound for singular vector energy to retain (inclusive). Vectors with
        energy greater than `high_cutoff` are treated as clutter and removed. If not
        provided, defaults to `numpy.inf` (no high-energy removal).
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How to compute the singular vectors. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.

    Returns
    -------
    (time, k, j, i) numpy.ndarray or cupy.ndarray
        Filtered IQ data, in double precision for `"evd_double"` and in the input
        precision, at least single, otherwise.

    Raises
    ------
    ValueError
        If `block` is not 4D, or if cutoff values or `svd_solver` are invalid.

    Notes
    -----
    Energies are squared singular values. With `"svd_single"` and `"evd_mixed"`, they
    come from single-precision computations and are accurate to about `1e-7` of the
    strongest component's energy, so weak components' energies are relatively less
    precise.

    References
    ----------
    [^1]:
        Demene, Charlie, et al. "Spatiotemporal Clutter Filtering of Ultrafast
        Ultrasound Data Highly Increases Doppler and fUltrasound Sensitivity." IEEE
        Transactions on Medical Imaging, vol. 34, no. 11, Nov. 2015, pp. 2271–85.
        DOI.org (Crossref), <https://doi.org/10.1109/TMI.2015.2428634>.

    [^2]:
        Baranger, Jerome, et al. "Adaptive Spatiotemporal SVD Clutter Filtering for
        Ultrafast Doppler Imaging Using Similarity of Spatial Singular Vectors." IEEE
        Transactions on Medical Imaging, vol. 37, no. 7, July 2018, pp. 1574–86. DOI.org
        (Crossref), <https://doi.org/10.1109/TMI.2018.2789499>.

    [^3]:
        Le Meur-Diebolt, Samuel, et al. "Robust Functional Ultrasound Imaging in the
        Awake and Behaving Brain: A Systematic Framework for Motion Artifact Removal."
        17 June 2025. Neuroscience, <https://doi.org/10.1101/2025.06.16.659882>.
    """
    svd_solver = validate_svd_solver(svd_solver)
    signals, masked_signals = _validate_block_and_clutter_mask(block, mask)

    if masked_signals.size == 0:
        return block

    low_cutoff, high_cutoff = validate_energy_cutoffs(low_cutoff, high_cutoff)

    if low_cutoff == 0.0 and high_cutoff == np.inf:
        return block

    energies, vectors = _compute_temporal_basis(masked_signals, svd_solver)
    keep = (energies >= low_cutoff) & (energies <= high_cutoff)

    filtered_signals = _apply_clutter_filter(
        signals, cast("npt.NDArray", vectors), keep, svd_solver
    )

    return filtered_signals.reshape(block.shape)


def clutter_filter_svd_from_cumulative_energy(
    block: npt.NDArray,
    *,
    mask: npt.NDArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
) -> npt.NDArray:
    """Filter IQ data using SVD clutter filtering based on cumulative component energies.

    This function performs singular value decomposition (SVD) on masked IQ signals
    and removes clutter by regressing out singular vectors whose cumulative energies
    fall outside the specified range. This approach allows filtering based on the
    total energy contribution of components, useful for retaining a specific
    percentage of total signal energy.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    mask : (k, j, i) numpy.ndarray, optional
        Boolean mask selecting at least one voxel. SVD is computed only from masked
        voxels. If not provided, all voxels are used.
    low_cutoff : int or float, optional
        Lower bound for cumulative energy to retain (inclusive). Components with
        cumulative energy lower than `low_cutoff` are treated as clutter and removed.
        `low_cutoff` must be positive. If not provided, defaults to `0.0` (no
        low-energy removal).
    high_cutoff : int or float, optional
        Upper bound for cumulative energy to retain (inclusive). Components with
        cumulative energy greater than `high_cutoff` are treated as clutter and removed.
        If not provided, defaults to `numpy.inf` (no high-energy removal).
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How to compute the singular vectors. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.

    Returns
    -------
    (time, k, j, i) numpy.ndarray or cupy.ndarray
        Filtered IQ data, in double precision for `"evd_double"` and in the input
        precision, at least single, otherwise.

    Raises
    ------
    ValueError
        If `block` is not 4D, or if cutoff values or `svd_solver` are invalid.

    Notes
    -----
    Cumulative energy is computed as the running sum of singular values squared,
    from the weakest component to the strongest. This allows filtering based on the
    total energy contribution rather than individual component energies.

    References
    ----------
    [^1]:
        Demene, Charlie, et al. "Spatiotemporal Clutter Filtering of Ultrafast
        Ultrasound Data Highly Increases Doppler and fUltrasound Sensitivity." IEEE
        Transactions on Medical Imaging, vol. 34, no. 11, Nov. 2015, pp. 2271–85.
        DOI.org (Crossref), <https://doi.org/10.1109/TMI.2015.2428634>.

    [^2]:
        Baranger, Jerome, et al. "Adaptive Spatiotemporal SVD Clutter Filtering for
        Ultrafast Doppler Imaging Using Similarity of Spatial Singular Vectors." IEEE
        Transactions on Medical Imaging, vol. 37, no. 7, July 2018, pp. 1574–86. DOI.org
        (Crossref), <https://doi.org/10.1109/TMI.2018.2789499>.

    [^3]:
        Le Meur-Diebolt, Samuel, et al. "Robust Functional Ultrasound Imaging in the
        Awake and Behaving Brain: A Systematic Framework for Motion Artifact Removal."
        17 June 2025. Neuroscience, <https://doi.org/10.1101/2025.06.16.659882>.
    """
    svd_solver = validate_svd_solver(svd_solver)
    signals, masked_signals = _validate_block_and_clutter_mask(block, mask)

    if masked_signals.size == 0:
        return block

    low_cutoff, high_cutoff = validate_energy_cutoffs(low_cutoff, high_cutoff)

    if low_cutoff == 0.0 and high_cutoff == np.inf:
        return block

    energies, vectors = _compute_temporal_basis(masked_signals, svd_solver)
    xp, _ = get_array_modules(energies)
    # Accumulate from the lowest-energy (noise/blood) component to the highest-energy
    # (tissue/clutter) one, matching the semantics of low_cutoff and high_cutoff.
    cumulative_energy = xp.cumsum(energies[::-1])
    keep = ((cumulative_energy >= low_cutoff) & (cumulative_energy <= high_cutoff))[
        ::-1
    ]

    filtered_signals = _apply_clutter_filter(
        signals, cast("npt.NDArray", vectors), keep, svd_solver
    )

    return filtered_signals.reshape(block.shape)


def clutter_filter_sosfiltfilt(
    block: npt.NDArray,
    sos: npt.NDArray,
    *,
    padtype: str | None = "odd",
    padlen: int | None = None,
) -> npt.NDArray:
    """Filter IQ data using second-order sections (SOS) digital filter.

    Applies a digital filter defined by second-order sections using forward-backward
    filtering to eliminate phase distortion. This is a general-purpose filtering
    function that accepts pre-computed SOS coefficients from any SciPy filter design.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    sos : (sections, 6) numpy.ndarray
        Second-order sections filter coefficients, typically obtained from SciPy
        functions like `scipy.signal.butter`, `scipy.signal.cheby1`, etc.
    padtype : {"odd", "even", "constant", None}, default: "odd"
        Padding extension type. Pass `None` to disable padding.
    padlen : int, optional
        Padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.

    Returns
    -------
    (time, k, j, i) numpy.ndarray or cupy.ndarray
        Filtered IQ data.

    Raises
    ------
    ValueError
        If `block` is not 4D.

    Notes
    -----
    Forward-backward filtering (`scipy.signal.sosfiltfilt`) ensures zero phase delay by
    filtering the signal twice: once forward and once backward.
    """
    if block.ndim != 4:
        raise ValueError(f"'block' must be 4D, got {block.ndim}D")

    xp, xp_scipy = get_array_modules(block)
    return xp_scipy.signal.sosfiltfilt(
        xp.asarray(sos), block, axis=0, padtype=padtype, padlen=padlen
    )


def clutter_filter_butterworth(
    block: npt.NDArray,
    fs: float,
    *,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    order: int = 4,
    padtype: str | None = "odd",
    padlen: int | None = None,
) -> npt.NDArray:
    """Filter IQ data using a Butterworth digital filter.

    Applies a Butterworth infinite impulse response (IIR) filter using forward-backward
    filtering (`scipy.signal.sosfiltfilt`) to eliminate phase distortion. Supports
    low-pass, high-pass, and band-pass filtering based on the cutoff frequency
    parameters.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    fs : float
        Sampling frequency in hertz.
    low_cutoff : float, optional
        Low cutoff frequency in hertz, in range `(0, fs/2)`. If provided, applies
        high-pass filtering above this frequency.
    high_cutoff : float, optional
        High cutoff frequency in hertz, in range `(0, fs/2)`. If provided, applies
        low-pass filtering below this frequency.
    order : int, default: 4
        Filter order. Due to forward-backward filtering, the effective order is
        doubled.
    padtype : {"odd", "even", "constant", None}, default: "odd"
        Padding extension type. Pass `None` to disable padding.
    padlen : int, optional
        Padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.

    Returns
    -------
    (time, k, j, i) numpy.ndarray or cupy.ndarray
        Filtered IQ data.

    Raises
    ------
    ValueError
        If `block` is not 4D or if cutoff frequencies are invalid.
    """
    if block.ndim != 4:
        raise ValueError(f"'block' must be 4D, got {block.ndim}D")

    if low_cutoff is None and high_cutoff is None:
        return block

    sos = design_butterworth_filter(fs, low_cutoff, high_cutoff, order)
    return clutter_filter_sosfiltfilt(block, sos=sos, padtype=padtype, padlen=padlen)


def compute_svd_cumulative_energy_threshold(
    iq: "xr.DataArray",
    singular_value_index: int,
    *,
    clutter_mask: "xr.DataArray | None" = None,
    window_width: int | None = None,
    window_stride: int | None = None,
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
) -> "da.Array":
    """Compute the high cutoff threshold for the cumulative-energy SVD clutter filter.

    Iterates over sliding temporal windows of an IQ acquisition and computes the
    cumulative eigenvalue spectrum for each window. The threshold is defined as the
    minimum cumulative energy at a given singular-value index across all windows,
    ensuring that the chosen cutoff does not over-filter any window.

    The result is returned as a lazy scalar [`dask.array.Array`][dask.array.Array]. Call
    [`.compute`][dask.array.Array.compute] on it to obtain the concrete `float` value
    when needed.

    Parameters
    ----------
    iq : (time, k, j, i) xarray.DataArray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are native voxel spatial dimensions.
    singular_value_index : int
        Number of high-energy components to remove. Must satisfy
        `1 <= singular_value_index <= window_width - 1`.
    clutter_mask : (k, j, i) xarray.DataArray, optional
        Boolean spatial mask. Eigendecomposition is computed only from masked voxels.
        If not provided, all voxels are used.
    window_width : int, optional
        Width of the sliding temporal window, in volumes. If not provided, uses
        the largest time chunk of the IQ data.
    window_stride : int, optional
        Stride of the sliding temporal window, in volumes. If not provided, defaults
        to `window_width`.
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How to compute the singular values. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy. Use the same solver as the filter the
        threshold is meant for.

    Returns
    -------
    dask.array.Array
        Lazy scalar array containing the minimum cumulative energy at
        `singular_value_index` across all sliding windows. Call `.compute()` to
        materialise the value. It can be passed directly as `high_cutoff` to
        [`clutter_filter_svd_from_cumulative_energy`][confusius.iq.clutter_filters.clutter_filter_svd_from_cumulative_energy]
        after computing.

    Raises
    ------
    ValueError
        If `singular_value_index` is less than 1 or greater than `window_width - 1`,
        if `clutter_mask` selects no voxels, or if `svd_solver` is invalid.

    Notes
    -----
    Energies are sorted in ascending order, so the cumulative sum accumulates from
    the lowest-energy (noise/blood) component to the highest-energy (tissue/clutter)
    component. The threshold is set to the cumulative energy just *below* the top
    `singular_value_index` components, so that when used as `high_cutoff` in
    [`clutter_filter_svd_from_cumulative_energy`][confusius.iq.clutter_filters.clutter_filter_svd_from_cumulative_energy],
    exactly those `singular_value_index` high-energy (tissue/clutter) components have
    cumulative energy that exceeds the threshold and are removed.

    References
    ----------
    [^1]:
        Demene, Charlie, et al. "Spatiotemporal Clutter Filtering of Ultrafast
        Ultrasound Data Highly Increases Doppler and fUltrasound Sensitivity." IEEE
        Transactions on Medical Imaging, vol. 34, no. 11, Nov. 2015, pp. 2271–85.
        DOI.org (Crossref), <https://doi.org/10.1109/TMI.2015.2428634>.

    [^2]:
        Baranger, Jerome, et al. "Adaptive Spatiotemporal SVD Clutter Filtering for
        Ultrafast Doppler Imaging Using Similarity of Spatial Singular Vectors." IEEE
        Transactions on Medical Imaging, vol. 37, no. 7, July 2018, pp. 1574–86. DOI.org
        (Crossref), <https://doi.org/10.1109/TMI.2018.2789499>.

    [^3]:
        Le Meur-Diebolt, Samuel, et al. "Robust Functional Ultrasound Imaging in the
        Awake and Behaving Brain: A Systematic Framework for Motion Artifact Removal."
        17 June 2025. Neuroscience, <https://doi.org/10.1101/2025.06.16.659882>.
    """
    # Deferred to avoid circular import: clutter_filters <- process <- clutter_filters.
    from confusius.iq.process import process_iq_blocks

    svd_solver = validate_svd_solver(svd_solver)
    iq = ensure_iq_voxeldata(iq)

    mask_array = get_clutter_mask(clutter_mask, iq)
    if mask_array is not None and not mask_array.any():
        raise ValueError("clutter_mask must select at least one voxel.")

    dask_iq = get_chunked_iq_data(iq)
    window_width, window_stride, _ = resolve_iq_window(
        dask_iq.shape[0],
        window_width,
        window_stride,
        default_width=max(dask_iq.chunks[0]),
    )

    if not 1 <= singular_value_index <= window_width - 1:
        raise ValueError(
            f"singular_value_index ({singular_value_index}) must be between 1 and "
            f"window_width - 1 ({window_width - 1})."
        )

    def _window_energy(block: npt.NDArray) -> npt.NDArray:
        """Return shape-(1,) array with cumulative energy for one window."""
        _, signals = _validate_block_and_clutter_mask(block, mask_array)
        xp, _ = get_array_modules(signals)
        energies, _ = _compute_temporal_basis(
            signals, svd_solver, compute_vectors=False
        )

        # Accumulating ascending energies, the cumulative energy at index
        # -(singular_value_index + 1) is just below the top singular_value_index
        # components, so that components with cumsum strictly greater than this
        # threshold are exactly those top components.
        index = len(energies) - singular_value_index - 1
        # A length-1 slice keeps the value on the block's device.
        return xp.cumsum(energies[::-1])[index : index + 1]

    energies = process_iq_blocks(
        dask_iq,
        _window_energy,
        window_width=window_width,
        window_stride=window_stride,
        output_shape=(1,),
        output_dtype=np.float64,
    )

    return energies.min()
