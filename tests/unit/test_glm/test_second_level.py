"""Tests for confusius.glm.second_level."""

from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr
from nilearn.glm.contrasts import compute_contrast as nilearn_compute_contrast
from nilearn.glm.first_level import run_glm
from numpy.testing import assert_allclose
from scipy.stats import ttest_1samp

from confusius.glm import (
    FirstLevelModel,
    SecondLevelModel,
    make_second_level_design_matrix,
)
from confusius.xarray import create_voxeldata

OutputType = Literal["zscore", "statistic", "pvalue", "effect", "variance"]
"""Statistical map names accepted by `compute_contrast`."""


def _spatial_map(shape: tuple[int, int]) -> xr.DataArray:
    """A minimal `(j, i)` VoxelData map for tests unrelated to VoxelData structure."""
    return create_voxeldata(
        np.ones(shape),
        dims=("j", "i"),
        spacing=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
    )


def _stack_maps(maps: list[xr.DataArray]) -> npt.NDArray[np.floating]:
    """Stack spatial maps into a `(n_maps, n_voxels)` array.

    Parameters
    ----------
    maps : list of xarray.DataArray
        Spatial maps sharing one grid.

    Returns
    -------
    (n_maps, n_voxels) numpy.ndarray
        Flattened maps, one per row.
    """
    return np.stack([spatial_map.values.ravel() for spatial_map in maps])


class _RaisesOnEq:
    """Object whose equality comparison raises instead of returning a bool."""

    def __eq__(self, other: object) -> bool:
        raise ValueError("comparison not supported")

    def __hash__(self) -> int:
        return id(self)


# -----------------------------------------------------------------------------
# make_second_level_design_matrix tests
# -----------------------------------------------------------------------------


class TestMakeSecondLevelDesignMatrix:
    """Tests for make_second_level_design_matrix."""

    def test_intercept_only(self):
        dm = make_second_level_design_matrix(5)
        assert list(dm.columns) == ["intercept"]
        assert dm.shape == (5, 1)
        assert_allclose(dm["intercept"].values, np.ones(5))

    def test_with_confounds(self):
        confounds = pd.DataFrame({"age": [25.0, 30.0, 35.0]})
        dm = make_second_level_design_matrix(3, confounds=confounds)
        assert list(dm.columns) == ["age", "intercept"]
        assert_allclose(dm.to_numpy(), [[25.0, 1.0], [30.0, 1.0], [35.0, 1.0]])

    def test_confounds_row_mismatch_raises(self):
        confounds = pd.DataFrame({"age": [25.0, 30.0]})
        with pytest.raises(ValueError, match="rows"):
            make_second_level_design_matrix(5, confounds=confounds)


# -----------------------------------------------------------------------------
# SecondLevelModel: fitting
# -----------------------------------------------------------------------------


class TestSecondLevelModelFit:
    """Tests for SecondLevelModel.fit."""

    def test_fit_2d_spatial_is_one_sample_t_test(self, spatial_maps_2d):
        """`(j, i)` maps gain a singleton `k`, and the intercept statistic is the
        one-sample t statistic."""
        model = SecondLevelModel()
        model.fit(spatial_maps_2d)
        t_map = model.compute_contrast("intercept", output_type="statistic")
        assert t_map.dims == ("k", "j", "i")
        assert_allclose(
            t_map.values,
            ttest_1samp(_stack_maps(spatial_maps_2d), 0.0).statistic.reshape(1, 5, 6),
            rtol=1e-10,
        )

    def test_fit_confounds_pass_through_to_design_matrix(self, spatial_maps, rng):
        """User confounds appear in the design matrix with the user's values."""
        confounds = pd.DataFrame({"age": rng.standard_normal(10)})
        model = SecondLevelModel()
        model.fit(spatial_maps, confounds=confounds)
        assert_allclose(
            model.design_matrix_["age"].to_numpy(), confounds["age"].to_numpy()
        )
        assert_allclose(model.design_matrix_["intercept"].to_numpy(), np.ones(10))

    def test_fit_with_prebuilt_design_matrix(self, spatial_maps):
        """A pre-built design matrix is used as-is."""
        dm = make_second_level_design_matrix(10)
        model = SecondLevelModel()
        model.fit(spatial_maps, design_matrix=dm)
        assert model.design_matrix_ is dm

    def test_fit_preserves_spatial_coords(self, spatial_maps):
        """Spatial coords are propagated from the inputs to the contrast map."""
        model = SecondLevelModel()
        model.fit(spatial_maps)
        z_map = model.compute_contrast("intercept")
        assert_allclose(z_map.coords["z"].values, spatial_maps[0].coords["z"].values)
        assert_allclose(z_map.coords["y"].values, spatial_maps[0].coords["y"].values)
        assert_allclose(z_map.coords["x"].values, spatial_maps[0].coords["x"].values)

    def test_intersect_attrs_propagated_across_maps(self, spatial_maps):
        """Attributes equal across all maps propagate; conflicting ones are dropped."""
        for i, da in enumerate(spatial_maps):
            da.attrs.update(
                {"task": "stim", "contrast": "A-B", "subject_id": f"s{i:02d}"}
            )
        model = SecondLevelModel()
        model.fit(spatial_maps)
        z_map = model.compute_contrast("intercept")
        assert z_map.attrs["task"] == "stim"
        assert z_map.attrs["contrast"] == "A-B"
        assert "subject_id" not in z_map.attrs
        assert z_map.attrs["long_name"] == "zscore"
        assert z_map.attrs["cmap"] == "berlin"

    @pytest.mark.parametrize(
        "make_tag",
        [_RaisesOnEq, lambda: np.array([_RaisesOnEq()], dtype=object)],
        ids=["scalar", "array"],
    )
    def test_attrs_whose_comparison_raises_are_dropped(self, spatial_maps, make_tag):
        """An attribute whose values cannot be compared is treated as conflicting."""
        for spatial_map in spatial_maps:
            spatial_map.attrs.update({"tag": make_tag(), "kept": 1})
        model = SecondLevelModel()
        model.fit(spatial_maps)
        z_map = model.compute_contrast("intercept")
        assert "tag" not in z_map.attrs
        assert z_map.attrs["kept"] == 1

    def test_maps_with_different_transforms_raise(self, spatial_maps):
        """Maps registered differently can't share one group map."""
        shifted = np.eye(4)
        shifted[:3, 3] = [1.0, 2.0, 3.0]
        maps = [da.vd.assign_transforms(brain=np.eye(4)) for da in spatial_maps]
        maps[1] = maps[1].vd.assign_transforms(brain=shifted)

        with pytest.raises(ValueError, match=r"maps have different space transforms"):
            SecondLevelModel().fit(maps)

    def test_sklearn_is_fitted(self, spatial_maps):
        model = SecondLevelModel()
        assert not model.__sklearn_is_fitted__()
        model.fit(spatial_maps)
        assert model.__sklearn_is_fitted__()

    def test_fit_from_first_level_models(self, rng, make_glm_test_dataarray):
        """Fitting from FirstLevelModel objects equals fitting their effect maps."""
        frame_times = np.arange(100) * 0.5
        events = pd.DataFrame(
            {
                "trial_type": ["A"] * 5 + ["B"] * 5,
                "onset": np.arange(10) * 5.0,
                "duration": [1.0] * 10,
            }
        )
        first_level_models = []
        for _ in range(5):
            data = make_glm_test_dataarray(
                rng.standard_normal((100, 1, 2, 3)),
                ("time", "k", "j", "i"),
                time=frame_times,
            )
            m = FirstLevelModel(noise_model="ols")
            m.fit(data, events=events)
            first_level_models.append(m)

        group_model = SecondLevelModel()
        group_model.fit(first_level_models, first_level_contrast="A - B")
        reference = SecondLevelModel().fit(
            [
                m.compute_contrast("A - B", output_type="effect")
                for m in first_level_models
            ]
        )

        z_map = group_model.compute_contrast("intercept")
        assert z_map.dims == ("k", "j", "i")
        assert_allclose(
            z_map.values, reference.compute_contrast("intercept").values, rtol=1e-12
        )


# -----------------------------------------------------------------------------
# SecondLevelModel: contrasts
# -----------------------------------------------------------------------------


class TestSecondLevelModelContrast:
    """Tests for SecondLevelModel.compute_contrast."""

    @pytest.fixture(autouse=True)
    def _fitted_model(self, spatial_maps):
        self.model = SecondLevelModel()
        self.model.fit(spatial_maps)

    def test_default_and_explicit_intercept_match(self):
        """Default contrast (`compute_contrast()`) is `"intercept"`, and
        passing `"intercept"` explicitly must yield identical maps."""
        z_default = self.model.compute_contrast()
        z_explicit = self.model.compute_contrast("intercept")

        assert_allclose(z_default.values, z_explicit.values, rtol=1e-12)
        assert z_default.dims == ("k", "j", "i")

    def test_string_and_array_contrast_agree(self):
        """The string `"intercept"` resolves to `[1.0]`; both must produce
        identical maps."""
        z_string = self.model.compute_contrast("intercept")
        z_array = self.model.compute_contrast(np.array([1.0]))

        assert_allclose(z_string.values, z_array.values, rtol=1e-12)

    def test_invalid_output_type_raises(self):
        with pytest.raises(ValueError, match="output_type"):
            self.model.compute_contrast(output_type="invalid")  # ty: ignore[invalid-argument-type]


class TestSecondLevelModelFContrast:
    """Test F-contrast path."""

    def test_short_contrast_vector_is_zero_padded(self, spatial_maps):
        """A 1D contrast shorter than the design is zero-padded on the right.

        The result must equal the corresponding manually-padded contrast,
        not just match in shape.
        """
        confounds = pd.DataFrame({"group": [0.0] * 5 + [1.0] * 5})
        model = SecondLevelModel()
        model.fit(spatial_maps, confounds=confounds)
        # Short vector targets only the first column (group).
        short = np.array([1.0])
        padded = np.array([1.0, 0.0])
        z_short = model.compute_contrast(short).values
        z_padded = model.compute_contrast(padded).values
        assert_allclose(z_short, z_padded, rtol=1e-12, atol=1e-12)

    def test_short_contrast_matrix_is_zero_padded(self, spatial_maps):
        """A 2D contrast narrower than the design is zero-padded on the right."""
        confounds = pd.DataFrame({"group": [0.0] * 5 + [1.0] * 5})
        model = SecondLevelModel()
        model.fit(spatial_maps, confounds=confounds)
        short = np.array([[1.0]])
        padded = np.array([[1.0, 0.0]])
        z_short = model.compute_contrast(short, stat_type="F").values
        z_padded = model.compute_contrast(padded, stat_type="F").values
        assert_allclose(z_short, z_padded, rtol=1e-12, atol=1e-12)


# -----------------------------------------------------------------------------
# SecondLevelModel: reference check against nilearn
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("contrast", "stat_type"),
    [
        ("intercept", "t"),
        ("group", "t"),
        (np.eye(2), "F"),
    ],
)
def test_contrast_maps_match_nilearn(spatial_maps, contrast, stat_type):
    """Group-level maps match nilearn's OLS fit of the same design."""
    confounds = pd.DataFrame({"group": [0.0] * 5 + [1.0] * 5})
    model = SecondLevelModel()
    model.fit(spatial_maps, confounds=confounds)
    design = model.design_matrix_
    contrast_vector = (
        (design.columns == contrast).astype(float)
        if isinstance(contrast, str)
        else contrast
    )

    labels, results = run_glm(
        _stack_maps(spatial_maps), design.to_numpy(), noise_model="ols"
    )
    expected = nilearn_compute_contrast(labels, results, contrast_vector, stat_type)
    spatial_shape = spatial_maps[0].shape

    expected_maps: list[tuple[OutputType, npt.ArrayLike]] = [
        ("variance", expected.effect_variance()),
        ("statistic", expected.stat()),
        ("zscore", expected.z_score()),
        ("pvalue", expected.p_value()),
    ]
    for output_type, expected_map in expected_maps:
        actual = model.compute_contrast(
            contrast, stat_type=stat_type, output_type=output_type
        )
        assert actual.dims == ("k", "j", "i")
        assert_allclose(
            actual.values,
            np.reshape(expected_map, spatial_shape),
            rtol=1e-10,
            err_msg=output_type,
        )

    effect = model.compute_contrast(contrast, stat_type=stat_type, output_type="effect")
    if stat_type == "t":
        assert_allclose(
            effect.values, expected.effect_size().reshape(spatial_shape), rtol=1e-10
        )
    else:
        # Only the norm of the whitened F effect is defined; see the first-level test.
        assert effect.dims == ("contrast_dim", "k", "j", "i")
        assert_allclose(
            (effect**2).sum("contrast_dim").values,
            (expected.effect_size() ** 2).sum(axis=0).reshape(spatial_shape),
            rtol=1e-10,
        )


# -----------------------------------------------------------------------------
# SecondLevelModel: error handling
# -----------------------------------------------------------------------------


class TestSecondLevelModelErrors:
    """Tests for error handling."""

    def test_not_list_raises(self):
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="non-empty list"):
            model.fit(xr.DataArray(np.ones((5, 3))))  # ty: ignore[invalid-argument-type]

    def test_list_of_non_dataarrays_raises(self):
        model = SecondLevelModel()
        with pytest.raises(TypeError, match="FirstLevelModel or"):
            model.fit([np.ones((3, 4)), np.ones((3, 4))])  # ty: ignore[invalid-argument-type]

    def test_empty_input_raises(self):
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="non-empty list"):
            model.fit([])

    def test_first_level_models_without_contrast_raises(
        self, rng, make_glm_test_dataarray
    ):
        """Passing FirstLevelModel list without first_level_contrast raises."""
        frame_times = np.arange(50) * 0.5
        events = pd.DataFrame({"trial_type": ["A"], "onset": [5.0], "duration": [1.0]})
        data = make_glm_test_dataarray(
            rng.standard_normal((50, 1, 2, 3)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        m = FirstLevelModel(noise_model="ols")
        m.fit(data, events=events)
        group_model = SecondLevelModel()
        with pytest.raises(ValueError, match="first_level_contrast"):
            group_model.fit([m, m])

    def test_mixed_input_types_raises(self, spatial_maps, make_glm_test_dataarray):
        """Mix of FirstLevelModel and DataArray raises TypeError."""
        frame_times = np.arange(50) * 0.5
        events = pd.DataFrame({"trial_type": ["A"], "onset": [5.0], "duration": [1.0]})
        data = make_glm_test_dataarray(
            np.zeros((50, 1, 2, 3)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        m = FirstLevelModel(noise_model="ols")
        m.fit(data, events=events)
        group_model = SecondLevelModel()
        with pytest.raises(TypeError, match="mix"):
            group_model.fit([m, spatial_maps[0]])

    def test_shape_mismatch_raises(self):
        maps = [_spatial_map((2, 3)), _spatial_map((4, 3))]
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="shape"):
            model.fit(maps)

    def test_dims_mismatch_raises(self):
        maps = [
            _spatial_map((2, 3)),
            create_voxeldata(
                np.ones((2, 2, 3)),
                dims=("component", "j", "i"),
                spacing=(1.0, 1.0, 1.0),
                origin=(0.0, 0.0, 0.0),
            ),
        ]
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="dimensions"):
            model.fit(maps)

    def test_spatial_coord_mismatch_raises(self, spatial_maps_with_mismatched_k):
        """Mismatched spatial coordinates between maps raise an informative error."""
        maps = spatial_maps_with_mismatched_k
        model = SecondLevelModel()
        with pytest.raises(
            ValueError,
            match=r"Coordinate 'k' does not match between map 0 and map 1",
        ):
            model.fit(maps)

    def test_design_matrix_row_mismatch_raises(self):
        maps = [_spatial_map((2, 3)) for _ in range(5)]
        dm = make_second_level_design_matrix(3)
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="design_matrix"):
            model.fit(maps, design_matrix=dm)

    def test_dataarray_with_time_dim_raises(self):
        """Raw DataArray inputs with a `time` dim are rejected."""
        maps = [
            create_voxeldata(
                np.zeros((10, 2, 3)),
                dims=("time", "j", "i"),
                dt=1.0,
                spacing=(1.0, 1.0, 1.0),
                origin=(0.0, 0.0, 0.0),
            )
            for _ in range(5)
        ]
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="time' dimension"):
            model.fit(maps)

    def test_first_level_f_contrast_effect_rejected(self):
        """First-level F-contrast effect maps (with leading `contrast_dim`)
        are rejected at the second-level boundary.

        `FirstLevelModel.compute_contrast(F_matrix, output_type="effect")`
        returns `(contrast_dim, *spatial)` arrays whose components are not
        interchangeable subjects. Passing them as group-level inputs would
        silently flatten contrast components into the spatial axes.
        """
        maps = [
            create_voxeldata(
                np.zeros((2, 3, 4)),
                dims=("contrast_dim", "j", "i"),
                spacing=(1.0, 1.0, 1.0),
                origin=(0.0, 0.0, 0.0),
            )
            for _ in range(5)
        ]
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="contrast_dim"):
            model.fit(maps)

    def test_dropped_spatial_coord_raises(self):
        """A subject map missing an extra dim's coordinate present on the reference is rejected."""
        maps = [
            create_voxeldata(
                np.zeros((2, 2, 3, 4)),
                dims=("component", "k", "j", "i"),
                spacing=(0.5, 0.1, 0.1),
                origin=(0.0, 0.0, 0.0),
            ),
            create_voxeldata(
                np.zeros((2, 2, 3, 4)),
                dims=("component", "k", "j", "i"),
                spacing=(0.5, 0.1, 0.1),
                origin=(0.0, 0.0, 0.0),
            ).drop_vars("component"),
        ]
        model = SecondLevelModel()
        with pytest.raises(
            ValueError, match=r"Coordinate 'component' is missing from map 1"
        ):
            model.fit(maps)

    def test_duplicate_confound_columns_raises(self, spatial_maps):
        """Duplicate column names in confounds are rejected."""
        confounds = pd.DataFrame(
            np.zeros((10, 2)),
            columns=["age", "age"],  # duplicate
        )
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="duplicate column"):
            model.fit(spatial_maps, confounds=confounds)

    def test_intercept_in_confounds_raises(self, spatial_maps):
        """A confounds 'intercept' column collides with the auto-added one."""
        confounds = pd.DataFrame({"intercept": np.ones(10)})
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="intercept"):
            model.fit(spatial_maps, confounds=confounds)

    def test_contrast_before_fit_raises(self):
        model = SecondLevelModel()
        with pytest.raises(ValueError, match="not fitted"):
            model.compute_contrast()

    def test_contrast_vector_too_long_raises(self):
        maps = [_spatial_map((2, 3)) for _ in range(5)]
        model = SecondLevelModel()
        model.fit(maps)
        with pytest.raises(ValueError, match="exceeds"):
            model.compute_contrast(np.ones(5))

    def test_2d_contrast_too_wide_raises(self):
        maps = [_spatial_map((2, 3)) for _ in range(5)]
        model = SecondLevelModel()
        model.fit(maps)
        with pytest.raises(ValueError, match="exceeds"):
            model.compute_contrast(np.ones((2, 5)), stat_type="F")

    def test_3d_contrast_raises(self):
        maps = [_spatial_map((2, 3)) for _ in range(5)]
        model = SecondLevelModel()
        model.fit(maps)
        with pytest.raises(ValueError, match="string, 1D, or 2D"):
            model.compute_contrast(np.ones((2, 3, 4)))
