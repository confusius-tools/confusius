"""Tests for confusius.glm.Contrast."""

import numpy as np
import pytest
from nilearn.glm.contrasts import Contrast as NilearnContrast
from numpy.testing import assert_allclose, assert_array_equal

from confusius.glm import Contrast

# -----------------------------------------------------------------------------
# Contrast.from_estimate construction tests
# -----------------------------------------------------------------------------


class TestContrastFromEstimate:
    """Tests for Contrast.from_estimate construction and input validation."""

    def test_dim_inferred_from_effect_shape(self):
        """`dim` is inferred from a 2D effect's leading axis when not given."""
        contrast = Contrast.from_estimate(np.ones((3, 5)), np.ones(5), stat_type="F")
        assert contrast.dim == 3

    def test_auto_t_to_f_conversion(self):
        """Multi-dimensional effect with stat_type='t' warns and auto-converts to F."""
        effect = np.ones((2, 5))  # 2D effect
        variance = np.ones(5)

        with pytest.warns(UserWarning, match="switching to 'F'"):
            contrast = Contrast.from_estimate(effect, variance, stat_type="t")

        assert contrast.stat_type == "F"
        assert contrast.dim == 2

    def test_variance_must_be_1d(self):
        """Variance must be 1-dimensional."""
        effect = np.ones(5)
        variance = np.ones((5, 2))  # 2D variance

        with pytest.raises(ValueError, match="1D"):
            Contrast.from_estimate(effect, variance)

    def test_effect_must_be_1d_or_2d(self):
        """Effect must be 1D or 2D."""
        effect = np.ones((2, 3, 4))  # 3D effect
        variance = np.ones(4)

        with pytest.raises(ValueError, match="1D or 2D"):
            Contrast.from_estimate(effect, variance)

    def test_invalid_stat_type(self):
        """stat_type must be 't' or 'F'."""
        effect = np.ones(5)
        variance = np.ones(5)

        with pytest.raises(ValueError, match="'t' or 'F'"):
            Contrast.from_estimate(effect, variance, stat_type="chi2")  # ty: ignore[invalid-argument-type]


# -----------------------------------------------------------------------------
# t-statistic tests
# -----------------------------------------------------------------------------


class TestTStatistic:
    """Tests for t-statistic computation."""

    def test_t_statistic_basic(self):
        """Basic t-statistic computation."""
        effect = np.array([2.0, 3.0, 4.0])
        variance = np.array([1.0, 1.0, 1.0])

        contrast = Contrast.from_estimate(effect, variance)

        # t = effect / sqrt(variance)
        expected = effect / np.sqrt(variance)
        assert_array_equal(contrast.statistic, expected)

    def test_t_statistic_with_baseline(self):
        """t-statistic with non-zero baseline."""
        effect = np.array([2.0, 3.0, 4.0])
        variance = np.array([1.0, 1.0, 1.0])

        contrast = Contrast.from_estimate(effect, variance, baseline=1.0)

        # t = (effect - baseline) / sqrt(variance)
        expected = (effect - 1.0) / np.sqrt(variance)
        assert_array_equal(contrast.statistic, expected)
        assert contrast.baseline == 1.0

    def test_t_statistic_zero_variance(self):
        """Zero variance is floored at `tiny`, giving `effect / sqrt(tiny)`."""
        effect = np.array([1.0, 2.0])
        variance = np.array([0.0, 1.0])

        contrast = Contrast.from_estimate(effect, variance, tiny=1e-50)

        assert_allclose(contrast.statistic, [1e25, 2.0])


# -----------------------------------------------------------------------------
# F-statistic tests
# -----------------------------------------------------------------------------


class TestFStatistic:
    """Tests for F-statistic computation."""

    def test_f_statistic_basic(self):
        """Basic F-statistic computation."""
        # 2 contrasts, 5 voxels.
        effect = np.array([[2.0, 1.0, 0.0, 3.0, 1.0], [1.0, 2.0, 0.0, 1.0, 2.0]])
        variance = np.ones(5)

        contrast = Contrast.from_estimate(effect, variance, stat_type="F")

        # F = sum(effect^2) / dim / variance.
        expected = np.sum(effect**2, axis=0) / 2 / variance
        assert_array_equal(contrast.statistic, expected)

    def test_f_statistic_with_baseline(self):
        """F-statistic with non-zero baseline."""
        effect = np.ones((2, 5)) * 3.0
        variance = np.ones(5)

        contrast = Contrast.from_estimate(effect, variance, stat_type="F", baseline=1.0)

        assert_allclose(contrast.statistic, np.ones(5) * 4.0)


# -----------------------------------------------------------------------------
# Reference check against nilearn
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("effect", "variance", "stat_type", "dof"),
    [
        # `±40` reach the far tails, where `1 - pvalue` needs the CDF to stay exact.
        (np.array([0.0, 2.0, -2.0, 40.0, -40.0]), np.array([1, 1, 1, 1, 0.5]), "t", 10),
        (
            np.array([[2.0, 1.0, 0.0, 30.0], [1.0, 2.0, 0.0, -1.0]]),
            np.array([1.0, 2.0, 1.0, 0.5]),
            "F",
            20,
        ),
    ],
    ids=["t", "F"],
)
@pytest.mark.parametrize("baseline", [0.0, 0.5])
def test_statistics_match_nilearn(effect, variance, stat_type, dof, baseline):
    """Statistic, p-values and z-scores match nilearn's `Contrast`."""
    contrast = Contrast.from_estimate(
        effect, variance, dof=dof, stat_type=stat_type, baseline=baseline
    )
    expected = NilearnContrast(effect, variance, dof=dof, stat_type=stat_type)

    assert_allclose(contrast.statistic, expected.stat(baseline), rtol=1e-12)
    assert_allclose(contrast.pvalue, expected.p_value(baseline), rtol=1e-12)
    assert_allclose(
        contrast.one_minus_pvalue, expected.one_minus_pvalue(baseline), rtol=1e-12
    )
    assert_allclose(contrast.zscore, expected.z_score(baseline), rtol=1e-12, atol=1e-15)


# -----------------------------------------------------------------------------
# Contrast arithmetic tests
# -----------------------------------------------------------------------------


class TestContrastArithmetic:
    """Tests for contrast addition and multiplication."""

    def test_add_two_contrasts(self):
        """Adding two contrasts combines effects and variances."""
        effect1 = np.ones(5)
        effect2 = np.ones(5) * 2
        variance = np.ones(5)

        con1 = Contrast.from_estimate(effect1, variance)
        con2 = Contrast.from_estimate(effect2, variance)

        combined = con1 + con2

        # Effects add.
        assert_array_equal(combined.effect, effect1 + effect2)
        # Variances add (for independent contrasts).
        assert_array_equal(combined.variance, variance + variance)
        # DOF add.
        assert combined.dof == con1.dof + con2.dof

    def test_add_different_stat_types_raises(self):
        """Cannot add t and F contrasts."""
        con1 = Contrast.from_estimate(np.ones(5), np.ones(5), stat_type="t")
        con2 = Contrast.from_estimate(np.ones((2, 5)), np.ones(5), stat_type="F")

        with pytest.raises(ValueError, match="stat types"):
            con1 + con2

    def test_add_different_dimensions_raises(self):
        """Cannot add contrasts with different dimensions."""
        # Both F-type but different dimensions.
        con1 = Contrast.from_estimate(np.ones(5), np.ones(5), dim=1, stat_type="F")
        con2 = Contrast.from_estimate(np.ones((2, 5)), np.ones(5), dim=2, stat_type="F")

        with pytest.raises(ValueError, match="dimensions"):
            con1 + con2

    def test_add_sums_baselines(self):
        """Adding contrasts sums their baselines so the combined null `Σ E = Σ b`
        stays unbiased (each operand contributes its own `b_i` to the joint mean
        of the sum)."""
        con1 = Contrast.from_estimate(np.ones(5), np.ones(5), baseline=0.5)
        con2 = Contrast.from_estimate(np.ones(5), np.ones(5), baseline=2.0)

        combined = con1 + con2

        assert combined.baseline == 2.5

    def test_multiply_by_scalar(self):
        """Multiplying contrast by scalar scales effect, variance, and baseline."""
        effect = np.ones(5)
        variance = np.ones(5) * 4

        contrast = Contrast.from_estimate(effect, variance, baseline=0.5)
        scaled = contrast * 2

        assert_array_equal(scaled.effect, effect * 2)
        assert_array_equal(scaled.variance, variance * 4)
        assert scaled.baseline == 1.0

    def test_multiply_preserves_statistic_with_nonzero_baseline(self):
        """Statistic is invariant (up to sign) under scalar rescaling, even
        when the baseline is non-zero.

        This is the property that makes multi-run averaging via
        `combined * (1 / n_runs)` correct: the test statistic for the same
        null hypothesis is preserved regardless of the rescaling factor.
        """
        contrast = Contrast.from_estimate(
            effect=np.array([2.0, 4.0, 6.0]),
            variance=np.array([1.0, 1.0, 1.0]),
            baseline=1.5,
            dof=20,
        )
        scaled = contrast * 3.0

        # Statistic preserved up to sign (positive scalar → no sign flip).
        assert_allclose(scaled.statistic, contrast.statistic, rtol=1e-12)

    def test_multiply_commutative(self):
        """Scalar multiplication is commutative."""
        contrast = Contrast.from_estimate(np.ones(5), np.ones(5))

        assert_array_equal((contrast * 2).effect, (2 * contrast).effect)

    def test_divide_by_scalar(self):
        """Dividing contrast by scalar."""
        effect = np.ones(5) * 4
        variance = np.ones(5) * 16

        contrast = Contrast.from_estimate(effect, variance)
        scaled = contrast / 2

        assert_array_equal(scaled.effect, effect / 2)
        assert_array_equal(scaled.variance, variance / 4)


# -----------------------------------------------------------------------------
# Fixed effects tests
# -----------------------------------------------------------------------------


class TestFixedEffects:
    """Tests for fixed-effects combination."""

    def test_fixed_effects_tightens_zscore(self):
        """Combining two identical estimates increases the z-score by `sqrt(2)`:
        the test statistic is `(2·E) / sqrt(2·V) = sqrt(2) · E / sqrt(V)`.

        This is the property that makes fixed-effects combination useful — more
        observations → tighter inference."""
        con = Contrast.from_estimate(np.ones(5) * 2, np.ones(5), dof=20)
        combined = con + con

        assert_allclose(combined.statistic, np.sqrt(2) * con.statistic, rtol=1e-12)
