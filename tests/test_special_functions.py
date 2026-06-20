"""Normal / chi-square special-function tests against reference values."""
import math

from special_functions import chi2_sf, norm_cdf, norm_ppf, norm_sf


def test_normal_reference_points():
    assert math.isclose(norm_cdf(1.959963984540054), 0.975, abs_tol=1e-9)
    assert math.isclose(norm_sf(1.959963984540054), 0.025, abs_tol=1e-9)
    assert math.isclose(norm_ppf(0.975), 1.959963984540054, abs_tol=1e-7)


def test_chi2_reference_points():
    assert math.isclose(chi2_sf(3.841458820694124, 1), 0.05, abs_tol=1e-6)
    assert math.isclose(chi2_sf(0.0, 5), 1.0, abs_tol=1e-12)


def test_chi2_two_df_is_exponential():
    for x in (1.0, 4.0, 9.0):
        assert math.isclose(chi2_sf(x, 2), math.exp(-x / 2), rel_tol=1e-9)
