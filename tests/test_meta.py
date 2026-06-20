"""Pooling and heterogeneity tests against hand-computed values."""
import math

from meta import fixed_effect, heterogeneity, random_effects


def test_fixed_effect_inverse_variance_mean():
    # equal variances and symmetric effects -> pooled = simple mean
    fe = fixed_effect([0.2, 0.4, 0.6], [0.2, 0.2, 0.2])
    assert math.isclose(fe.estimate, 0.4, rel_tol=1e-9)
    assert math.isclose(fe.se, math.sqrt(1 / 75), rel_tol=1e-9)


def test_heterogeneity_homogeneous_case():
    het = heterogeneity([0.2, 0.4, 0.6], [0.2, 0.2, 0.2])
    assert math.isclose(het.q, 2.0, rel_tol=1e-9)     # 25*(0.04+0+0.04)
    assert het.df == 2
    assert het.i_squared == 0.0 and het.tau_squared == 0.0


def test_heterogeneity_large_case():
    het = heterogeneity([0.0, 1.0], [0.1, 0.1])
    assert math.isclose(het.q, 50.0, rel_tol=1e-9)
    assert math.isclose(het.i_squared, 98.0, rel_tol=1e-3)
    assert math.isclose(het.tau_squared, 0.49, rel_tol=1e-6)


def test_random_effects_wider_than_fixed_under_heterogeneity():
    y, se = [0.0, 1.0], [0.1, 0.1]
    fe = fixed_effect(y, se)
    re = random_effects(y, se)
    assert (re.ci_upper - re.ci_lower) > (fe.ci_upper - fe.ci_lower)


def test_random_equals_fixed_without_heterogeneity():
    y, se = [0.2, 0.4, 0.6], [0.2, 0.2, 0.2]      # tau^2 = 0 here
    fe = fixed_effect(y, se)
    re = random_effects(y, se)
    assert math.isclose(fe.estimate, re.estimate, rel_tol=1e-9)
    assert math.isclose(fe.se, re.se, rel_tol=1e-9)
