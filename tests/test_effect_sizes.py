"""Effect-size tests against hand calculations."""
import math

from effect_sizes import hedges_g, log_odds_ratio, log_risk_ratio


def test_log_odds_ratio_hand_values():
    # a=10,b=90,c=20,d=80 -> OR = 800/1800 = 0.444; SE = sqrt(1/10+1/90+1/20+1/80)
    eff = log_odds_ratio(10, 100, 20, 100)
    assert math.isclose(eff.estimate, math.log(800 / 1800), rel_tol=1e-9)
    assert math.isclose(eff.se, math.sqrt(1/10 + 1/90 + 1/20 + 1/80), rel_tol=1e-9)


def test_zero_cell_triggers_continuity_correction():
    eff = log_odds_ratio(0, 50, 8, 50)        # no events in treatment arm
    assert math.isfinite(eff.estimate) and math.isfinite(eff.se)


def test_log_risk_ratio_hand_values():
    # RR = (10/100)/(20/100) = 0.5
    eff = log_risk_ratio(10, 100, 20, 100)
    assert math.isclose(eff.estimate, math.log(0.5), rel_tol=1e-9)
    assert math.isclose(eff.se, math.sqrt(1/10 - 1/100 + 1/20 - 1/100), rel_tol=1e-9)


def test_hedges_g_with_bias_correction():
    eff = hedges_g(10, 2, 20, 8, 2, 20)        # SMD = 1.0 before correction
    j = 1.0 - 3.0 / (4 * 38 - 1)
    assert math.isclose(eff.estimate, j * 1.0, rel_tol=1e-9)
