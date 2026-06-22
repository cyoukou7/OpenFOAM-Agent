import pytest
from of_optimizer.modules.stability import diagnose, parse_solver_log

LOG_CONTINUITY_OSCILLATION = """
Time = 0.01
Courant Number mean: 0.12 max: 0.45
diagonal:  Solving for p_rgh, Initial residual = 0.001, Final residual = 9.5e-07, No Iterations 3
diagonal:  Solving for Ux, Initial residual = 1.0, Final residual = 8.2e-06, No Iterations 2
diagonal:  Solving for h, Initial residual = 1.0, Final residual = 7.1e-06, No Iterations 2
Continuity error sum local = 1.23e-06, global = -2.1e-07

Time = 0.02
Courant Number mean: 0.12 max: 0.45
diagonal:  Solving for p_rgh, Initial residual = 1.0, Final residual = 0.005, No Iterations 2
diagonal:  Solving for Ux, Initial residual = 1.0, Final residual = 8.1e-06, No Iterations 2
Continuity error sum local = 5.67e-03, global = 8.9e-04

Time = 0.03
Continuity error sum local = 2.34e-02, global = 1.2e-03
"""

LOG_BOUNDING_H = """
Time = 0.01
diagonal:  Solving for h, Initial residual = 1.0, Final residual = 9.5e-06, No Iterations 2
bounding h, min: -50.2 max: 350.1 average: 298.3

Time = 0.02
bounding h, min: -32.1 max: 380.4 average: 301.2
"""

LOG_MAX_ITER_EXCEEDED = """
Time = 0.01
diagonal:  Solving for p_rgh, Initial residual = 0.01, Final residual = 0.0008, No Iterations 100
diagonal:  Solving for p_rgh, Initial residual = 0.01, Final residual = 0.0005, No Iterations 100
"""

LOG_RESIDUAL_NOT_DROPPING = """
Time = 0.01
diagonal:  Solving for p_rgh, Initial residual = 1.0, Final residual = 0.95, No Iterations 0
"""

LOG_NORMAL = """
Time = 0.01
diagonal:  Solving for p_rgh, Initial residual = 1.0, Final residual = 9.5e-07, No Iterations 3
diagonal:  Solving for Ux, Initial residual = 1.0, Final residual = 8.2e-06, No Iterations 2
Continuity error sum local = 1.23e-08, global = -2.1e-09
"""


class TestStabilityDiagnosis:
    def test_detects_continuity_oscillation(self):
        result = diagnose(LOG_CONTINUITY_OSCILLATION, {"relaxationFactors": {"p": 0.3}})
        assert result is not None
        assert any(a["parameter"] == "p_relax" for a in result)

    def test_detects_bounding_h(self):
        result = diagnose(LOG_BOUNDING_H, {"relaxationFactors": {"h": 0.5}})
        assert result is not None
        assert any(a["parameter"] == "h_relax" for a in result)

    def test_detects_max_iter_exceeded(self):
        result = diagnose(LOG_MAX_ITER_EXCEEDED, {})
        assert result is not None
        assert any(a["parameter"] == "nCorrectors" for a in result)

    def test_detects_residual_not_dropping(self):
        result = diagnose(LOG_RESIDUAL_NOT_DROPPING, {})
        assert result is not None
        assert any(a["parameter"] == "nNonOrthogonalCorrectors" for a in result)

    def test_returns_none_for_normal_log(self):
        result = diagnose(LOG_NORMAL, {})
        assert result is None

    def test_parses_residuals_from_log(self):
        res = parse_solver_log(LOG_CONTINUITY_OSCILLATION)
        assert "p_rgh" in res["residuals"]
        assert len(res["continuity_errors"]) == 3
