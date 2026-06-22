import pytest
from of_optimizer.modules.postprocess import extract_residuals, extract_continuity

FOAMLOG_SAMPLE = """
Time = 0.1
diagonal:  Solving for p_rgh, Initial residual = 0.1, Final residual = 9.5e-07, No Iterations 3
diagonal:  Solving for Ux, Initial residual = 0.1, Final residual = 8.2e-06, No Iterations 2
diagonal:  Solving for h, Initial residual = 0.1, Final residual = 7.1e-06, No Iterations 2
Continuity error sum local = 1.23e-06, global = -2.1e-07

Time = 0.2
diagonal:  Solving for p_rgh, Initial residual = 0.05, Final residual = 8.2e-07, No Iterations 2
diagonal:  Solving for Ux, Initial residual = 0.05, Final residual = 7.1e-06, No Iterations 2
Continuity error sum local = 9.8e-07, global = 1.5e-07
"""


class TestPostprocess:
    def test_extracts_residuals_per_variable(self):
        res = extract_residuals(FOAMLOG_SAMPLE)
        assert "p_rgh" in res
        assert len(res["p_rgh"]) == 2
        assert res["p_rgh"][0] == pytest.approx(9.5e-07)
        assert res["p_rgh"][1] == pytest.approx(8.2e-07)

    def test_extracts_continuity_errors(self):
        ce = extract_continuity(FOAMLOG_SAMPLE)
        assert len(ce) == 2
        assert ce[0] == pytest.approx(-2.1e-07)
