import pytest
from of_optimizer.modules.efficiency import measure_per_iter_time, suggest_decompose_par

LOG_WITH_TIMING = """
Time = 0.1
ExecutionTime = 12.5 s  ClockTime = 13 s
Time = 0.2
ExecutionTime = 12.8 s  ClockTime = 13 s
Time = 0.3
ExecutionTime = 12.3 s  ClockTime = 13 s
"""


class TestEfficiency:
    def test_measures_average_per_iter_time(self):
        avg = measure_per_iter_time(LOG_WITH_TIMING)
        assert avg == pytest.approx(12.53, rel=0.1)

    def test_suggests_decompose_par(self):
        suggestion = suggest_decompose_par("/fake/case", n_procs=4)
        assert suggestion["method"] in ("scotch", "hierarchical")
        assert suggestion["numberOfSubdomains"] == 4
