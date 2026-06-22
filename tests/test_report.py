import pytest
from of_optimizer.report.charts import generate_trend_svg


class TestCharts:
    def test_generates_svg_string(self):
        svg = generate_trend_svg(
            name="Non-orthogonality",
            values=[75.0, 68.0, 62.0, 55.0],
            labels=["Iter1", "Iter2", "Iter3", "Iter4"],
        )
        assert svg.startswith("<svg") or svg.startswith("<?xml")
        assert "Non-orthogonality" in svg or "svg" in svg.lower()

    def test_handles_empty_values(self):
        svg = generate_trend_svg("Empty", [], [])
        assert svg == ""
