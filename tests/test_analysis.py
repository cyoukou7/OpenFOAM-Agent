import pytest
from of_optimizer.analysis.parser import ResponseParser, ParseError

MOCK_MESH_RESPONSE = '''
{"diagnosis": "nNonOrthogonal too high due to insufficient smoothing", "changes": [{"file": "system/snappyHexMeshDict", "parameter": "meshQualityControls.maxNonOrtho", "old": 65, "new": 75, "reason": "Allow higher nonOrtho during snapping, then smooth"}], "risk": "low"}
'''

MOCK_STABILITY_RESPONSE = '''
{"diagnosis": "Pressure oscillations from too aggressive relaxation", "changes": [{"file": "system/fvSolution", "parameter": "relaxationFactors.p", "old": 0.3, "new": 0.15, "reason": "Reduce pressure relaxation to damp continuity oscillations"}], "risk": "medium"}
'''

MOCK_CONVERGENCE_RESPONSE = '''
{"converged": false, "assessment": "Residuals plateauing at 1e-3, oscillating in third decimal", "remaining_issues": ["Pressure residual not monotonic", "Solid temperature drift +0.5K/100iter"]}
'''


class TestResponseParser:
    def test_parses_mesh_analysis_json(self):
        result = ResponseParser.parse_mesh_analysis(MOCK_MESH_RESPONSE)
        assert result["diagnosis"] == "nNonOrthogonal too high due to insufficient smoothing"
        assert len(result["changes"]) == 1
        assert result["changes"][0]["parameter"] == "meshQualityControls.maxNonOrtho"
        assert result["risk"] == "low"

    def test_parses_stability_analysis_json(self):
        result = ResponseParser.parse_stability_analysis(MOCK_STABILITY_RESPONSE)
        assert result["diagnosis"] == "Pressure oscillations from too aggressive relaxation"
        assert result["changes"][0]["new"] == 0.15

    def test_parses_convergence_analysis_json(self):
        result = ResponseParser.parse_convergence_analysis(MOCK_CONVERGENCE_RESPONSE)
        assert result["converged"] is False
        assert "Solid temperature drift" in result["remaining_issues"][1]

    def test_extracts_json_from_markdown_fence(self):
        raw = '''```json\n{"diagnosis": "test", "changes": [], "risk": "low"}\n```'''
        result = ResponseParser.parse_mesh_analysis(raw)
        assert result["diagnosis"] == "test"

    def test_extracts_json_without_fence(self):
        raw = 'some text before {"diagnosis": "bare", "changes": [], "risk": "low"} trailing text'
        result = ResponseParser.parse_mesh_analysis(raw)
        assert result["diagnosis"] == "bare"

    def test_raises_parse_error_on_missing_field(self):
        with pytest.raises(ParseError, match="Missing required field 'diagnosis'"):
            ResponseParser.parse_mesh_analysis('{"other": 1}')

    def test_raises_parse_error_on_no_json(self):
        with pytest.raises(ParseError, match="No JSON object found"):
            ResponseParser.parse_mesh_analysis("just some text without json")

    def test_raises_on_convergence_missing_converged(self):
        with pytest.raises(ParseError, match="Missing required field 'converged'"):
            ResponseParser.parse_convergence_analysis('{"assessment": "ok"}')
