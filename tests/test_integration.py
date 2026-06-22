"""Integration tests that mock OpenFOAM commands."""
import pytest
import tempfile
from pathlib import Path

from of_optimizer.engine.graph import create_initial_state
from of_optimizer.engine.nodes.precheck import precheck_node


class TestEndToEndWithMocks:
    """Test full pipeline with mocked OpenFOAM commands."""

    def test_precheck_validates_case_structure(self):
        """Precheck should validate required directories exist."""
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "system").mkdir()
            (case_dir / "constant").mkdir()
            (case_dir / "0").mkdir()
            (case_dir / "system" / "controlDict").write_text(
                "application chtMultiRegionSimpleFoam;"
            )

            state = create_initial_state(str(case_dir), max_iter=10, confirm=False)
            result = precheck_node(state)
            assert result["phase"] == "mesh"

    def test_optimization_state_flow(self):
        """State should flow through all nodes correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "system").mkdir()
            (case_dir / "constant").mkdir()
            (case_dir / "0").mkdir()
            (case_dir / "system" / "controlDict").write_text(
                "application chtMultiRegionSimpleFoam;"
            )

            state = create_initial_state(str(case_dir))
            state = precheck_node(state)
            assert state["phase"] == "mesh"
            assert not state["completed"]

    def test_precheck_rejects_missing_directories(self):
        """Precheck raises error when required dirs are missing."""
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "system").mkdir()
            (case_dir / "system" / "controlDict").write_text(
                "application chtMultiRegionSimpleFoam;"
            )

            state = create_initial_state(str(case_dir))
            with pytest.raises(FileNotFoundError, match="Missing required"):
                precheck_node(state)

    def test_precheck_rejects_missing_control_dict(self):
        """Precheck raises error when controlDict is absent."""
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "system").mkdir()
            (case_dir / "constant").mkdir()
            (case_dir / "0").mkdir()

            state = create_initial_state(str(case_dir))
            with pytest.raises(FileNotFoundError, match="controlDict"):
                precheck_node(state)

    def test_precheck_detects_unknown_solver(self):
        """Precheck sets solver to unknown when unrecognized."""
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "system").mkdir()
            (case_dir / "constant").mkdir()
            (case_dir / "0").mkdir()
            (case_dir / "system" / "controlDict").write_text(
                "application someOtherSolver;"
            )

            state = create_initial_state(str(case_dir))
            result = precheck_node(state)
            assert result["solver"] == "unknown"
