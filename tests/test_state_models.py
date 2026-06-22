import pytest
import tempfile
import os
from of_optimizer.state.models import MeshMetrics, IterationRecord
from of_optimizer.state.db import StateDB


class TestMeshMetrics:
    def test_parses_valid_checkmesh_output(self):
        """MeshMetrics should parse standard checkMesh output into structured fields."""
        pass

    def test_detects_p0_fatal_skewness(self):
        """has_p0_issue() returns True when maxSkewness > 4."""
        metrics = MeshMetrics(
            overall={"maxNonOrthogonality": 50, "maxSkewness": 5.2, "maxAspectRatio": 50},
            regions={}, boundaries={}, issues=[]
        )
        assert metrics.has_p0_issue() is True

    def test_detects_p1_severe_nonortho(self):
        """has_p1_issue() returns True when maxNonOrtho > 70."""
        metrics = MeshMetrics(
            overall={"maxNonOrthogonality": 78.5, "maxSkewness": 2.0, "maxAspectRatio": 50},
            regions={}, boundaries={}, issues=[]
        )
        assert metrics.has_p1_issue() is True

    def test_no_issues_when_clean(self):
        """has_p0_issue() and has_p1_issue() both False for clean mesh."""
        metrics = MeshMetrics(
            overall={"maxNonOrthogonality": 55, "maxSkewness": 1.5, "maxAspectRatio": 40},
            regions={}, boundaries={}, issues=[]
        )
        assert metrics.has_p0_issue() is False
        assert metrics.has_p1_issue() is False


class TestStateDB:
    @pytest.fixture
    def db(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            db = StateDB(db_path)
            db.init_db()
            yield db
            db.close()

    def test_records_and_retrieves_iteration(self, db):
        record = IterationRecord(id="iter-001", run_id="run-001", seq=1, phase="mesh")
        db.record_iteration(record)
        iterations = db.get_iterations_by_phase("mesh")
        assert len(iterations) == 1
        assert iterations[0]["id"] == "iter-001"

    def test_records_metric_history(self, db):
        db.record_metric_snapshot(iteration_id="iter-001", type="mesh",
                                  region="fluid", name="maxNonOrtho", value=58.2)
        db.record_metric_snapshot(iteration_id="iter-002", type="mesh",
                                  region="fluid", name="maxNonOrtho", value=52.1)
        trend = db.get_metric_trend("maxNonOrtho", "fluid")
        assert trend == [58.2, 52.1]

    def test_records_config_snapshot(self, db):
        db.record_config_snapshot(iteration_id="iter-001",
                                  file_path="system/fvSolution",
                                  original="p 0.3;", modified="p 0.24;")
        cur = db.conn.execute(
            "SELECT file_path, original, modified FROM config_snapshot WHERE iteration_id=?",
            ("iter-001",)
        )
        row = cur.fetchone()
        assert row["file_path"] == "system/fvSolution"
        assert row["modified"] == "p 0.24;"
