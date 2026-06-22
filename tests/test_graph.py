import pytest
import tempfile
import os
from langgraph.checkpoint.sqlite import SqliteSaver
from of_optimizer.engine.graph import build_graph, create_initial_state


class TestGraphConstruction:
    def test_builds_and_compiles_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            with SqliteSaver.from_conn_string(os.path.join(tmp, "checkpoints.db")) as checkpointer:
                graph = build_graph(checkpointer)
                assert graph is not None

    def test_creates_valid_initial_state(self):
        state = create_initial_state(case_path="/test/case", max_iter=10, confirm=True)
        assert state["case_path"] == "/test/case"
        assert state["solver"] == "chtMultiRegionSimpleFoam"
        assert state["max_iter"] == 10
        assert state["confirm"] is True
        assert state["seq"] == 0
        assert not state["completed"]
