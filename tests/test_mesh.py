import pytest
from of_optimizer.modules.mesh import parse_checkmesh_output

SAMPLE_CHECKMESH_OUTPUT = """
Time = 0

Mesh stats
    points:           145632
    faces:            423890
    internal faces:   412100
    cells:            140500
    faces per cell:   6.0
    boundary patches: 8
    point zones:      0
    face zones:       0
    cell zones:       2

Overall number of cells of each type:
    hexahedra:     140000
    polyhedra:     500

Checking topology...
    Boundary definition OK.
    Cell to face addressing OK.
    Point usage OK.
    Upper triangular ordering OK.
    Face vertices OK.
    Number of regions: 2 (OK).

Checking patch topology for multiply connected surfaces...
    Patch               Faces    Points   Surface topology
    inlet               2000     2100     ok (non-closed singly connected)
    outlet              2000     2100     ok (non-closed singly connected)
    walls               6000     6200     ok (non-closed singly connected)
    fluid_to_solid      3000     3100     ok (non-closed singly connected)
    solid_to_fluid      3000     3100     ok (non-closed singly connected)

Checking geometry...
    Overall domain bounding box (-1.000 -0.500 -0.500) (3.000 0.500 0.500)
    Mesh has 2 geometric (non-empty/wedge) directions (1 1 0)
    Mesh has 2 solution (non-empty) directions (1 1 0)
    Boundary openness (-1.23e-16 -5.65e-17 -8.23e-18) OK.
    Max cell openness = 2.12e-16 OK.
    Max aspect ratio = 45.2 OK.
    Minimum face area = 1.23e-06. Maximum face area = 0.0582.  Face area magnitudes OK.
    Min volume = 4.56e-09. Max volume = 0.00345.  Total volume = 3.512.  Cell volumes OK.
    Mesh non-orthogonality Max: 58.3 average: 18.7
    Non-orthogonality check OK.
    Face pyramids OK.
    Max skewness = 1.8 OK.
    Coupled point location match (average 0) OK.

Mesh OK.
"""

SAMPLE_CHECKMESH_WITH_ISSUES = """
Checking geometry...
    Overall domain bounding box (-1 -0.5 -0.5) (3 0.5 0.5)
    Max aspect ratio = 152.3 OK.
    Mesh non-orthogonality Max: 75.2 average: 32.1
   *Number of severely non-orthogonal (> 70 degrees) faces: 423.
    Non-orthogonality check OK.
    Max skewness = 4.5 OK.
  **Max skewness = 4.5, 1 highly skew faces detected which may impair the quality of the results.
  <<Writing 1 skew faces to set skewFaces

Failed 1 mesh checks.
"""


class TestCheckMeshParsing:
    def test_parses_overall_metrics(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_OUTPUT)
        assert metrics.overall == {
            "nCells": 140500,
            "nFaces": 423890,
            "nInternalFaces": 412100,
            "maxNonOrthogonality": 58.3,
            "maxSkewness": 1.8,
            "maxAspectRatio": 45.2,
        }

    def test_detects_regions(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_OUTPUT)
        assert metrics.boundaries["nPatches"] == 8
        assert "Number of regions: 2" in "\n".join(metrics.issues)

    def test_detects_issues_in_output(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_WITH_ISSUES)
        assert metrics.has_p1_issue()
        assert metrics.has_p0_issue()
        assert len(metrics.issues) > 0

    def test_clean_mesh_no_issues(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_OUTPUT)
        assert not metrics.has_p0_issue()
        assert not metrics.has_p1_issue()
