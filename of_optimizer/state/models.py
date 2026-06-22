from pydantic import BaseModel, Field
from typing import Optional


class MeshMetrics(BaseModel):
    overall: dict = Field(default_factory=dict)
    regions: dict = Field(default_factory=dict)
    boundaries: dict = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)

    def has_p0_issue(self) -> bool:
        return self.overall.get("maxSkewness", 0) > 4

    def has_p1_issue(self) -> bool:
        return self.overall.get("maxNonOrthogonality", 0) > 70

    def has_p2_issue(self) -> bool:
        return 60 < self.overall.get("maxNonOrthogonality", 0) <= 70


class IterationRecord(BaseModel):
    id: str
    run_id: str
    seq: int
    phase: str
    metrics_json: str = "{}"
    llm_analysis: Optional[str] = None
    actions_json: str = "[]"
    success: bool = True
    created_at: Optional[str] = None


class MetricSnapshot(BaseModel):
    iteration_id: str
    type: str
    region: Optional[str] = None
    name: str
    value: float


class ConfigSnapshot(BaseModel):
    iteration_id: str
    file_path: str
    original: Optional[str] = None
    modified: Optional[str] = None
